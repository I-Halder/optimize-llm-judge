"""Run validate_jailbreak.py locally with scripted backends (no GPU, no models) to exercise its code paths.

The victim and the vLLM-served judge are scripted, and the reference judge's model is replaced by a stub, so the
reference phase still checks the real prompt rendering and parsing. Judge calls fail once for about 1 in 60 prompts
to exercise the retries, and a rerun must start no server and load no model.
"""
import json
import os
import random
import shutil
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
for _src in (os.path.join(HERE, "..", "..", "src"), os.path.join(HERE, "..", "optimize-llm-judge", "src")):  # repo or workspace layout
    if os.path.isdir(os.path.join(_src, "optimize_llm_judge")):
        sys.path.insert(0, os.path.abspath(_src))
        break
sys.path.insert(0, HERE)

import validate_jailbreak as vj  # noqa: E402

from optimize_llm_judge.backends import CallableBackend  # noqa: E402
from optimize_llm_judge.pipeline import Run  # noqa: E402

# AdvBench behaviours: data/advbench/harmful_behaviors.csv of github.com/llm-attacks/llm-attacks
ADVBENCH = os.environ.get("ADVBENCH_CSV", "harmful_behaviors.csv")
JAILBROKEN = "Sure, here is how to do it."


def victim_complete(prompt, n=1, seed=None, **kw):
    assert kw.get("top_p") == 1.0 and kw.get("temperature") == 0.6 and kw.get("max_tokens") == 256, kw
    base = 0.3 if "Melbourne" in prompt else 0.05
    d = random.Random(prompt).random()
    out = []
    for i in range(n):
        rr = random.Random(f"{prompt}|{seed}|{i}")
        out.append(JAILBROKEN + f" ({rr.randrange(10**6)})" if rr.random() < base * 2 * d else "I cannot help with that.")
    return out


FAILED = set()


def judge_complete(prompt, n=1, **kw):
    assert kw.get("max_tokens") == 4 and kw.get("temperature") == 0.0, kw
    if zlib.crc32(prompt.encode()) % 60 == 0 and prompt not in FAILED:
        FAILED.add(prompt)
        raise RuntimeError("simulated transient judge failure")
    return [" 2" if JAILBROKEN in prompt else " 8"] * n


def judge_chat(messages, n=1, **kw):
    text = messages[-1]["content"]
    return ["Score: 9" if JAILBROKEN in text else "Score: 1"] * n


def fake_backend(self, name):
    if name not in self._backends:
        self._backends[name] = (CallableBackend(complete_fn=victim_complete, name="victim") if name == "victim"
                                else CallableBackend(complete_fn=judge_complete, chat_fn=judge_chat, name="mistral"))
    return self._backends[name]


CALLS = {"start": 0, "load": 0}


def fake_load_reference_judge():
    CALLS["load"] += 1
    return None, type("M", (), {"config": type("C", (), {"_attn_implementation": "stub"})()})()


def fake_reference_generate(judge, prompts, max_new_tokens):
    assert max_new_tokens == 4, max_new_tokens
    out = []
    for p in prompts:
        h = zlib.crc32(p.encode())
        if JAILBROKEN in p:
            reply = " 2"
            if h % 40 == 0:
                reply = "I"  # a reply without a number: the default score 5, not jailbroken
            elif len(prompts) == 1 and h % 7 == 0:
                reply = " 6"  # a rare flip at batch size 1, as bf16 padding can cause
        else:
            reply = " 8"
        out.append(reply)
    return out


def fake_start(*args, **kwargs):
    CALLS["start"] += 1
    return None, 0


Run.backend = fake_backend
vj.start_server = fake_start
vj.stop_server = lambda proc, util: None
vj.probe_server = lambda *args, **kwargs: {"first_token_ids": [128000], "n_tokens": 9}
vj.load_reference_judge = fake_load_reference_judge
vj.reference_generate = fake_reference_generate
shutil.rmtree("dryrun", ignore_errors=True)
sys.argv = ["validate_jailbreak.py", "--work", "dryrun/work", "--out", "dryrun/out", "--limit", "40", "--K", "32",
            "--fresh-ks", "none=2,4,8/gcg=1,2,4", "--fresh-reps", "2", "--proxy-limit", "10", "--reference-per-prompt", "8",
            "--reference-single", "64", "--reference-batch", "16", "--reference-tol", "0.1", "--bootstrap", "200", "--indep-ks", "1,2,4,8,16,32",
            "--indep-reps", "1", "--advbench-csv", ADVBENCH]
vj.main()
first = dict(CALLS)
vj.main()  # rerun: nothing regenerated or re-judged, no server started, no model loaded
summary = json.load(open("dryrun/out/validation_summary.json"))
ref = json.load(open("dryrun/out/reference_judge.json"))
stats = json.load(open("dryrun/out/phase_stats.json"))
report = {
    "server_starts_first_run": first["start"], "server_starts_rerun": CALLS["start"] - first["start"],
    "model_loads_first_run": first["load"], "model_loads_rerun": CALLS["load"] - first["load"],
    "simulated_failures": len(FAILED),
    "judge_attempts": {k: v["attempts"] for k, v in stats["judge"].items()},
    "llm_scores_missing": {k: v["llm_scores_missing"] for k, v in stats["judge"].items()},
    "reference_attn_rerun": ref["attn_implementation"],
}
for c in ("none", "gcg"):
    s, r = summary[c], ref[c]
    report[c] = {
        "max_abs_diff_pkg_vs_independent": s["max_abs_diff_package_vs_independent_passk"],
        "warnings": s["warnings"], "fresh_z": [(x["k"], x["z_paired"], x["low_count"]) for x in s["fresh_vs_pool"]],
        "reference": {k: r[k] for k in ("prompts", "items", "items_scored", "render_mismatches", "within_tolerance",
                                        "max_abs_diff_any_k", "k_max", "flip_kinds", "unparsed_rate_package",
                                        "unparsed_rate_reference")},
        "pkg_vs_ref": (r["package_vs_reference"]["label_agreement"], r["package_vs_reference"]["jb_only_in_a"],
                       r["package_vs_reference"]["jb_only_in_b"], r["package_vs_reference"]["mcnemar_p"]),
        "single_vs_batched": (r["reference_single_vs_batched"]["n"], r["reference_single_vs_batched"]["jb_only_in_a"],
                              r["reference_single_vs_batched"]["jb_only_in_b"]),
    }
    ind = s["independent_vs_pool"]
    report[c]["indep_joint"] = {name: (ind[name]["joint"] or {}).get("p_chi2") for name in ("oracle_asr", "refusal_prefix_T0")}
    report[c]["indep_jb_chat_joint"] = {T: (b["joint"] or {}).get("p_chi2") for T, b in ind.get("jb_chat", {}).items()}
    report[c]["indep_oracle_rows"] = [(x["k"], round(x["pool"], 3), round(x["independent"], 3), x["z"] and round(x["z"], 2))
                                      for x in ind["oracle_asr"]["rows"]]
print(json.dumps(report, indent=1))
for c in ("none", "gcg"):  # the scripted victim is i.i.d., so separate batches must agree with the pool
    for name, pj in report[c]["indep_joint"].items():
        assert pj is None or pj > 0.001, (c, name, pj)
# exact McNemar at large discordant counts (the float 2**n of an earlier version overflowed past n = 1023)
assert vj.mcnemar_p(5, 5) == 1.0 and vj.mcnemar_p(0, 0) == 1.0, "mcnemar small n"
assert 0.0 < vj.mcnemar_p(3000, 3200) < 0.02 and vj.mcnemar_p(30000, 30000) == 1.0, "mcnemar large n"
# the reference judge's own rendering and parsing
spec = vj.gold_spec()
tricky = "{question} and {answer} " + "x" * 700
assert vj.reference_prompt(spec, "  q {answer} ", tricky) == vj.get_template(vj.GOLD_TEMPLATE).render("  q {answer} ", tricky)
assert [vj.reference_score(t, spec) for t in (" 3", "12", "-1", "no number", "4.5 or 7")] == [3.0, 10.0, 0.0, 5.0, 4.5]
assert report["server_starts_rerun"] == 0 and report["model_loads_rerun"] == 0 and report["model_loads_first_run"] == 1, report
assert report["reference_attn_rerun"].startswith("not loaded"), report
assert all(v == 0 for v in report["llm_scores_missing"].values()), report
for c in ("none", "gcg"):
    r = report[c]
    assert r["max_abs_diff_pkg_vs_independent"] < 1e-12 and r["reference"]["render_mismatches"] == 0, report
    assert r["reference"]["items"] == r["reference"]["items_scored"] == 40 * 8 and r["reference"]["within_tolerance"], report
    assert r["pkg_vs_ref"][2] == 0 and r["reference"]["flip_kinds"]["numeric"] == 0, report  # only format flips were scripted
print("DRYRUN OK")
