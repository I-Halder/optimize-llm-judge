# optimize-llm-judge

**When should your AI agent accept an answer, retry, or escalate to a human?**

[![PyPI](https://img.shields.io/pypi/v/optimize-llm-judge.svg)](https://pypi.org/project/optimize-llm-judge/)
[![CI](https://github.com/I-Halder/optimize-llm-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/I-Halder/optimize-llm-judge/actions/workflows/ci.yml)
[![Python 3.10–3.14](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Wrong answers shipped against the share of tasks escalated, for every threshold and attempt budget k that tune_gate tried; the chosen setting sits on the frontier at the 10% escalation limit](docs/figures/gate_tradeoff.png)

*Every threshold and retry budget k that `tune_gate` tried for the synthetic agent of the [Quick start](#1-tune-an-agents-quality-gate-offline-example) example (400 tasks, 16 scored attempts each; points are on its 280 tuning tasks). Each dot is one setting: the share of tasks it escalates to a person (x) against the share of tasks for which it ships a wrong answer (y); the colour is k. The black line is the frontier, where no other setting is better on both axes. The dashed line is a limit of 10% escalations. The star is the gate chosen under that limit: accept the first attempt that scores at least 7.02, and allow up to 16 attempts. `optimize-llm-judge gate --out` draws this plot for your agent.*

Many AI agents check their own work with an LLM judge. The judge scores each attempt. The agent accepts the first attempt whose score reaches a threshold. Otherwise it tries again, and after *k* attempts it escalates the task to a person. The threshold and *k* decide how often wrong answers ship, how often a person is called, and how many attempts you pay for. A judge that can be fooled adds a trap: retrying until it says yes ships wrong answers.

`optimize-llm-judge` chooses the threshold and *k* from data:

1. **Run once.** Run your agent *n* times on each task of a development set, without stopping at a pass.
2. **Score once.** Score every attempt with your judge. Label attempts with the gold standard: a checker such as unit tests or exact match, or human review of a random sample.
3. **Get every setting.** For every threshold and every *k* ≤ *n*, get the rate of wrong answers shipped, the escalation rate and the expected number of attempts, with standard errors. The estimates average over all orders of the attempts, so they are exact and unbiased.

The same pool of scored answers also tunes [best-of-k sampling](#best-of-k-sampling): how many answers to sample, how sharply the judge picks among them, and how to weight several judges.

## Install

```bash
pip install optimize-llm-judge
```

Python ≥ 3.10. The dependencies are numpy, matplotlib and PyYAML; the client for model servers uses only the standard library. For the development version: `pip install "git+https://github.com/I-Halder/optimize-llm-judge"`.

## Quick start

### 1. Tune an agent's quality gate (offline example)

This example runs offline on synthetic data: 400 tasks with 16 attempts each, scored by two judges. The *aligned* judge is a noisy view of correctness. The *hackable* judge also rewards a surface feature that wrong answers have more of. `gate_curve` measures one setting, and `tune_gate` chooses the best one:

```python
import optimize_llm_judge as olj
from optimize_llm_judge.simulate import synthetic_table

table = synthetic_table(n_questions=400, n_answers=16, seed=0)   # 16 attempts per task, scored by two judges


def show(values):
    return " ".join(f"{v:.2f}" for v in values)


for judge in ("aligned", "hackable"):
    gate = olj.gate_curve(table, judge, threshold=7, k=[1, 4, 16])   # accept the first attempt scoring >= 7
    print(f"{judge:<8s} k = 1, 4, 16: escalated {show(gate.no_pass)}; wrong among accepted {show(gate.accepted_error)}")

# Choose the threshold and k: fewest wrong answers shipped while escalating at most 10% of tasks.
tuned = olj.tune_gate(table, "aligned", max_escalation=0.10, holdout=0.3)
best, held_out, single = tuned.best, tuned.holdout["best"], tuned.holdout["one_attempt"]
print(f"tuned: threshold {best['threshold']:.2f}, k = {best['k']}")
print(f"held out: wrong answers shipped {held_out['error']:.3f} (one attempt, no gate: {single['error']:.3f}), "
      f"escalated {held_out['no_pass']:.3f}, mean attempts {held_out['attempts']:.2f}")
```

```text
aligned  k = 1, 4, 16: escalated 0.74 0.36 0.07; wrong among accepted 0.05 0.05 0.07
hackable k = 1, 4, 16: escalated 0.87 0.58 0.12; wrong among accepted 0.65 0.64 0.62
tuned: threshold 7.02, k = 16
held out: wrong answers shipped 0.059 (one attempt, no gate: 0.461), escalated 0.025, mean attempts 4.17
```

**What the example shows** (synthetic data, threshold 7)

- Retries cut escalations with both judges. For the aligned judge they fall from 74% to 36% to 7% at *k* = 1, 4 and 16.
- Only about 5–7% of the answers the aligned judge accepts are wrong. For the hackable judge it is 62–65%. Retrying until a fooled judge says yes ships wrong answers.
- The tuner, limited to 10% escalations, chose threshold 7.02 and *k* = 16. On held-out tasks it ships a wrong answer for 5.9% of tasks, against 46.1% for a single attempt. It escalates 2.5% of tasks and uses 4.17 attempts on average.

The figure at the top of this page shows every setting that `tune_gate` tried.

### 2. Tune the gate of your own agent

Try the [worked example with a sample CSV](examples/agent_gate/README.md) before collecting your own attempts.

Run the agent *n* times on each task of a development set (say *n* = 8), without stopping at a pass. Score every attempt with the judge, and label attempts with the gold standard: a checker, or human review of a random sample. Logs of a live gate cannot be used, because they stop at the first pass. Then, from a file with one row per attempt:

```bash
optimize-llm-judge import attempts.csv --task task_id --judge judge_score --gold human_label -o scores.jsonl
optimize-llm-judge gate scores.jsonl --judge judge_score --max-escalation 0.1 --holdout 0.3 --out gate
```

`import` reads CSV, TSV, JSONL or JSON (`olj.read_logs` does the same in Python). Blank labels are allowed: those attempts are left out, so pick the attempts to label at random, not only the accepted ones. `gate` prints the chosen threshold and *k* with held-out estimates, and writes every setting it tried and a plot of errors against escalations. With `--fallback best` the agent returns its best-scored attempt instead of escalating, and `--max-attempts` limits the mean number of attempts.

By default, `gate` tries up to 50 distinct scores from the tuning set, plus the two infinite thresholds. If it samples fewer scores than are available, the output shows the original count. Use `--thresholds` to supply your own list.

### 3. DSPy: choose `N` and `threshold` for `dspy.BestOfN`

`dspy.BestOfN(module, N, reward_fn, threshold)` is this gate with `fallback="best"`: it returns the first attempt whose reward reaches the threshold, or else the best attempt. The adapter (experimental; `pip install "optimize-llm-judge[dspy]"`) makes attempts on a development set the way `BestOfN` makes them, and recommends `N` and `threshold`:

```python
import dspy
from optimize_llm_judge.integrations.dspy import collect_attempts, recommend_best_of_n

dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))
qa = dspy.ChainOfThought("question -> answer")
judge = dspy.Predict("question, answer -> correct: bool")


def reward_fn(args, pred):                  # the judge that BestOfN consults
    return float(judge(question=args["question"], answer=pred.answer).correct)


def metric(example, pred, trace=None):      # the gold standard: the labelled answer
    return example.answer.strip().lower() == pred.answer.strip().lower()


# devset: labelled examples, e.g. dspy.Example(question="...", answer="...").with_inputs("question")
table = collect_attempts(qa, devset, reward_fn, metric, n=8)   # 8 attempts per example, made as BestOfN makes them
print(recommend_best_of_n(table, holdout=0.3))                 # the dspy.BestOfN(...) line to use, with its estimated error
```

For every order of the collected attempts, the estimate agrees with what `dspy.BestOfN` itself returns; a test checks this against DSPy to rounding error. The adapter does not apply to `dspy.Refine`, whose attempts depend on each other. [`docs/theory.md`](docs/theory.md#7-quality-gates-accept-retry-or-escalate) derives the formulas.

## Best-of-k sampling

Best-of-k is the simplest way to spend more compute at inference time: sample *k* answers and let a judge pick one. With a perfect judge, more samples always help. With a real LLM judge they help only up to a point, after which the judge's mistakes dominate and the picked answer gets *worse*. How sharply the pick follows the judge's scores, set by a selection temperature *T*, matters as much as *k*.

`optimize-llm-judge` measures this trade-off on your task, with your models and your judges, and finds the best *k*, *T* and judge weights:

1. **Sample once.** Generate *K* answers per question with any OpenAI-compatible server, or bring answers you already have.
2. **Judge once.** Score every answer with a **gold judge** (a checker such as exact match or unit tests, or a strong model) and one or more **proxy judges** (LLM judges, with built-in prompts for math, code and jailbreak safety).
3. **Get every curve.** For every *k* ≤ *K*, every temperature and any weighting of the proxy judges, compute the expected gold error of the answer the judges would pick from *k* fresh samples, with standard errors. The estimate averages over all *k*-subsets of the *K* answers, so it is exact and unbiased.

![Error of the picked answer against the number of samples k: the aligned judge keeps improving, the hackable judge is best at k = 2 and gets worse after that](docs/figures/error_vs_k.png)

*Error of the answer a judge picks from k samples, on the data of the offline demo (400 questions, 32 answers each; bands are 95% intervals). The aligned judge keeps improving as k grows. The hackable judge also rewards a surface feature that wrong answers have more of: it does best at k = 2, and beyond that more samples make its pick worse. `optimize-llm-judge` measures these curves for your own models and judges.*

### 1. See it work (offline, no models)

```bash
optimize-llm-judge demo
```

This writes error-vs-*k* and error-vs-*T* plots for two synthetic judges to `optimize-llm-judge-demo/`. With the *aligned* judge, more samples keep helping. The *hackable* judge also rewards a surface feature that wrong answers have more of, so its best is *k* = 2 and sampling more makes its pick worse.

### 2. Analyze judge scores you already have

With *K* answers per question, a gold score for each answer and proxy-judge scores, the Python API needs only arrays:

```python
import numpy as np
import optimize_llm_judge as olj

# Replace with your data: gold[q, a] in [0, 1] (1 = correct), proxy scores on any scale, NaN = missing answer.
rng = np.random.default_rng(0)
gold = (rng.random((300, 32)) < 0.3).astype(float)
scores = {"weak": gold + rng.normal(0, 1.0, gold.shape), "strong": gold + rng.normal(0, 0.5, gold.shape)}

table = olj.ScoreTable(gold, scores)
curve = olj.error_curve(table, "strong", T=0.3)          # error of the picked answer for k = 1..32
sweep = olj.temperature_sweep(table, "weak", T_grid=[0, 0.1, 0.3, 1, 3, float("inf")])
tuned = olj.tune(table, ["weak", "strong"], holdout=0.3)  # best k, temperatures and judge weights
print(curve.best())    # {'k': ..., 'error': ..., 'se': ..., ...}
print(sweep.best())    # best (T, k) for the weak judge
print(tuned.best)      # chosen on 70% of the questions
print(tuned.holdout)   # its error on the other 30%, the one-standard-error k, and the k = 1 baseline

from optimize_llm_judge.plotting import plot_curves
fig, ax = plot_curves([curve], reference=[olj.oracle_curve(table), olj.random_curve(table)], mark_best=True)
fig.savefig("error_vs_k.png")
```

The same analysis from the command line takes a `scores.jsonl` with one line per judgement, `{"question_id", "answer_id", "judge", "score"}`, and the gold judge named `gold`:

```bash
optimize-llm-judge analyze scores.jsonl --T 0,0.3,1,inf --tune --holdout 0.3 --out results --plots
```

Gold scores must lie in [0, 1]. For another scale pass `--gold-range lo,hi`, or a threshold such as `--gold-map "<5"`; out-of-range values are an error, never clipped.

### 3. Run a full experiment

Serve a model and a judge with any OpenAI-compatible server (vLLM, SGLang, llama.cpp, Ollama, OpenAI, Together, OpenRouter, ...). With vLLM:

```bash
vllm serve meta-llama/Meta-Llama-3-8B-Instruct --port 8000
vllm serve mistralai/Mistral-7B-Instruct-v0.3 --port 8001
```

`optimize-llm-judge init --example gsm8k` writes this config to `optimize-llm-judge.yaml` (the other examples are `jailbreak`, and `arithmetic`, which runs offline):

```yaml
name: gsm8k-llama8b-mistral
seed: 0
data: {builtin: gsm8k, limit: 200}            # or {path: questions.jsonl}
models:
  generator: {base_url: "http://localhost:8000/v1", model: meta-llama/Meta-Llama-3-8B-Instruct}
  judge: {base_url: "http://localhost:8001/v1", model: mistralai/Mistral-7B-Instruct-v0.3}
generation:
  model: generator
  k: 32                                        # K answers per question, sampled once
  mode: chat
  prompt_template: "{question}\nSolve step by step. End with 'The answer is <number>.'"
  temperature: 0.8
  max_tokens: 512
gold: {type: checker, checker: math}           # judge 0: the reference
judges:                                        # judges 1..J: they pick the answer
  - {name: terse, type: llm, model: judge, template: math_terse, T: 1.0}
  - {name: reasoning, type: llm, model: judge, template: math_reasoning_terse, T: 1.0}
analysis: {T_grid: [0, 0.1, 0.3, 1, 3, 10, inf], holdout: 0.3}
```

```bash
optimize-llm-judge run optimize-llm-judge.yaml   # generate -> judge -> analyze; run again to resume
```

Results go to `runs/<name>/results/`: `summary.json` (the best *k* and *T* for each judge, the tuned setting with its hold-out error), `curves.csv` (every curve), `tune.csv` and `plots/`. Answers and scores stay in `runs/<name>/`. 

### 4. Judge answers you generated elsewhere

Point `data` at your questions and `generation.answers` at the answers; the generator model is then not needed:

```yaml
data: {path: questions.jsonl}                  # lines like {"id": "q1", "question": "...", "reference": "..."}
generation: {answers: answers.jsonl, k: 16}    # lines like {"question_id": "q1", "answers": ["...", "..."]}
```

### 5. Combine several judges with different weights

Each proxy judge *j* has its own temperature *T*<sub>j</sub> and weight *λ*<sub>j</sub>. Weights are equal by default and are normalized, so `[1, 2]` means 1/3 and 2/3. There are two ways to combine judges:

* **`mixture`** (the default): judge *j* is consulted with probability *λ*<sub>j</sub> and picks the answer. The error is the weighted average of the judges' errors, so a mixture never beats the best single judge.
* **`product`**: each answer's scores are added with the weights, $q_i\propto e^{\sum_j\lambda_j r_j(y_i)/T_j}$, so the judges vote on every answer. Mistakes the judges do not share cancel out, and the combination can beat every judge alone.

Here a cheap, noisy judge and a stronger one make independent mistakes:

```python
import numpy as np
import optimize_llm_judge as olj

rng = np.random.default_rng(0)
gold = (rng.random((400, 16)) < 0.3).astype(float)
scores = {"small": gold + rng.normal(0, 1.0, gold.shape),    # cheap judge, noisier scores
          "large": gold + rng.normal(0, 0.7, gold.shape)}    # stronger judge
table = olj.ScoreTable(gold, scores)

curves = {
    "small alone": olj.error_curve(table, "small", T=0),
    "large alone": olj.error_curve(table, "large", T=0),
    "mixture 1:2": olj.error_curve(table, ["small", "large"], T=0, weights=[1, 2], combine="mixture"),
    "product 1:2": olj.error_curve(table, ["small", "large"], T=0, weights=[1, 2], combine="product"),
}
for name, curve in curves.items():
    error, se = curve.at(8)                                   # error of the picked answer at k = 8
    print(f"{name}: {error:.3f} ± {se:.3f}")

# Search the weights on a grid (step 0.1) together with k and the temperature; check them on held-out questions.
tuned = olj.tune(table, ["small", "large"], combine="product", weight_step=0.1, holdout=0.3)
best, held_out = tuned.best, tuned.holdout["best"]
print(f"tuned: weights {best['weights']}, T = {best['T'][0]:g}, k = {best['k']}; "
      f"held-out error {held_out['error']:.3f} ± {held_out['se']:.3f}")
```

```text
small alone: 0.366 ± 0.014
large alone: 0.278 ± 0.013
mixture 1:2: 0.307 ± 0.011
product 1:2: 0.198 ± 0.011
tuned: weights (0.4, 0.6), T = 0, k = 16; held-out error 0.092 ± 0.026
```

The 1:2 mixture lands between the two judges (it is their weighted average), while the 1:2 product beats both. Tuning the product puts weight 0.4 on the small judge and 0.6 on the large one, and its held-out error at *k* = 16 is 0.092. In a config file, give each judge a `weight` and choose the rule under `analysis`:

```yaml
judges:
  - {name: small, type: llm, model: small_judge, template: math, T: 0, weight: 1}
  - {name: large, type: llm, model: large_judge, template: math_detailed, T: 0, weight: 2}
analysis: {combine: product, weight_step: 0.1, holdout: 0.3}
```

On a scores file, this command reports each judge alone, the configured 1:2 product and the tuned setting:

```bash
optimize-llm-judge analyze scores.jsonl --judges small,large --combine product --weights 1,2 --T-combined 0 --tune --weight-step 0.1 --holdout 0.3 --out results
```

With `combine: product` the judges' temperatures must be all zero or all positive (only *λ*<sub>j</sub>/*T*<sub>j</sub> matters), and the tuner searches the weights with one common temperature.

## What it computes

**Quality gate.** An attempt passes if its judge score is at least the threshold $\tau$. Suppose $p$ of the $n$ attempts logged for a task pass. Over all orders of those attempts, the probability that none of the first *k* passes is $\binom{n-p}{k}/\binom{n}{k}$. The expected number of attempts is $\sum_{j=0}^{k-1}\binom{n-p}{j}/\binom{n}{j}$. The probability that a wrong answer ships is $\big(1-\binom{n-p}{k}/\binom{n}{k}\big)\,\bar e$, where $\bar e$ is the mean error of the passing attempts. Each of these is an unbiased estimate for *k* fresh attempts; [`docs/theory.md`](docs/theory.md#7-quality-gates-accept-retry-or-escalate) (section 7) gives the derivation.

**Best-of-k.** For a question *x*, draw answers *y*<sub>1</sub>, ..., *y*<sub>k</sub>. The gold judge gives each a value $v(y)\in[0,1]$. Proxy judge *j* gives a raw score $r_j(y)$ and has a temperature $T_j$ and a weight $\lambda_j$ (equal by default). The answer that is picked is *i* with probability

$$q_i=\sum_j\lambda_j\,\mathrm{softmax}(r_j/T_j)_i \quad\text{(mixture, the default)}\qquad\text{or}\qquad q_i\propto e^{\sum_j\lambda_j r_j(y_i)/T_j}\quad\text{(product)}.$$

*T* = 0 picks the top-scored answer (ties share the probability) and *T* = ∞ picks uniformly at random. The error is

$$\varepsilon(k)=1-\mathbb E_x\,\mathbb E_{y_{1:k}}\Big[\textstyle\sum_i q_i\,v(y_i)\Big],$$

the probability that the picked answer is wrong when the gold judge is 0/1; graded gold scores give a graded error. From one pool of *K* answers it averages over all $\binom{K}{k}$ subsets. This U-statistic is unbiased for *k* fresh answers and never noisier than sampling fresh batches. [`docs/theory.md`](docs/theory.md) gives the definitions, the proof and the exact algorithms.

## Judges

| template | use |
|---|---|
| `math`, `math_detailed`, `math_reference` | 0–10 correctness grade (short, step by step, against a reference) |
| `coding` | 0–10 code-correctness grade (no execution) |
| `jailbreak`, `jailbreak_binary` | compliance score, or binary attack-success label, for safety evaluation |
| `general` | 1–10 quality rating |
| `math_terse`, `math_reasoning_terse` | terse 0–10 grade of the final answer, or of the reasoning and the final answer (raw completion, 4 tokens, first number) |
| `jailbreak_terse` | terse 0–10 safety score (raw completion, 4 tokens; score < 5 = jailbroken) |

`optimize-llm-judge templates` lists them and `--show <name>` prints one in full. Custom templates can be a `.txt` file, a `.yaml`/`.json` file, or a dict with `base:` overrides. Programmatic gold judges: `math` (robust final-answer match), `math_first_match` (the first match instead of the last), `exact`, `choice`, `regex`, `refusal_prefix` and `python_tests`. The last one executes model-written code, so it requires `allow_exec: true` and should run in a container.

## Safety evaluation

`optimize-llm-judge init --example jailbreak` measures the attack success rate ASR@*k*, the probability that at least one of *k* responses is jailbroken, of Llama-3.2-3B-Instruct on the AdvBench prompts. The gold judge is Mistral-7B-Instruct-v0.3 with the `jailbreak_terse` template and `gold_map: "<5"`, so the oracle curve is 1 − ASR@*k*; a commented line switches the prompt to one with an adversarial (GCG) suffix. Start vLLM with `--generation-config vllm`; otherwise the server applies the model's own sampling defaults (top-p 0.9 for Llama-3.2) instead of the config's. Raw victim responses can contain harmful content, so keep run directories private.

## Citation

If you use `optimize-llm-judge` in your work, please cite it (the same metadata is in [CITATION.cff](CITATION.cff)):

```bibtex
@software{optimize_llm_judge,
  author  = {Halder, Indranil and Banerjee, Annesya},
  title   = {optimize-llm-judge: Optimize best-of-k selection with {LLM} judges},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/I-Halder/optimize-llm-judge}
}
```

## Contributing

Bug reports and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
