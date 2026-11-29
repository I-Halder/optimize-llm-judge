"""Run configuration (YAML or JSON): loading, validation and path resolution.

Input paths in a config file (``data.path``, ``data.cache_dir``,
``generation.answers`` and template files) are relative to the config file;
``output_dir`` is relative to the current directory.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .backends import RESERVED_SAMPLING_KEYS

__all__ = ["load_config", "validate_config", "resolved_config", "parse_ks", "RESERVED_GOLD_NAME", "REDACTED"]

RESERVED_GOLD_NAME = "gold"
REDACTED = "<redacted>"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

_TOP = {"name", "output_dir", "seed", "data", "models", "generation", "gold", "judges", "analysis"}
_DATA = {"path", "builtin", "split", "id_field", "question_field", "reference_field", "limit", "shuffle", "cache_dir"}
_MODEL = {"type", "model", "base_url", "api_key_env", "timeout", "max_retries", "extra_body", "headers", "headers_env",
          "max_tokens_field", "supports_n", "name"}
_GEN = {"answers", "model", "k", "mode", "prompt_template", "system_prompt", "temperature", "top_p", "max_tokens",
        "stop", "n_per_request", "concurrency", "seed", "extra"}
_JUDGE = {"name", "type", "checker", "model", "template", "gold_map", "temperature", "max_tokens", "n_samples",
          "seed", "concurrency", "T", "weight", "higher_is_better", "sampling", "allow_exec", "options"}
_GOLD_ONLY = {"gold_map"}
_PROXY_ONLY = {"T", "weight"}
_ANALYSIS = {"k", "T_grid", "combine", "missing", "pool_policy", "tune", "holdout", "weight_step", "cost_per_sample",
             "plots", "method"}
_BUILTIN_DATA = ("gsm8k", "arithmetic")


def _read(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("reading YAML configs needs PyYAML (pip install pyyaml), or use a .json config") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the config must be a mapping")
    return data


def _float(x: Any, where: str, *, lo: float | None = None, hi: float | None = None, allow_inf: bool = False) -> float:
    if isinstance(x, bool):
        raise ValueError(f"{where} must be a number, got {x!r}")
    if isinstance(x, str) and x.strip().lower() in ("inf", "infinity", "+inf", ".inf"):
        v = math.inf
    else:
        try:
            v = float(x)
        except (TypeError, ValueError):
            raise ValueError(f"{where} must be a number, got {x!r}") from None
    if math.isnan(v) or (math.isinf(v) and not allow_inf):
        raise ValueError(f"{where} must be a finite number{' or inf' if allow_inf else ''}, got {x!r}")
    if lo is not None and v < lo:
        raise ValueError(f"{where} must be >= {lo:g}, got {x!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{where} must be <= {hi:g}, got {x!r}")
    return v


def _int(x: Any, where: str, *, lo: int | None = None) -> int:
    if isinstance(x, bool) or (isinstance(x, float) and not x.is_integer()):
        raise ValueError(f"{where} must be an integer, got {x!r}")
    try:
        v = int(x)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be an integer, got {x!r}") from None
    if lo is not None and v < lo:
        raise ValueError(f"{where} must be >= {lo}, got {x!r}")
    return v


def _bool(x: Any, where: str) -> bool:
    if not isinstance(x, bool):
        raise ValueError(f"{where} must be true or false, got {x!r}")
    return x


def _str_map(x: Any, where: str) -> dict[str, str]:
    if not isinstance(x, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in x.items()):
        raise ValueError(f"{where} must map strings to strings")
    return dict(x)


def parse_ks(spec: Any, where: str = "k") -> list[int] | None:
    """``None``, an integer, a list, or a string such as ``"1-16,32,64"``."""
    if spec is None:
        return None
    items: list[Any]
    if isinstance(spec, str):
        items = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a > b:
                    raise ValueError(f"{where}: empty range {part!r}")
                items.extend(range(a, b + 1))
            else:
                items.append(part)
    elif isinstance(spec, (list, tuple)):
        items = list(spec)
    else:
        items = [spec]
    ks = sorted({_int(x, where, lo=1) for x in items})
    if not ks:
        raise ValueError(f"{where} is empty")
    return ks


def _unknown(section: str, d: Mapping, allowed: set) -> None:
    extra = set(d) - allowed
    if extra:
        raise ValueError(f"unknown key(s) in {section}: {sorted(extra)}; allowed: {sorted(allowed)}")


def _mapping(x: Any, where: str) -> dict:
    if x is None:
        return {}
    if not isinstance(x, Mapping):
        raise ValueError(f"{where} must be a mapping")
    return dict(x)


def _validate_judge(spec: Any, where: str, models: Mapping, is_gold: bool) -> dict:
    spec = _mapping(spec, where)
    _unknown(where, spec, _JUDGE)
    wrong = (spec.keys() & _PROXY_ONLY) if is_gold else (spec.keys() & _GOLD_ONLY)
    if wrong:
        raise ValueError(f"{where}: {sorted(wrong)} only apply to {'proxy judges' if is_gold else 'the gold judge'}")
    kind = spec.setdefault("type", "llm")
    if kind not in ("llm", "checker"):
        raise ValueError(f"{where}.type must be 'llm' or 'checker'")
    if kind == "llm":
        if spec.get("model") not in models:
            raise ValueError(f"{where}.model must name an entry of 'models' (got {spec.get('model')!r})")
        spec.setdefault("template", "math")
        if not isinstance(spec["template"], (str, Mapping)):
            raise ValueError(f"{where}.template must be a template name, a file path or a mapping")
        if spec.get("temperature") is not None:
            spec["temperature"] = _float(spec["temperature"], f"{where}.temperature", lo=0.0)
        if spec.get("max_tokens") is not None:
            spec["max_tokens"] = _int(spec["max_tokens"], f"{where}.max_tokens", lo=1)
        spec["n_samples"] = _int(spec.get("n_samples", 1), f"{where}.n_samples", lo=1)
        if spec.get("seed") is not None:
            spec["seed"] = _int(spec["seed"], f"{where}.seed")
        sampling = _mapping(spec.get("sampling"), f"{where}.sampling")
        bad = sorted(set(sampling) & RESERVED_SAMPLING_KEYS)
        if bad:
            raise ValueError(f"{where}.sampling cannot set {bad}; use the judge's own options (temperature, max_tokens, ...)")
        spec["sampling"] = sampling
        for key in ("checker", "allow_exec", "options"):
            if key in spec:
                raise ValueError(f"{where}.{key} only applies to checker judges")
    else:
        if not spec.get("checker") or not isinstance(spec["checker"], (str, Mapping)):
            raise ValueError(f"{where} needs a 'checker' (name or mapping)")
        for key in ("model", "template", "temperature", "max_tokens", "n_samples", "seed", "sampling"):
            if key in spec:
                raise ValueError(f"{where}.{key} only applies to LLM judges")
        if "allow_exec" in spec:
            _bool(spec["allow_exec"], f"{where}.allow_exec")
        spec["options"] = _mapping(spec.get("options"), f"{where}.options")
    spec["concurrency"] = _int(spec.get("concurrency", 8), f"{where}.concurrency", lo=1)
    spec["higher_is_better"] = _bool(spec.get("higher_is_better", True), f"{where}.higher_is_better")
    if is_gold and not spec["higher_is_better"]:
        raise ValueError("gold.higher_is_better is not used: for a gold judge whose low scores mean success, set "
                         "gold_map: invert, or a threshold such as '<5'")
    if is_gold:
        if spec.get("gold_map") is not None:
            from .judges import GoldMap  # local import: judges imports templates and checkers

            GoldMap.from_spec(spec["gold_map"])  # syntax check
    else:
        name = spec.get("name")
        if not isinstance(name, str) or not _NAME.match(name) or name == RESERVED_GOLD_NAME:
            raise ValueError(f"{where}.name must match {_NAME.pattern} and not be {RESERVED_GOLD_NAME!r} (got {name!r})")
        spec["T"] = _float(spec.get("T", 1.0), f"{where}.T", lo=0.0, allow_inf=True)
        spec["weight"] = _float(spec.get("weight", 1.0), f"{where}.weight", lo=0.0)
    return spec


def validate_config(cfg: Mapping[str, Any]) -> dict:
    """Check a configuration and return a normalised copy (raises ``ValueError``)."""
    cfg = copy.deepcopy(dict(cfg))
    _unknown("config", {k for k in cfg if not k.startswith("_")}, _TOP)
    if not isinstance(cfg.get("name"), str) or not _NAME.match(cfg["name"]):
        raise ValueError(f"config needs a 'name' matching {_NAME.pattern}")
    cfg["seed"] = 0 if cfg.get("seed") is None else _int(cfg["seed"], "seed")
    if cfg.get("output_dir") is not None and not isinstance(cfg["output_dir"], str):
        raise ValueError("output_dir must be a path")

    data = _mapping(cfg.get("data"), "data")
    _unknown("data", data, _DATA)
    if bool(data.get("path")) == bool(data.get("builtin")):
        raise ValueError("data needs exactly one of 'path' or 'builtin'")
    if data.get("builtin") and data["builtin"] not in _BUILTIN_DATA:
        raise ValueError(f"data.builtin must be one of {_BUILTIN_DATA}")
    if data.get("limit") is not None:
        data["limit"] = _int(data["limit"], "data.limit", lo=1)
    if "shuffle" in data:
        _bool(data["shuffle"], "data.shuffle")
    cfg["data"] = data

    models = _mapping(cfg.get("models"), "models")
    for mname, spec in list(models.items()):
        where = f"models.{mname}"
        if not isinstance(mname, str) or not _NAME.match(mname):
            raise ValueError(f"model names must match {_NAME.pattern} (got {mname!r})")
        spec = _mapping(spec, where)
        if "api_key" in spec:
            raise ValueError(f"{where}: put the key in an environment variable and set api_key_env")
        kind = spec.get("type", "openai")
        if kind not in ("openai", "openai_compatible", "vllm", "simulated"):
            raise ValueError(f"{where}.type must be 'openai' (any OpenAI-compatible server) or 'simulated'")
        if kind != "simulated":
            _unknown(where, spec, _MODEL)
            if not isinstance(spec.get("model"), str):
                raise ValueError(f"{where} needs a 'model'")
            if "headers" in spec:
                spec["headers"] = _str_map(spec["headers"], f"{where}.headers")
            if "headers_env" in spec:
                spec["headers_env"] = _str_map(spec["headers_env"], f"{where}.headers_env")
            if "extra_body" in spec:
                spec["extra_body"] = _mapping(spec["extra_body"], f"{where}.extra_body")
                bad = sorted(set(spec["extra_body"]) & RESERVED_SAMPLING_KEYS)
                if bad:
                    raise ValueError(f"{where}.extra_body cannot set {bad}; use the generation or judge options")
            if spec.get("max_tokens_field", "auto") not in ("auto", "max_tokens", "max_completion_tokens"):
                raise ValueError(f"{where}.max_tokens_field must be auto, max_tokens or max_completion_tokens")
        models[mname] = spec
    cfg["models"] = models

    gen = _mapping(cfg.get("generation"), "generation")
    _unknown("generation", gen, _GEN)
    if gen.get("k") is not None:
        gen["k"] = _int(gen["k"], "generation.k", lo=1)
    if gen.get("answers"):
        extra = set(gen) - {"answers", "k"}
        if extra:
            raise ValueError(f"generation.answers imports answers; {sorted(extra)} would be ignored, remove them")
    else:
        if gen.get("model") not in models:
            raise ValueError("generation.model must name an entry of 'models' (or set generation.answers)")
        if gen.get("k") is None:
            raise ValueError("generation.k is required")
        gen.setdefault("mode", "chat")
        if gen["mode"] not in ("chat", "completion"):
            raise ValueError("generation.mode must be 'chat' or 'completion'")
        gen.setdefault("prompt_template", "{question}")
        if not isinstance(gen["prompt_template"], str) or "{question}" not in gen["prompt_template"]:
            raise ValueError("generation.prompt_template must contain {question}")
        if gen["mode"] == "completion" and gen.get("system_prompt"):
            raise ValueError("generation.system_prompt is only used in chat mode")
        if gen.get("temperature", 1.0) is not None:
            gen["temperature"] = _float(gen.get("temperature", 1.0), "generation.temperature", lo=0.0)
        if gen.get("top_p") is not None:
            gen["top_p"] = _float(gen["top_p"], "generation.top_p", lo=0.0, hi=1.0)
        if gen.get("max_tokens", 1024) is not None:
            gen["max_tokens"] = _int(gen.get("max_tokens", 1024), "generation.max_tokens", lo=1)
        stop = gen.get("stop")
        if stop is not None and not (isinstance(stop, str) or (isinstance(stop, list) and all(isinstance(s, str) for s in stop))):
            raise ValueError("generation.stop must be a string or a list of strings")
        gen["n_per_request"] = _int(gen.get("n_per_request", 32), "generation.n_per_request", lo=1)
        gen["concurrency"] = _int(gen.get("concurrency", 8), "generation.concurrency", lo=1)
        if "seed" not in gen:
            gen["seed"] = cfg["seed"]
        elif gen["seed"] is not None:  # an explicit null sends no seed
            gen["seed"] = _int(gen["seed"], "generation.seed")
        gen["extra"] = _mapping(gen.get("extra"), "generation.extra")
        bad = sorted(set(gen["extra"]) & RESERVED_SAMPLING_KEYS)
        if bad:
            raise ValueError(f"generation.extra cannot set {bad}; use the dedicated generation options")
    cfg["generation"] = gen

    if "gold" not in cfg:
        raise ValueError("config needs a 'gold' judge (judge 0)")
    cfg["gold"] = _validate_judge(cfg["gold"], "gold", models, True)
    judges_in = cfg.get("judges") or []
    if not isinstance(judges_in, list):
        raise ValueError("judges must be a list")
    judges = [_validate_judge(s, f"judges[{i}]", models, False) for i, s in enumerate(judges_in)]
    names = [j["name"] for j in judges]
    if len(set(names)) != len(names):
        raise ValueError(f"judge names must be unique, got {names}")
    if judges and not any(j["weight"] > 0 for j in judges):
        raise ValueError("at least one judge needs a positive weight")
    cfg["judges"] = judges

    ana = _mapping(cfg.get("analysis"), "analysis")
    _unknown("analysis", ana, _ANALYSIS)
    ana["k"] = parse_ks(ana.get("k"), "analysis.k")
    if ana.get("T_grid") is not None:
        grid = ana["T_grid"] if isinstance(ana["T_grid"], list) else [ana["T_grid"]]
        if not grid:
            raise ValueError("analysis.T_grid is empty")
        ana["T_grid"] = [_float(t, "analysis.T_grid", lo=0.0, allow_inf=True) for t in grid]
    for key, allowed, default in (("combine", ("mixture", "product"), "mixture"), ("missing", ("min", "drop", "error"), "min"),
                                  ("pool_policy", ("strict", "common"), "strict"), ("method", ("exact", "mc", "brute"), "exact")):
        ana.setdefault(key, default)
        if ana[key] not in allowed:
            raise ValueError(f"analysis.{key} must be one of {allowed}")
    ana["holdout"] = _float(ana.get("holdout", 0.0), "analysis.holdout", lo=0.0)
    if ana["holdout"] >= 1.0:
        raise ValueError("analysis.holdout is a fraction of questions in [0, 1)")
    ana["weight_step"] = _float(ana.get("weight_step", 0.25), "analysis.weight_step", lo=1e-6, hi=1.0)
    ana["cost_per_sample"] = _float(ana.get("cost_per_sample", 0.0), "analysis.cost_per_sample", lo=0.0)
    for key in ("tune", "plots"):
        ana[key] = _bool(ana.get(key, True), f"analysis.{key}")
    if ana["combine"] == "product":
        Ts = {j["T"] for j in judges if j["weight"] > 0 and not math.isinf(j["T"])}
        if 0.0 in Ts and len(Ts) > 1:
            raise ValueError("product pooling cannot mix T = 0 with T > 0; use a common temperature or positive temperatures")
    cfg["analysis"] = ana
    return cfg


def _abs(p: str, base: Path) -> str:
    path = Path(p).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def load_config(source: str | Path | Mapping[str, Any]) -> dict:
    """Load, validate and resolve a run configuration.

    Relative input paths are made absolute against the config file's
    directory (the current directory for a mapping, unless it carries
    ``_base_dir``).
    """
    if isinstance(source, Mapping):
        raw = copy.deepcopy(dict(source))
        base = Path(raw.get("_base_dir") or Path.cwd())
    else:
        path = Path(source)
        raw = _read(path)
        base = path.resolve().parent
    cfg = validate_config(raw)
    base = base.resolve()
    cfg["_base_dir"] = str(base)
    if cfg["data"].get("path"):
        cfg["data"]["path"] = _abs(cfg["data"]["path"], base)
    if cfg["data"].get("cache_dir"):
        cfg["data"]["cache_dir"] = _abs(cfg["data"]["cache_dir"], base)
    if cfg["generation"].get("answers"):
        cfg["generation"]["answers"] = _abs(cfg["generation"]["answers"], base)
    from .templates import BUILTIN_TEMPLATES

    for spec in [cfg["gold"], *cfg["judges"]]:
        tpl = spec.get("template")
        if isinstance(tpl, str) and tpl not in BUILTIN_TEMPLATES:
            resolved = Path(_abs(tpl, base))
            if not resolved.exists():
                raise ValueError(f"template {tpl!r} is neither a built-in template nor a file (looked for {resolved})")
            spec["template"] = str(resolved)
    return cfg


def resolved_config(cfg: Mapping[str, Any]) -> dict:
    """The configuration as written to ``<run>/config.json``.

    Templates are embedded in full (so the run directory alone reproduces the
    judges), input paths are absolute, header values are redacted and
    internal keys are dropped.
    """
    from ._version import __version__
    from .templates import get_template

    out = {k: copy.deepcopy(v) for k, v in cfg.items() if not k.startswith("_")}
    for spec in [out["gold"], *out["judges"]]:
        if spec.get("type", "llm") == "llm":
            spec["template"] = get_template(spec["template"]).to_dict()
    for spec in out.get("models", {}).values():
        if isinstance(spec.get("headers"), Mapping):
            spec["headers"] = {k: REDACTED for k in spec["headers"]}
    out["_optimize_llm_judge_version"] = __version__
    return out
