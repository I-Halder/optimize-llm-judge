# Changelog

## 0.1.0 (2026-11-29)

First release, as `optimize-llm-judge`. Requires Python >= 3.10.

- Exact U-statistic estimators of the expected gold error of judge-based selection for every k up to the pool size: best-of-k (T = 0, ties split evenly), softmax at any temperature, and uniform selection.
- Several proxy judges combined by mixture (default) or product (log-linear) pooling, with per-judge temperatures and weights.
- Gold judge 0: programmatic checkers (math, exact match, multiple choice, regex, refusal prefixes, Python tests) or an LLM judge with normalise / invert / threshold mapping.
- Built-in judge templates for math, coding and jailbreak evaluation, including terse score-only variants (`math_terse`, `math_reasoning_terse`, `jailbreak_terse`) that read the first number in the reply.
- OpenAI-compatible backend (chat and raw completion, `n` sampling, retries with `Retry-After`, fast failure when the server is down, proxy support, secrets kept out of logs) using only the standard library.
- Resumable run directories whose records are bound to the question text, the answer text and the judge configuration; a lock against concurrent writers; recovery from a truncated last line.
- Every curve of an analysis uses the same questions and pools (`pool_policy`, `missing="drop"` applied once).
- Temperature sweeps, tuning with hold-out evaluation and the one-standard-error rule, plots, and a CLI.
- End-to-end validation with real models (Llama-3.2-3B-Instruct answering AdvBench, Mistral-7B-Instruct judging): one pool vs separately sampled batches at every k, and agreement with an independent transformers implementation of the judge (`docs/validation.md`, `scripts/validation/`).
- Tests that run the README's code, commands and configs, and keep `init --example` identical to `examples/`.
