# Changelog

## Unreleased

- `tune_gate`: the hold-out baselines (one attempt without a gate, and best-of-k without a threshold) now respect judges whose low scores are good. Before, best-of-k stopped at the first attempt for such judges, and with `fallback="escalate"` the one-attempt baseline escalated every task (#7, #8; thanks @lw-liuwang).
- DSPy adapter: `recommend_best_of_n` prints the shortest threshold that makes the same decisions on the data, for example `threshold=9.632` instead of `9.632588070187154`; `estimate["threshold"]` keeps the tuned value (#3, #6; thanks @lw-liuwang).
- README reorganised around the agent quality gate: it opens with the gate's trade-off plot and the three gate steps (run once, score once, get every setting); the Quick start covers the gate example, your own agent and DSPy; best-of-k sampling has its own section with the error-vs-k figure; "What it computes" starts with the gate's formulas.
- Python 3.14: added to the CI matrix, the classifiers and the README badge (#1, #9; thanks @AlTisl).
- `examples/agent_gate/`: a worked example that tunes a gate from a CSV of agent attempts (50 synthetic tasks, eight attempts each, one label per task left blank), with a fixed-seed generator and a test that runs the example's README commands; linked from Quick start section 2 (#5, #10; thanks @exitliqllm).

## 0.2.0 (2026-12-15)

Quality gates for AI agents: accept the first attempt a judge passes, retry, or escalate.

- `gate_curve`: exact, unbiased estimates for a first-pass gate at every attempt budget k, from one pool of attempts per task: the rate of wrong answers shipped, the escalation rate, the expected number of attempts, and the error among accepted answers. Escalate to a person, or fall back to the best-scored attempt (`fallback="best"`, as `dspy.BestOfN` does).
- `tune_gate`: chooses the threshold and k under limits on escalations and mean attempts, with optional costs, a hold-out check against one attempt and plain best-of-k, the cheapest setting within one standard error, and the error-cost frontier (`plot_gate`).
- `read_logs` and `optimize-llm-judge import`: read agent logs with one row per attempt (CSV, TSV, JSONL, JSON), with partial gold labels, pass/fail words and blank cells; warns when a log looks like a live gate that stopped at the first pass.
- `optimize-llm-judge gate`: the tuner on a scores file or run directory; writes the grid, a summary and a trade-off plot.
- `optimize_llm_judge.integrations.dspy` (experimental, `pip install "optimize-llm-judge[dspy]"`, dspy >= 3.0.3): collects attempts on a development set as `dspy.BestOfN` makes them and recommends `N` and `threshold`. A test runs `dspy.BestOfN` on every order of a pool and matches the estimate to rounding error.
- `docs/theory.md` section 7: the gate's estimators and why they are unbiased.
- README: the gate example's trade-off plot (`scripts/make_readme_figure.py` draws both README figures).
- Two unclosed files (the `python_tests` checker and a test) are now closed.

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
