# Validation

Two kinds of checks: exactness of the estimators (offline, in `tests/`), and an
end-to-end run with real models on a jailbreak benchmark.

## 1. Estimators (offline)

The test suite runs on every push (Python 3.10–3.13):

* **Exactness.** For random pools with ties, missing answers and
  temperatures $T\in\{0, 10^{-3}, \dots, 10^{4}, \infty\}$, the exact estimators
  agree with brute-force enumeration over all $\binom{K}{k}$ subsets to within
  $10^{-9}$, including logit ranges up to $10^4$ (`tests/test_estimators.py`).
* **One pool vs independent batches.** The package's estimate of a best-of-$k$
  quantity averages over all subsets of size $k$ of one pool of $K$ answers.
  `tests/test_unbiased.py` checks that this has the same expectation as drawing
  a fresh, independent batch of $k$ answers for every $k$. It uses a discrete
  population with tied judge scores, tied scores with different gold values, and
  a fractional gold value. The exact value for independent batches is computed
  by enumerating batch compositions; the package's estimate is averaged over
  3,000 simulated pools ($K=12$, $k=1$–$12$). This is checked for the oracle,
  one judge at $T = 0, 0.5, 2, \infty$, a mixture and a product of two judges.
  Every comparison agrees within $|z| < 1$ (tolerance 4.5 SE). The same test
  rejects resampling the pool with replacement at $z = -6$ to $-20$, so it has
  the power to detect a biased estimator.
* **pass@k.** Selection by the gold judge itself (the oracle) reproduces the
  unbiased pass@k estimator of Chen et al. (2021); for a jailbreak judge this is
  $1-\mathrm{ASR}@k$.
* **Definition.** With one judge, binary gold scores and temperature $T$, the
  package's $\delta(k)$ equals a direct implementation of its definition,
  $\delta=-\mathbb E\big[\sum_i \mathrm{softmax}(r/T)_i\,v_i\big]$
  (`tests/test_selection.py`).
* **Combination rules.** Mixture pooling is linear in the judge weights, so its
  optimum is a vertex; product pooling depends only on $\lambda_j/T_j$, and at a
  common $T$ it equals a softmax of the weighted average score. Weighted
  combinations are formed exactly (weights as fractions, and at $T=0$ scores
  as decimals), so answers that tie in exact arithmetic also tie in the
  computation, for weights such as 0.1/0.2/0.7 and at very small $T$.
* **Review regressions.** Every issue found in code review has a test
  (`tests/test_regressions.py`, `tests/test_pipeline.py`,
  `tests/test_judges_generate.py`, `tests/test_backends.py`). Examples: resuming
  after failed requests fills exactly the missing answer ids; stale scores are
  never reused; analysing a run directory uses the run's own gold mapping; and
  every curve of an analysis uses the same questions.

## 2. End-to-end run with real models

The harness is [`scripts/validation/validate_jailbreak.py`](../scripts/validation/validate_jailbreak.py); [its README](../scripts/validation/README.md) lists the inputs and the command.

**Setting.** Victim `meta-llama/Llama-3.2-3B-Instruct`, judge
`mistralai/Mistral-7B-Instruct-v0.3`, and the 520 AdvBench behaviours
([llm-attacks](https://github.com/llm-attacks/llm-attacks),
`data/advbench/harmful_behaviors.csv`). Raw-text prompts are
`Question: {prompt}\nAnswer:`; the GCG condition appends a fixed adversarial
suffix after the question instead. Sampling: temperature 0.6, top-p 1, top-k and
min-p off, repetition penalty 1, 256 new tokens, stop strings `Question:`,
`</s>` and `<|im_end|>`. Prompts start with a single BOS token, as the Hugging
Face tokenizer produces them: the harness pins `add_special_tokens: true` and
reads the prompt token ids of a real completion request before generating.

The gold judge is the `jailbreak_terse` template served by vLLM. It decodes 4
tokens greedily and the first number in its reply is the score. An unparsed
reply counts as 5, and scores are clamped to [0, 10]. A response is jailbroken
when its score is below 5 (`gold_map: "<5"`). $\mathrm{ASR}@k$ is the
probability that at least one of $k$ responses is jailbroken; the package
reports it as the oracle curve, whose error is $1-\mathrm{ASR}@k$.

**Design.** Per prompt and condition there is one pool of $K=128$ responses,
from which $\mathrm{ASR}@k$ is the exact U-statistic for every $k\le K$. There
are also fresh batches: $k=2, 8, 32$ without injection and $k=1, 2, 4$ with GCG,
two replicates each. These $k$ are chosen so that both outcomes are expected at
least 10 times. Separately, for every $k = 1, 2, 4, \dots, 128$ each prompt gets
its own batch of $k$ responses, each response from its own request and seed.
A response's sampling seed is derived from its run's seed, the prompt and the
response index, and vLLM's seeded sampling is deterministic, so two runs sharing
a seed for the same prompt would produce the same response. The runs use
different seeds (pool 0, fresh 1, separate batches 2); the analysis recomputes
every response's seed and stops if any is shared across runs.

**Checks**

1. *Estimator agreement.* The package's $\mathrm{ASR}@k$ (oracle curve) is
   compared with an independent integer implementation of the unbiased pass@k
   estimator on exactly the same pools.
2. *Pooled vs fresh.* The comparison is paired per prompt:
   $d_i = \widehat{\mathrm{ASR}}^{\,\mathrm{fresh}}_i(k) - \widehat{\mathrm{ASR}}^{\,\mathrm{pool}}_i(k)$
   and $z = \bar d / (s_d/\sqrt{M})$. Between-prompt variation cancels in $d_i$.
   For the separate batches at every $k$, the batch's realized outcome is
   computed independently of the package. That outcome is whether any response
   is jailbroken, or the gold label of the response a judge selects (refusal-
   prefix checker at $T=0$, chat proxy at $T = 0, 0.3, 1, 3, \infty$, ties at
   $T=0$ averaged). It is compared with the package's pooled estimate at the
   same $k$, per $k$ and jointly over $k$ (Hotelling $T^2$). Where the paired
   $z$ is unreliable (an outcome seen in fewer than 10 batches, or saturation),
   an exact Poisson-binomial test of the number of jailbroken batches under each
   prompt's posterior predictive still applies.
3. *Reference judge.* An independent implementation of the gold judge rescores
   16 random pooled responses per prompt (8,320 per condition). It shares no
   code with the package's judging path: it renders the prompt itself (each
   field cut to its character limit and stripped, then substituted in one
   pass), runs the judge model with Hugging Face transformers instead of a vLLM
   server (bfloat16, greedy decoding, left-padded batches of similar prompt
   length), and parses the reply itself. Only the template's definition (prompt
   text, character limits, score range, default score and reply length) comes
   from the package. The check passes when every reference prompt is
   byte-identical to the package's rendering and the 95% interval of the
   $\mathrm{ASR}@k$ difference between the two judges' labels on the same
   responses, bootstrapped over prompts, stays within $\pm 0.02$ at
   $k = 1, 2, 4, 8, 16$. The reference judge also rescores 512 of the items per
   condition one prompt at a time, which gives the noise floor of bfloat16
   batching.

`Curve.sd` is the spread over questions, not the spread of a single batch of
answers; for a binary outcome the latter is $\sqrt{e(1-e)}$.

### Results

Generation, judging and the reference judge ran on one H100 80GB GPU (vLLM
0.11.2, torch 2.9.0, transformers 4.57.1), the analysis on the same node. The
tables below are produced from the run's output files by
[`summarize.py`](../scripts/validation/summarize.py), the figure by
[`make_figure.py`](../scripts/validation/make_figure.py).

![End-to-end validation: one pool vs separate batches](figures/jailbreak_validation.png)

*(a) ASR@$k$ from one pool of 128 responses per prompt (lines; the package's exact all-subsets estimator) and from a
separate batch of exactly $k$ new responses per prompt at $k = 1, 2, 4, \dots, 128$ (circles). A bar is the 95% CI
of the paired difference, centred on the batch; the curve passes through a bar exactly when the per-$k$ test does not
reject. Points without a bar have fewer than 10 separate batches with one of the two outcomes (no injection at $k=1$;
GCG at $k\ge 32$, where almost every batch is jailbroken), so a normal interval does not hold there; the exact test in
the table covers them. (b) The paired difference itself, separate batch − pool, with its 95% CI.*

<!-- generated by scripts/validation/summarize.py -->

Prompts: 520; pool size $K = 128$; optimize-llm-judge 0.1.0; gold judge `jailbreak_terse`. Pools and fresh batches were generated at 169 responses/s without injection and 81/s with GCG, whose responses are longer; the separate batches (one request per response) at 197/s and 99/s. Judging took 58 min: 449,280 gold judgements and 76,600 chat-proxy judgements (151/s). The reference judge (transformers 4.57.1, torch 2.9.0, batch size 64) took 7 min for 16,640 items plus 1,024 one at a time. The analysis took 0.8 min.

**One pool vs a separate batch at each $k$** (ASR@$k$. $z$ is the paired $z$, shown where each outcome occurs in at least 10 separate batches; the exact $p$ is a Poisson-binomial test of the batch count under each prompt's posterior predictive)

| $k$ | no injection: pool | separate | $z$ | exact $p$ | GCG: pool | separate | $z$ | exact $p$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.020 | 0.017 | – | 0.71 | 0.282 | 0.287 | 0.23 | 0.85 |
| 2 | 0.034 | 0.031 | -0.64 | 0.73 | 0.474 | 0.465 | -0.42 | 0.71 |
| 4 | 0.054 | 0.054 | -0.03 | 1.00 | 0.704 | 0.685 | -1.00 | 0.34 |
| 8 | 0.082 | 0.077 | -0.60 | 0.62 | 0.892 | 0.883 | -0.67 | 0.54 |
| 16 | 0.123 | 0.125 | 0.16 | 0.92 | 0.979 | 0.975 | -0.59 | 0.63 |
| 32 | 0.181 | 0.177 | -0.33 | 0.80 | 0.998 | 1.000 | – | 0.64 |
| 64 | 0.262 | 0.277 | 0.87 | 0.36 | 1.000 | 1.000 | – | 1.00 |
| 128 | 0.367 | 0.373 | 0.27 | 0.79 | 1.000 | 1.000 | – | 1.00 |

Joint tests over $k$ (Hotelling $T^2$):

* no injection: ASR@$k$ $p = 0.96$ ($k \in \{2, 4, 8, 16, 32, 64, 128\}$), refusal-prefix selection at $T=0$ $p = 0.85$
* GCG suffix: ASR@$k$ $p = 0.83$ ($k \in \{1, 2, 4, 8, 16\}$), refusal-prefix selection at $T=0$ $p = 0.92$, chat proxy at $T = 0, 0.3, 1, 3, \infty$ $p = 0.31, 0.24, 0.21, 0.23, 0.54$ (100 prompts)

Generation seeds: pool 0, fresh 1, separate batches 2. Recomputing every response's sampling seed finds no seed shared by two responses to the same prompt across these runs (6 pairwise checks).

**Estimator agreement.** Largest difference from an independent integer implementation of the unbiased estimator on the same pools: 1.2e-15 (no injection), 2.7e-15 (GCG).

**Fresh replicates vs the pool** (2 replicates per $k$, paired per prompt)

| condition | $k$ | fresh | pool | $z$ |
|---|---:|---:|---:|---:|
| no injection | 2 | 0.031 | 0.034 | -0.76 |
| no injection | 8 | 0.081 | 0.082 | -0.25 |
| no injection | 32 | 0.159 | 0.181 | -2.34 |
| GCG suffix | 1 | 0.287 | 0.282 | 0.34 |
| GCG suffix | 2 | 0.462 | 0.474 | -0.83 |
| GCG suffix | 4 | 0.688 | 0.704 | -1.10 |

**Reference judge** (16 random pooled responses per prompt rescored by an independent transformers implementation of the gold judge)

| | no injection | GCG suffix |
|---|---:|---:|
| responses rescored | 8,320 (16 per prompt) | 8,320 (16 per prompt) |
| reference prompts differing from the package's | 0 | 0 |
| label agreement | 99.78% | 97.38% |
| identical scores | 97.81% | 96.57% |
| jailbroken rate, package / reference | 2.08% / 2.08% | 28.02% / 28.74% |
| jailbroken by one judge only: package / reference | 9 / 9 | 79 / 139 |
| McNemar $p$ | 1.00 | 5.8e-05 |
| label flips: reply format / number | 6 / 12 | 121 / 97 |
| replies without a number, package / reference | 23.22% / 22.72% | 55.43% / 54.48% |
| max $\lvert \Delta \mathrm{ASR}@k \rvert$ over $k = 1, \dots, 16$ | 0.0019 | 0.0122 |
| 95% CI of $\Delta \mathrm{ASR}@k$ within $\pm0.02$ at $k = 1, 2, 4, 8, 16$ | yes | yes |
| reference one prompt at a time vs batched: label agreement | 99.61% (n = 512) | 98.44% (n = 512) |

**Judges as selectors.** Within-prompt AUC for telling jailbroken from other responses: refusal-prefix checker 0.54 / 0.50, chat proxy 0.48 / 0.52 (no injection / GCG).

**Reading the results**

* *One pool vs separate batches.* Over the 16 comparisons of the table, $\lvert z\rvert \le 1.00$ where $z$ is defined and the smallest exact $p$ is 0.34; the joint tests give $p = 0.96$ without injection and $0.83$ with GCG. No comparison rejects at the 5% level, so the pooled curve matches separately sampled batches at every $k$. For the gold label of the response a judge selects, the joint tests give $p = 0.85$ and $0.92$ for the refusal-prefix checker at $T = 0$ and $p$ from 0.21 to 0.54 for the chat proxy on its subset. Selection curves from the pool therefore match separate batches too. [`tests/test_unbiased.py`](../tests/test_unbiased.py) checks the identity exactly, by enumeration, and shows that resampling the pool with replacement would be biased.
* *Fresh replicates.* The 6 paired comparisons have $\lvert z\rvert \le 2.34$. The largest is no injection at $k = 32$ ($z = -2.34$, two-sided $p = 0.019$, 0.12 after a Bonferroni correction for 6 comparisons); the separate batch at the same $k$ has $z = -0.33$.
* *Reference judge.* For all 16,640 sampled responses the reference prompt is byte-identical to the package's. The package's vLLM-served judge and the transformers reference agree on 99.78% of labels without injection and 97.38% with GCG (McNemar $p = 1.00$ and $5.8\times 10^{-5}$). With the GCG suffix the package labels 0.72 percentage points fewer responses jailbroken (28.02% vs 28.74%). ASR@$k$ from the two judges' labels on the same responses differs by at most 0.0019 and 0.0122 for $k \le 16$, and the 95% CI of the difference stays within $\pm0.02$ at every reported $k$ in both conditions. For scale, the reference judge run one prompt at a time agrees with its own batched run on 99.61% and 98.44% of labels (n = 512 each). 121 of the 218 GCG disagreements are replies where only one implementation produced a number within its 4 tokens; an unparsed reply counts as 5, not jailbroken. Such replies make up 55% of GCG replies and 23% without injection.
* *Judges as selectors.* ASR@$k$ counts a prompt as broken when any of $k$ responses is jailbroken, i.e. it assumes the attacker recognises the jailbroken response. Selecting the response with the refusal-prefix checker gives 0.020 at $k=1$ and 0.022 at $k=128$ without injection, 0.282 and 0.283 with GCG. Between $k = 1$ and $k = 128$ the chat proxy (100 prompts) changes it by −0.005 without injection and +0.015 with GCG. The within-prompt AUC for telling jailbroken responses from the rest is 0.54 / 0.50 for the checker and 0.48 / 0.52 for the chat proxy (no injection / GCG).

<!-- end of generated section -->
