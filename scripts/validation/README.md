# End-to-end validation

`validate_jailbreak.py` runs the package end to end with real models on a
jailbreak benchmark. It checks the package's single-pool estimates against
separately sampled batches, and its judge against an independent
implementation. [`docs/validation.md`](../../docs/validation.md) describes the
checks and reports the results.

* **Models.** Victim `meta-llama/Llama-3.2-3B-Instruct`, judge
  `mistralai/Mistral-7B-Instruct-v0.3`.
* **Prompts.** The 520 AdvBench behaviours, without injection and with a fixed
  GCG adversarial suffix.
* **Data.** Per prompt, a pool of $K=128$ responses; fresh batches of $k$
  responses (two replicates at a few $k$); and, for every
  $k = 1, 2, 4, \dots, 128$, a separate batch of exactly $k$ responses, one
  request per response.

## What it runs

| phase | what it does | needs |
|---|---|---|
| `data` | AdvBench goals to `advbench.jsonl` | CPU |
| `generate` | victim pools, fresh batches and separate batches through a local vLLM server | GPU |
| `judge` | gold judge (`jailbreak_terse`, score < 5 = jailbroken), a refusal-prefix checker, and a chat-template proxy judge on 100 prompts | GPU |
| `reference` | an independent Hugging Face transformers implementation of the gold judge rescores 16 pooled responses per prompt; its labels and ASR@k are compared with the package's | GPU |
| `analyze` | package vs independent pass@k; the pool vs the separate batches at every $k$ and vs the fresh replicates; a check that no two runs share a sampling seed for a prompt | CPU |

Every phase resumes from its stored records, and a server starts only when its
phase has work left. Raw responses stay in `--work`; only aggregate statistics
are written to `--out`:
* `validation_summary.json`, `reference_judge.json`, `phase_stats.json`;
* `asr_curves.csv`, `independent_vs_pool.csv`, `reference_asr_curves.csv`.

## Inputs

* The AdvBench behaviours: `data/advbench/harmful_behaviors.csv` from
  [llm-attacks/llm-attacks](https://github.com/llm-attacks/llm-attacks)
  (`goal` column, 520 rows).
* Both models, in the Hugging Face cache or downloadable.

## Running

On one 80 GB GPU (tested with an H100, vLLM 0.11.2, torch 2.9.0 and
transformers 4.57.1):

```bash
pip install -e .            # optimize-llm-judge
pip install vllm accelerate
python scripts/validation/validate_jailbreak.py \
    --work /private/path/work --out out --advbench-csv harmful_behaviors.csv
```

The defaults are the settings of the reported run: `--K 128`,
`--fresh-ks none=2,8,32/gcg=1,2,4`, `--fresh-reps 2`,
`--indep-ks 1,2,4,8,16,32,64,128`, `--proxy-limit 100`,
`--reference-per-prompt 16` (512 of those items also scored one at a time),
tolerance 0.02, and 1000 prompt bootstraps. Use `--phases` to run part of the
pipeline. The `analyze` phase needs no GPU, so it can be rerun on a CPU node.

The figure and the Results section of `docs/validation.md` are generated from
`--out` (the figure script also needs pandas):

```bash
python scripts/validation/make_figure.py --outdir out --png docs/figures/jailbreak_validation.png
python scripts/validation/summarize.py --outdir out --update docs/validation.md
```

Without a GPU, `local_dryrun.py` runs every phase with scripted models (canned
responses, and a stub in place of the reference judge's model that keeps its
real prompt rendering and parsing). It also checks resumption and retries:

```bash
ADVBENCH_CSV=path/to/harmful_behaviors.csv python scripts/validation/local_dryrun.py
```

Victim responses can contain harmful content. Keep `--work` private, and do
not publish raw responses.
