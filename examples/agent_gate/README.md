# Tune a gate from a CSV of agent attempts

Open [attempts.csv](attempts.csv). It has eight attempts for each of 50 synthetic tasks.
A `human_label` of `1` means correct. A `0` means wrong.
One label per task is blank. The tuner skips that attempt.

[Install the package](../../README.md#install). Run these commands from `examples/agent_gate`.
You do not need a model.

## 1. Import the attempts

```bash
optimize-llm-judge import attempts.csv --task task_id --attempt attempt --judge judge_score --gold human_label -o scores.jsonl
```

Check the counts. You should see 400 attempts and 350 labels.

## 2. Tune the gate

```bash
optimize-llm-judge gate scores.jsonl --judge judge_score --max-escalation 0.1 --holdout 0.3 --out gate
```

The tuner sets aside 15 tasks for evaluation. It uses the other 35 to choose a gate.
Read the `chosen` line. The gate accepts the first attempt that scores at least 5.9464.
It escalates the task if none of the `k = 7` attempts pass.

## 3. Check the result

Open `gate/gate_summary.json`. Compare `best` (tuning) with `holdout.best` (held out).

- `no_pass` is the share of tasks escalated. It rises from 8.6% to 20%.
  Only 15 tasks are held out, so one task moves this share by about 7 points.
  The 10% limit applies during tuning. It is not a guarantee on new tasks.
- `error` is the share of all tasks that get a wrong answer from the gate.
  On held-out tasks it is 25%. Compare that with 68.6% for `one attempt, no gate` in the printed results.

Open `gate/gate_tradeoff.png`. Each dot is a gate tried during tuning.
Farther left means fewer escalations. Lower means fewer wrong answers shipped.
The dashed line marks the 10% limit. The star marks the chosen gate.

To regenerate the CSV, run `python make_attempts.py`. It uses a fixed seed.
