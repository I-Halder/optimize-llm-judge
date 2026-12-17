"""Regenerate the example CSV without calling a model."""

import csv
import random
from pathlib import Path

from optimize_llm_judge.simulate import synthetic_table


def main():
    table = synthetic_table(50, 8, seed=4)
    rng = random.Random(4)
    with Path(__file__).with_name("attempts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task_id", "attempt", "judge_score", "human_label"])
        for q, task_id in enumerate(table.question_ids):
            unreviewed = rng.randrange(table.K)
            for a in range(table.K):
                label = "" if a == unreviewed else int(table.gold[q, a])
                writer.writerow([task_id, a + 1, f"{table.scores['aligned'][q, a]:.4f}", label])


if __name__ == "__main__":
    main()
