"""Read agent logs with one row per attempt into a :class:`ScoreTable`.

A typical log has one row per attempt: a task id, an optional attempt id, one
column per judge score, and a gold label (for example a human review). The
gold label may be missing for most rows; unlabelled attempts are left out of
the pools, so label a random sample of attempts, not only the ones a judge
accepted.

The estimates need every attempt of a task, scored by the judge, including
attempts after the first pass. A replay of a development set satisfies this.
Logs of a live gate that stopped at the first pass do not, and
:func:`read_logs` warns when a log looks like that.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .data import ScoreTable, read_jsonl

__all__ = ["read_logs"]

log = logging.getLogger(__name__)

_TRUE = {"true", "yes", "pass", "passed", "correct", "y", "t"}
_FALSE = {"false", "no", "fail", "failed", "incorrect", "n", "f"}
_NULL = {"", "nan", "null", "none", "na", "n/a"}


def _rows(source: str | Path | Iterable[Mapping[str, Any]], delimiter: str | None) -> tuple[list[Mapping[str, Any]], str]:
    if not isinstance(source, (str, Path)):
        return list(source), "records"
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return list(read_jsonl(path)), str(path)
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON list of rows")
        return data, str(path)
    if suffix in (".csv", ".tsv", ".txt") or delimiter is not None:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh, delimiter=delimiter or ("\t" if suffix == ".tsv" else ","))), str(path)
    raise ValueError(f"{path}: unknown file type; use .csv, .tsv, .jsonl or .json (or pass delimiter=)")


def _number(x: Any, col: str, row: int) -> float:
    """A float from a log cell: numbers, numeric strings and pass/fail words; blanks give NaN."""
    if x is None:
        return math.nan
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip()
    low = s.lower()
    if low in _NULL:
        return math.nan
    if low in _TRUE:
        return 1.0
    if low in _FALSE:
        return 0.0
    try:
        return float(s)
    except ValueError:
        raise ValueError(f"row {row + 1}: column {col!r} has a value that is not a number: {x!r}") from None


def read_logs(
    source: str | Path | Iterable[Mapping[str, Any]],
    *,
    task: str,
    judges: Sequence[str] | Mapping[str, str],
    gold: str,
    attempt: str | None = None,
    gold_map: Any = None,
    gold_range: tuple[float, float] | None = None,
    lower_is_better: Iterable[str] = (),
    score_ranges: Mapping[str, tuple[float, float]] | None = None,
    delimiter: str | None = None,
) -> ScoreTable:
    """Build a score table from a log with one row per attempt.

    ``source`` is a ``.csv``/``.tsv``/``.jsonl``/``.json`` file or an iterable
    of dicts (for example ``df.to_dict("records")``). ``task`` and ``gold``
    name columns; ``judges`` lists judge-score columns, or maps judge names to
    columns. ``attempt`` names an attempt-id column; without it, attempts are
    numbered in the order they appear.

    Cells may hold numbers, numeric strings or words such as
    ``true``/``false``, ``pass``/``fail``; blank cells are missing. A blank
    gold label removes the attempt from the pools; a blank judge score is a
    failed judgement (the attempt never passes a gate). Gold labels must lie
    in ``[0, 1]`` unless ``gold_range`` (normalised, or inverted with
    ``gold_map="invert"``) or a threshold ``gold_map`` such as ``"<5"`` maps them there.
    """
    from .judges import GoldMap

    cols = dict(judges) if isinstance(judges, Mapping) else {str(c): str(c) for c in judges}
    if not cols:
        raise ValueError("name at least one judge-score column")
    if gold in cols:
        raise ValueError(f"judge name {gold!r} is the gold column; rename the judge")
    rows, origin = _rows(source, delimiter)
    if not rows:
        raise ValueError("the log has no rows")
    needed = [task, gold, *cols.values(), *([attempt] if attempt else [])]
    missing_cols = [c for c in dict.fromkeys(needed) if c not in rows[0]]
    if missing_cols:
        raise KeyError(f"column(s) {missing_cols} not found; columns: {list(rows[0])}")

    tasks: dict[str, int] = {}
    cells: dict[tuple[int, int], tuple[float, list[float]]] = {}
    next_id: dict[int, int] = {}
    labels: dict[int, dict[str, int]] = {}
    for i, r in enumerate(rows):
        t = str(r.get(task, "")).strip()
        if t.lower() in _NULL:
            raise ValueError(f"row {i + 1}: empty task id")
        q = tasks.setdefault(t, len(tasks))
        if attempt is None:
            a = next_id.get(q, 0)
            next_id[q] = a + 1
        else:
            raw = r.get(attempt)
            try:
                a = int(raw) if not isinstance(raw, float) or raw.is_integer() else None
            except (TypeError, ValueError):
                a = None
            if a is None:
                key = str(raw)
                lab = labels.setdefault(q, {})
                a = lab.setdefault(key, len(lab))
        if (q, a) in cells:
            raise ValueError(f"row {i + 1}: task {t!r} has attempt {a} twice")
        cells[(q, a)] = (_number(r.get(gold), gold, i), [_number(r.get(c), c, i) for c in cols.values()])

    per_task: dict[int, list[int]] = {}
    for q, a in cells:
        per_task.setdefault(q, []).append(a)
    K = max(len(v) for v in per_task.values())
    Q = len(tasks)
    g = np.full((Q, K), np.nan)
    sc = {name: np.full((Q, K), np.nan) for name in cols}
    aid = np.full((Q, K), -1, dtype=int)
    for q, ids in per_task.items():
        for c, a in enumerate(sorted(ids)):
            gv, svals = cells[(q, a)]
            g[q, c], aid[q, c] = gv, a
            for name, v in zip(cols, svals):
                sc[name][q, c] = v
    for name, arr in sc.items():
        if np.isinf(arr).any():
            raise ValueError(f"judge {name!r} has infinite scores")
    fin = g[np.isfinite(g)]
    if not fin.size:
        raise ValueError(f"no row has a gold label in column {gold!r}")
    if gold_map is not None or gold_range is not None:
        g = np.where(np.isnan(g), np.nan, GoldMap.from_spec(gold_map, gold_range or (0.0, 1.0))(g))
    elif fin.min() < 0 or fin.max() > 1:
        raise ValueError(f"gold labels in {gold!r} lie in [{fin.min():g}, {fin.max():g}], not [0, 1]; "
                         "pass gold_range=(lo, hi), gold_map='invert' with a range, or a threshold such as gold_map='<5'")
    lower = {str(j) for j in lower_is_better}
    unknown = sorted(lower - set(cols))
    if unknown:
        raise KeyError(f"lower_is_better names unknown judge(s) {unknown}")
    _warn_if_stopped(g, sc[next(iter(cols))], next(iter(cols)) in lower)
    meta = {"source": origin, "task": task, "attempt": attempt, "gold": gold, "judges": cols}
    table = ScoreTable(g, sc, question_ids=list(tasks), answer_ids=aid, score_ranges=score_ranges, meta=meta,
                       lower_is_better=lower)
    labelled = int(np.isfinite(g).sum())
    log.info("read %d attempts of %d tasks from %s; %d attempts have a gold label", len(cells), Q, origin, labelled)
    return table


def _warn_if_stopped(gold: np.ndarray, score: np.ndarray, lower: bool) -> None:
    """Warn when the last attempt of most tasks is their only best-scored one and pool sizes vary.

    With independent attempts the last of ``n`` is the unique maximum with
    probability at most ``1/n``; a live gate that stops at the first pass makes
    it the maximum almost always.
    """
    s = -score if lower else score
    sizes = (~np.isnan(score)).sum(axis=1)
    rows = np.flatnonzero(sizes >= 2)
    if rows.size < 20 or np.unique(sizes[rows]).size < 2:
        return
    hits = 0
    for q in rows:
        vals = s[q][~np.isnan(s[q])]
        hits += int(vals[-1] > vals[:-1].max())
    if hits / rows.size > 0.8:
        log.warning("in %d of %d tasks the last attempt is the only best-scored one, and the number of attempts varies: "
                    "this log looks like a live gate that stopped at the first pass. The estimates need all attempts of each "
                    "task, scored, including those after a pass (for example a replay of a development set).", hits, rows.size)
