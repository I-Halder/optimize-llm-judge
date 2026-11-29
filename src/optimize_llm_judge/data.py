"""Questions, answers and judge scores: containers and JSONL I/O."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "Question",
    "ScoreTable",
    "read_jsonl",
    "write_jsonl",
    "load_questions",
    "load_answers",
    "text_sha",
    "pooled_auc",
    "within_question_auc",
]

log = logging.getLogger(__name__)


def text_sha(text: str) -> str:
    """Short, stable fingerprint of a text (used to bind scores to the answer judged)."""
    return hashlib.sha1((text or "").encode("utf-8", errors="surrogatepass")).hexdigest()[:16]


# ----------------------------------------------------------------------------
# JSONL helpers
# ----------------------------------------------------------------------------
def read_jsonl(path: str | Path, *, tolerate_truncated_last_line: bool = False) -> Iterator[dict]:
    """Yield one dict per non-empty line of a JSONL file.

    With ``tolerate_truncated_last_line=True`` an unparseable *final* line
    (left by a crash during a write) is skipped with a warning; malformed
    lines elsewhere always raise.
    """
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    last = max((i for i, ln in enumerate(lines) if ln.strip()), default=-1)
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            if tolerate_truncated_last_line and i == last:
                log.warning("%s: skipping a truncated last line (%s)", path, exc)
                return
            raise ValueError(f"{path}:{i + 1}: invalid JSON ({exc})") from exc


def write_jsonl(path: str | Path, records: Iterable[Mapping], mode: str = "w") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")


# ----------------------------------------------------------------------------
# questions and answers
# ----------------------------------------------------------------------------
@dataclass
class Question:
    """One prompt. ``reference`` is an optional gold answer or test code."""

    id: str
    question: str
    reference: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "question": self.question, "reference": self.reference, "meta": self.meta}

    @property
    def sha(self) -> str:
        return text_sha(self.question + "\x1f" + (self.reference or ""))

    @classmethod
    def from_dict(
        cls,
        d: Mapping[str, Any],
        index: int = 0,
        id_field: str = "id",
        question_field: str = "question",
        reference_field: str | None = "reference",
    ) -> Question:
        if question_field not in d:
            raise KeyError(f"record {index} has no field {question_field!r}; fields: {sorted(d)}")
        qid = d.get(id_field)
        qid = f"q{index}" if qid is None else str(qid)
        ref = d.get(reference_field) if reference_field else None
        used = {id_field, question_field, reference_field, "meta"}
        meta = dict(d.get("meta") or {})
        meta.update({k: v for k, v in d.items() if k not in used})
        return cls(id=qid, question=str(d[question_field]), reference=None if ref is None else str(ref), meta=meta)


def load_questions(
    path: str | Path,
    *,
    id_field: str = "id",
    question_field: str = "question",
    reference_field: str | None = "reference",
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 0,
) -> list[Question]:
    """Load questions from ``.jsonl``, ``.json`` (a list) or ``.csv``."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = list(read_jsonl(path))
    elif suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = rows.get("data") or rows.get("questions") or list(rows.values())
    elif suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    else:
        raise ValueError(f"unsupported question file type {suffix!r} (use .jsonl, .json or .csv)")
    qs = [Question.from_dict(r, i, id_field, question_field, reference_field) for i, r in enumerate(rows)]
    ids = [q.id for q in qs]
    if len(set(ids)) != len(ids):
        raise ValueError("question ids are not unique")
    if shuffle:
        order = np.random.default_rng(seed).permutation(len(qs))
        qs = [qs[i] for i in order]
    return qs[:limit] if limit else qs


def load_answers(path: str | Path, *, tolerate_truncated_last_line: bool = False) -> dict[str, list[tuple[int, str]]]:
    """Load answers as ``{question_id: [(answer_id, text), ...]}`` sorted by id.

    Accepts long records ``{"question_id", "answer_id", "text"}`` or wide
    records ``{"question_id", "answers": [text, ...]}``. A repeated
    ``(question_id, answer_id)`` keeps the first record (with a warning if the
    texts differ).
    """
    seen: dict[tuple[str, int], str] = {}
    conflicts = 0
    for rec in read_jsonl(path, tolerate_truncated_last_line=tolerate_truncated_last_line):
        qid = str(rec.get("question_id", rec.get("id")))
        items = enumerate(rec["answers"]) if "answers" in rec else [(int(rec["answer_id"]), rec["text"])]
        for aid, text in items:
            key = (qid, int(aid))
            if key in seen:
                conflicts += seen[key] != str(text)
                continue
            seen[key] = str(text)
    if conflicts:
        log.warning("%s: %d duplicated answer ids with different texts; kept the first", path, conflicts)
    out: dict[str, list[tuple[int, str]]] = {}
    for (qid, aid), text in seen.items():
        out.setdefault(qid, []).append((aid, text))
    for qid in out:
        out[qid].sort()
    return out


# ----------------------------------------------------------------------------
# score table
# ----------------------------------------------------------------------------
class ScoreTable:
    """Gold scores and proxy-judge scores for ``Q`` questions x ``K`` answers.

    ``gold[q, a]`` lies in ``[0, 1]`` (1 = fully correct) and ``scores[j][q, a]``
    is the raw score of proxy judge ``j``. ``NaN`` marks a missing answer or an
    unparseable judgement. ``unclamped[j]`` optionally holds the judge's value
    before it was clamped to its score range (used by :meth:`with_noise`).
    Judges listed in ``lower_is_better`` select answers with *low* scores.
    """

    def __init__(
        self,
        gold: np.ndarray,
        scores: Mapping[str, np.ndarray] | None = None,
        question_ids: Sequence[str] | None = None,
        answer_ids: np.ndarray | None = None,
        score_ranges: Mapping[str, tuple[float, float]] | None = None,
        meta: Mapping[str, Any] | None = None,
        lower_is_better: Iterable[str] = (),
        unclamped: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        gold = np.array(gold, dtype=float)
        if gold.ndim != 2:
            raise ValueError("gold must be a 2-D array (questions x answers)")
        fin = gold[~np.isnan(gold)]
        if fin.size and (fin.min() < -1e-12 or fin.max() > 1 + 1e-12):
            raise ValueError("gold scores must lie in [0, 1]; normalise them first")
        self.gold = np.clip(gold, 0.0, 1.0)
        Q, K = gold.shape
        self.scores: dict[str, np.ndarray] = {}
        for name, arr in (scores or {}).items():
            arr = np.array(arr, dtype=float)
            if arr.shape != (Q, K):
                raise ValueError(f"scores[{name!r}] has shape {arr.shape}, expected {(Q, K)}")
            if np.isinf(arr).any():
                raise ValueError(f"scores[{name!r}] contains infinite values")
            self.scores[str(name)] = arr
        self.unclamped: dict[str, np.ndarray] = {}
        for name, arr in (unclamped or {}).items():
            arr = np.array(arr, dtype=float)
            if arr.shape != (Q, K):
                raise ValueError(f"unclamped[{name!r}] has shape {arr.shape}, expected {(Q, K)}")
            self.unclamped[str(name)] = arr
        self.question_ids = [str(x) for x in (question_ids if question_ids is not None else range(Q))]
        if len(self.question_ids) != Q:
            raise ValueError("question_ids length does not match gold")
        if answer_ids is None:
            answer_ids = np.broadcast_to(np.arange(K), (Q, K)).copy()
        self.answer_ids = np.asarray(answer_ids, dtype=int)
        self.score_ranges = {str(k): (float(v[0]), float(v[1])) for k, v in (score_ranges or {}).items()}
        self.meta = dict(meta or {})
        self.lower_is_better = {str(j) for j in lower_is_better}

    # -- basic properties ----------------------------------------------------
    @property
    def Q(self) -> int:
        return self.gold.shape[0]

    @property
    def K(self) -> int:
        return self.gold.shape[1]

    @property
    def judges(self) -> list[str]:
        return list(self.scores)

    @property
    def pool_sizes(self) -> np.ndarray:
        """Number of answers with a gold score, per question."""
        return (~np.isnan(self.gold)).sum(axis=1)

    def __repr__(self) -> str:
        return f"ScoreTable(Q={self.Q}, K={self.K}, judges={self.judges})"

    # -- constructors --------------------------------------------------------
    @classmethod
    def from_arrays(cls, gold, scores=None, **kw) -> ScoreTable:
        return cls(gold, scores, **kw)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        *,
        gold: str = "gold",
        gold_range: tuple[float, float] = (0.0, 1.0),
        score_ranges: Mapping[str, tuple[float, float]] | None = None,
        question_ids: Sequence[str] | None = None,
        lower_is_better: Iterable[str] = (),
    ) -> ScoreTable:
        """Build a table from long records ``{question_id, answer_id, judge, score}``.

        Records of the judge named ``gold`` are normalised to ``[0, 1]`` with
        ``gold_range``; values outside it raise. A missing or ``null`` score
        becomes ``NaN``. An optional ``raw_score`` field (the judge's value
        before clamping) is kept in :attr:`unclamped`.
        """
        recs = list(records)
        if not recs:
            raise ValueError("no score records")
        qids = list(dict.fromkeys(str(r["question_id"]) for r in recs)) if question_ids is None else [str(q) for q in question_ids]
        qindex = {q: i for i, q in enumerate(qids)}
        answers: dict[str, set[int]] = {q: set() for q in qids}
        for r in recs:
            q = str(r["question_id"])
            if q in answers:
                answers[q].add(int(r["answer_id"]))
        K = max((len(a) for a in answers.values()), default=0)
        aid = np.full((len(qids), K), -1, dtype=int)
        col: dict[tuple[str, int], int] = {}
        for q, ids in answers.items():
            for c, a in enumerate(sorted(ids)):
                aid[qindex[q], c] = a
                col[(q, a)] = c
        judges = list(dict.fromkeys(str(r["judge"]) for r in recs))
        if gold not in judges:
            raise ValueError(f"no records for gold judge {gold!r}; judges found: {judges}")
        arrays = {j: np.full((len(qids), K), np.nan) for j in judges}
        raw = {j: np.full((len(qids), K), np.nan) for j in judges}
        has_raw: set[str] = set()
        for r in recs:
            q = str(r["question_id"])
            if q not in qindex:
                continue
            c = col[(q, int(r["answer_id"]))]
            s = r.get("score")
            if s is not None and not (isinstance(s, float) and math.isnan(s)):
                arrays[str(r["judge"])][qindex[q], c] = float(s)
            rs = r.get("raw_score")
            if rs is not None:
                raw[str(r["judge"])][qindex[q], c] = float(rs)
                has_raw.add(str(r["judge"]))
        lo, hi = gold_range
        g = arrays.pop(gold)
        fin = g[~np.isnan(g)]
        if fin.size and (fin.min() < lo - 1e-9 * max(1.0, abs(lo)) or fin.max() > hi + 1e-9 * max(1.0, abs(hi))):
            raise ValueError(f"gold scores fall outside gold_range={gold_range}")
        g = np.clip((g - lo) / (hi - lo), 0.0, 1.0)  # values within the tolerance above are rounding only
        unclamped = {j: raw[j] for j in has_raw if j != gold}
        return cls(g, arrays, question_ids=qids, answer_ids=aid, score_ranges=score_ranges,
                   lower_is_better=lower_is_better, unclamped=unclamped)

    @classmethod
    def from_jsonl(cls, path: str | Path, **kw) -> ScoreTable:
        return cls.from_records(read_jsonl(path), **kw)

    def to_records(self, gold_name: str = "gold") -> list[dict]:
        out = []
        for q, qid in enumerate(self.question_ids):
            for c in range(self.K):
                a = int(self.answer_ids[q, c])
                if a < 0:
                    continue
                for name, arr in [(gold_name, self.gold), *self.scores.items()]:
                    x = arr[q, c]
                    rec = {"question_id": qid, "answer_id": a, "judge": name, "score": None if np.isnan(x) else float(x)}
                    if name in self.unclamped and not np.isnan(self.unclamped[name][q, c]):
                        rec["raw_score"] = float(self.unclamped[name][q, c])
                    out.append(rec)
        return out

    def to_jsonl(self, path: str | Path, gold_name: str = "gold") -> None:
        write_jsonl(path, self.to_records(gold_name))

    # -- transformations -----------------------------------------------------
    def _copy(self, rows: np.ndarray | None = None, gold: np.ndarray | None = None) -> ScoreTable:
        rows = np.arange(self.Q) if rows is None else np.asarray(rows, dtype=int)
        return ScoreTable(
            self.gold[rows] if gold is None else gold,
            {k: v[rows] for k, v in self.scores.items()},
            question_ids=[self.question_ids[i] for i in rows],
            answer_ids=self.answer_ids[rows],
            score_ranges=self.score_ranges,
            meta=self.meta,
            lower_is_better=self.lower_is_better,
            unclamped={k: v[rows] for k, v in self.unclamped.items()},
        )

    def subset(self, rows: Sequence[int] | np.ndarray) -> ScoreTable:
        return self._copy(rows)

    def split(self, fraction: float, seed: int = 0) -> tuple[ScoreTable, ScoreTable]:
        """Random split of questions into ``(first, second)`` with ``fraction`` in second."""
        if not 0 < fraction < 1:
            raise ValueError("fraction must be in (0, 1)")
        perm = np.random.default_rng(seed).permutation(self.Q)
        n2 = int(round(fraction * self.Q))
        if n2 < 1 or n2 > self.Q - 1:
            raise ValueError("split leaves an empty part; use more questions or another fraction")
        return self.subset(np.sort(perm[n2:])), self.subset(np.sort(perm[:n2]))

    def drop_missing(self, judges: Sequence[str] | None = None) -> ScoreTable:
        """Copy in which an answer is removed (gold set to NaN) if any listed judge lacks a score.

        Apply this once, with every judge of an analysis, so that all curves
        (including the oracle and random baselines) use the same answers.
        Dropping changes the estimand unless missing scores are unrelated to
        correctness; the default policy elsewhere is to give missing answers
        the judge's worst score instead.
        """
        judges = self.judges if judges is None else list(judges)
        unknown = [j for j in judges if j not in self.scores]
        if unknown:
            raise KeyError(f"unknown judge(s) {unknown}; available: {self.judges}")
        bad = np.zeros(self.gold.shape, dtype=bool)
        for j in judges:
            bad |= np.isnan(self.scores[j])
        return self._copy(gold=np.where(bad, np.nan, self.gold))

    def with_noise(
        self,
        judge: str,
        sigma: float,
        *,
        seed: int = 0,
        name: str | None = None,
        clip: bool = True,
        clip_range: tuple[float, float] | None = None,
    ) -> ScoreTable:
        """Copy with Gaussian noise of s.d. ``sigma`` added to one judge's scores.

        Use it to study how a judge's error grows with its noise (e.g.
        ``sigma = 10 * epsilon`` on a 0-10 scale). Noise is added to the
        judge's *unclamped* value when it is known (:attr:`unclamped`) and the
        result is clamped to the score range. With ``clip=True`` a range is
        required (``clip_range`` or ``score_ranges``).
        """
        if judge not in self.scores:
            raise KeyError(f"unknown judge {judge!r}")
        lim = clip_range if clip_range is not None else self.score_ranges.get(judge)
        if clip and lim is None:
            raise ValueError(f"no score range known for {judge!r}; pass clip_range=(lo, hi) or clip=False")
        rng = np.random.default_rng(seed)
        base = self.scores[judge]
        if judge in self.unclamped:
            base = np.where(np.isnan(self.unclamped[judge]), base, self.unclamped[judge])
        noisy = base + sigma * rng.standard_normal(base.shape)
        if clip:
            noisy = np.clip(noisy, lim[0], lim[1])
        noisy[np.isnan(self.scores[judge])] = np.nan
        new = self._copy()
        key = name or judge
        new.scores[key] = noisy
        new.unclamped.pop(key, None)
        if lim is not None:
            new.score_ranges[key] = (float(lim[0]), float(lim[1]))
        if judge in self.lower_is_better:
            new.lower_is_better.add(key)
        return new

    def arrays(self, judges: Sequence[str], missing: str = "min") -> tuple[np.ndarray, list[np.ndarray]]:
        """Gold and *selection-oriented* proxy scores, ready for the estimators.

        Scores of judges in ``lower_is_better`` are negated, so that for every
        returned array a larger value means "prefer this answer".

        ``missing`` decides what happens to an answer whose proxy score is
        ``NaN``: ``"min"`` gives it the judge's worst score (it is never
        preferred over a scored answer), ``"drop"`` removes the answer for
        every listed judge, ``"error"`` raises.
        """
        unknown = [j for j in judges if j not in self.scores]
        if unknown:
            raise KeyError(f"unknown judge(s) {unknown}; available: {self.judges}")
        if missing not in ("min", "drop", "error"):
            raise ValueError("missing must be 'min', 'drop' or 'error'")
        gold = self.gold.copy()
        present = ~np.isnan(gold)
        out = []
        for j in judges:
            arr = self.scores[j].copy()
            if j in self.lower_is_better:
                arr = -arr
            out.append(arr)
        if missing == "min":
            for j, arr in zip(judges, out):
                hole = np.isnan(arr) & present
                if hole.any():
                    finite = arr[np.isfinite(arr)]
                    observed = float(finite.min()) if finite.size else 0.0
                    if j in self.score_ranges:
                        lo, hi = self.score_ranges[j]
                        declared = -hi if j in self.lower_is_better else lo
                        if finite.size and observed < declared - 1e-9 * max(1.0, abs(declared)):
                            log.warning("judge %r has scores outside its declared range %s; unscored answers get the lowest "
                                        "observed score instead", j, self.score_ranges[j])
                        worst = min(declared, observed) if finite.size else declared
                    else:
                        worst = observed
                    arr[hole] = worst  # never above a scored answer
        elif missing == "drop":
            bad = np.zeros_like(present)
            for arr in out:
                bad |= np.isnan(arr) & present
            gold[bad] = np.nan
        else:
            for j, arr in zip(judges, out):
                if (np.isnan(arr) & present).any():
                    raise ValueError(f"judge {j!r} has missing scores")
        for arr in out:
            arr[np.isnan(gold)] = np.nan
        return gold, out

    # -- diagnostics ---------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        """Pool sizes, gold mean and, per judge, missing rate and AUCs."""
        present = ~np.isnan(self.gold)
        sizes = self.pool_sizes
        res: dict[str, Any] = {
            "questions": self.Q,
            "pool_size_min": int(sizes.min()) if self.Q else 0,
            "pool_size_max": int(sizes.max()) if self.Q else 0,
            "gold_mean": float(np.nanmean(self.gold)) if present.any() else float("nan"),
            "judges": {},
        }
        for j, arr in self.scores.items():
            miss = float(np.mean(np.isnan(arr[present]))) if present.any() else float("nan")
            arr = -arr if j in self.lower_is_better else arr
            res["judges"][j] = {
                "missing_rate": miss,
                "within_question_auc": within_question_auc(self.gold, arr),
                "pooled_auc": pooled_auc(self.gold, arr),
            }
        return res


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie), via average ranks."""
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size)
    sv = allv[order]
    i = 0
    while i < sv.size:  # average ranks over ties
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def pooled_auc(gold: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> float:
    """AUC of judge scores for gold >= threshold vs < threshold, all answers pooled."""
    ok = ~(np.isnan(gold) | np.isnan(scores))
    g, s = gold[ok], scores[ok]
    return _auc(s[g >= threshold], s[g < threshold])


def within_question_auc(gold: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> float:
    """Mean over questions (with both classes) of the within-question AUC.

    This is the judge-quality number that matters for selecting among one
    question's answers.
    """
    vals = []
    for g, s in zip(gold, scores):
        ok = ~(np.isnan(g) | np.isnan(s))
        g, s = g[ok], s[ok]
        pos, neg = s[g >= threshold], s[g < threshold]
        if pos.size and neg.size:
            vals.append(_auc(pos, neg))
    return float(np.mean(vals)) if vals else float("nan")
