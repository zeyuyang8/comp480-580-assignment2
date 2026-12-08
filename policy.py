"""Task-level reuse: answer an incoming task from a verified equivalent task.

Decision rule for an incoming task t (all checks must pass):
  1. Retrieve:  LSH candidates among verified tasks (history + answers that
     passed verification during this run).
  2. Similar:   estimated Jaccard(t, c) >= tau, where tau is calibrated on the
     verified history (see `calibrate`).
  3. Guards (MinHash is lexical and blind to small but decisive edits):
       a. same field names;
       b. every *short* field (<= 3 words, e.g. platform, error code, file
          name, date) is identical after normalisation;
       c. the multiset of *identifier tokens* (tokens containing a digit,
          inner punctuation such as '.', '/', '-', ':', or inner capitals:
          versions, paths, codes, amounts, exception names) is identical.
  4. Agreement: if several candidates pass with different answers, abstain.
Otherwise the agent runs as usual. The task id field is ignored throughout.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from minhash import LSHIndex, MinHasher, tokenize

ID_FIELDS = {"tid", "id", "task_id"}
SHORT_FIELD_WORDS = 3
_IDENT = re.compile(r"\S*(?:\d|[a-z][A-Z]|\w[._/:@-]\w)\S*")
_STRIP = ".,;:!?()[]{}\"'"


def task_text(task: dict) -> str:
    """Canonical text of a task: 'field value' pairs in sorted field order."""
    return "\n".join(f"{k} {_flat(v)}" for k, v in sorted(task.items()) if k not in ID_FIELDS)


def _flat(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True)


def _identifiers(task: dict) -> Counter:
    text = " ".join(_flat(v) for k, v in task.items() if k not in ID_FIELDS)
    return Counter(m.group(0).strip(_STRIP).lower() for m in _IDENT.finditer(text))


def _short_fields(task: dict) -> dict:
    out = {}
    for k, v in task.items():
        words = tokenize(_flat(v))
        if k not in ID_FIELDS and len(words) <= SHORT_FIELD_WORDS:
            out[k] = " ".join(words)
    return out


def guards_pass(a: dict, b: dict) -> bool:
    keys_a = set(a) - ID_FIELDS
    keys_b = set(b) - ID_FIELDS
    return (keys_a == keys_b
            and _short_fields(a) == _short_fields(b)
            and _identifiers(a) == _identifiers(b))


class TaskReuse:
    def __init__(self, env_dir: str | Path | None = None, threshold: float | None = None,
                 use_guards: bool = True, floor: float = 0.8):
        self.hasher = MinHasher()
        self.index = LSHIndex(bands=16, rows=8, hasher=self.hasher)   # S-curve knee ~0.71
        self.tasks: list[dict] = []
        self.answers: list[dict] = []
        self.use_guards = use_guards
        self.floor = floor
        if env_dir is not None:
            for line in Path(env_dir, "history.jsonl").read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._add(rec["task"], rec["answer"])
        self.threshold = threshold if threshold is not None else self.calibrate()

    def _add(self, task: dict, answer: dict) -> None:
        self.index.insert(len(self.tasks), self.hasher.signature(task_text(task)))
        self.tasks.append(task)
        self.answers.append(answer)

    def calibrate(self) -> float:
        """Smallest tau >= floor above every guard-passing *conflicting* pair.

        A conflicting pair is two verified history tasks that the guards cannot
        tell apart yet whose answers differ: the empirical hard negatives that
        survive the guards. Reusing at or below their similarity would have been
        wrong on known data, so tau is set strictly above it. Returns > 1
        (reuse disabled) if such a pair is lexically identical.
        """
        worst = 0.0
        for i, sig in self.index.sigs.items():
            for j, sim in self.index.query(sig, min_sim=self.floor):
                if j <= i or self.answers[i] == self.answers[j]:
                    continue
                if not self.use_guards or guards_pass(self.tasks[i], self.tasks[j]):
                    worst = max(worst, sim)
        return max(self.floor, worst + 1.0 / self.hasher.num_perm) if worst else self.floor

    def lookup(self, task: dict) -> tuple[dict | None, dict]:
        """Return (verified answer or None, diagnostic info)."""
        sig = self.hasher.signature(task_text(task))
        cands = self.index.query(sig, min_sim=0.0)
        info = {"threshold": self.threshold, "best_sim": cands[0][1] if cands else 0.0,
                "candidates": len(cands), "rejected_by_guard": 0}
        accepted = []
        for j, sim in cands:
            if sim < self.threshold:
                break
            if self.use_guards and not guards_pass(task, self.tasks[j]):
                info["rejected_by_guard"] += 1
                continue
            accepted.append((j, sim))
        answers = {json.dumps(self.answers[j], sort_keys=True) for j, _ in accepted}
        if len(answers) != 1:
            info["decision"] = "conflict" if answers else "miss"
            return None, info
        j, sim = accepted[0]
        info.update(decision="reuse", match_tid=self.tasks[j].get("tid"), sim=sim)
        return dict(self.answers[j]), info

    def record(self, task: dict, answer: dict) -> None:
        """Index a newly generated answer. Call only after it PASSED verification."""
        self._add(task, answer)
