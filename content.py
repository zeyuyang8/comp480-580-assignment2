"""Content-level reuse: send near-duplicate tool outputs as exact diffs.

Within one agent trajectory every tool output shown to the model in full is
indexed by its MinHash signature. A new output is checked against that index:
  * byte-identical to an earlier output -> a one-line back-reference;
  * estimated Jaccard >= threshold     -> a back-reference plus an exact
    line diff (difflib, zero context lines) against that earlier output;
  * otherwise, or if the compressed form would not save at least
    (1 - max_ratio) of the characters -> the original output, unchanged.
The diff is lossless: applying it to the referenced output reproduces the
new output, so every number, identifier and config value that differs is
present verbatim. Only outputs shown in full serve as references, so the
model never has to resolve a chain of diffs.
"""
from __future__ import annotations

import difflib
import hashlib
import json

from minhash import LSHIndex, MinHasher


class ContentReuser:
    def __init__(self, threshold: float = 0.5, min_chars: int = 600, max_ratio: float = 0.6):
        self.hasher = MinHasher()
        self.index = LSHIndex(bands=32, rows=4, hasher=self.hasher)   # knee ~0.42
        self.threshold, self.min_chars, self.max_ratio = threshold, min_chars, max_ratio
        self.outputs: list[tuple[str, str]] = []      # (label, full text)
        self.exact: dict[str, int] = {}
        self.stats = {"seen": 0, "exact": 0, "diff": 0, "chars_in": 0, "chars_out": 0}

    def process(self, tool: str, args: dict, output: str) -> str:
        self.stats["seen"] += 1
        self.stats["chars_in"] += len(output)
        result = self._process(tool, args, output)
        self.stats["chars_out"] += len(result)
        return result

    def _process(self, tool: str, args: dict, output: str) -> str:
        if len(output) < self.min_chars:
            return output
        label = f"{tool}({json.dumps(args, sort_keys=True)})"
        digest = hashlib.sha256(output.encode()).hexdigest()
        if digest in self.exact:
            self.stats["exact"] += 1
            return (f"[content-reuse] Identical to the earlier output of "
                    f"{self.outputs[self.exact[digest]][0]}; not repeated.")
        sig = self.hasher.signature(output)
        for ref, sim in self.index.query(sig, min_sim=self.threshold):
            ref_label, ref_text = self.outputs[ref]
            message = self._diff_message(ref_label, ref_text, output, sim)
            if len(message) <= self.max_ratio * len(output):
                self.stats["diff"] += 1
                return message
        self._remember(label, output, digest, sig)
        return output

    def _remember(self, label: str, output: str, digest: str, sig) -> None:
        key = len(self.outputs)
        self.outputs.append((label, output))
        self.exact[digest] = key
        self.index.insert(key, sig)

    @staticmethod
    def _diff_message(ref_label: str, ref_text: str, new_text: str, sim: float) -> str:
        diff = difflib.unified_diff(ref_text.splitlines(), new_text.splitlines(),
                                    "earlier", "this", n=0, lineterm="")
        body = "\n".join(line for line in diff if not line.startswith(("---", "+++")))
        return (f"[content-reuse] Near-duplicate (est. Jaccard {sim:.2f}) of the earlier output of "
                f"{ref_label}: identical except for these line changes ('-' earlier, '+' this "
                f"output; @@ gives line numbers):\n{body}")
