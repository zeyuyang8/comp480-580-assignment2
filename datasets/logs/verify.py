"""Deterministic verifier: compares answer.json to hidden/labels.json.

Usage: python verify.py --tid T-xxxxxx --answer path/to/answer.json
Prints PASS or FAIL (exit code 0 / 1). Strings compare case- and
whitespace-insensitively; lists of strings compare as sets; other lists in
order; every labelled key must be present.
"""
import argparse
import json
import sys
from pathlib import Path


def norm(v):
    if isinstance(v, str):
        return " ".join(v.split()).lower()
    if isinstance(v, list):
        items = [norm(x) for x in v]
        return sorted(items) if all(isinstance(x, str) for x in items) else items
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tid", required=True)
    ap.add_argument("--answer", required=True)
    a = ap.parse_args()
    label = json.loads((Path(__file__).parent / "hidden" / "labels.json").read_text())[a.tid]
    try:
        ans = json.loads(Path(a.answer).read_text())
        ok = isinstance(ans, dict) and all(norm(ans.get(k)) == norm(v) for k, v in label.items())
    except (OSError, ValueError):
        ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
