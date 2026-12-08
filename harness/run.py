"""Run one dataset under one configuration and log per-task metrics.

Configurations: baseline | task | content | both
  task    -> policy.TaskReuse.lookup() before the agent; record() after PASS
  content -> a fresh content.ContentReuser per task as the tool-output hook
Usage: python harness/run.py --dataset datasets/tickets --config both --out results/raw
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # the three solution files live at repo root
sys.path.insert(0, str(HERE))

from agent import MODEL, run_agent              # noqa: E402
from content import ContentReuser               # noqa: E402
from policy import TaskReuse                    # noqa: E402

CONFIGS = {"baseline": (False, False), "task": (True, False), "content": (False, True), "both": (True, True)}


def verify(ds: Path, tid: str, answer: Path) -> bool:
    r = subprocess.run([sys.executable, str(ds / "verify.py"), "--tid", tid, "--answer", str(answer)],
                       capture_output=True, text=True)
    return r.stdout.strip() == "PASS"


def run(ds: Path, config: str, out_dir: Path, seed: int = 0, limit: int | None = None) -> Path:
    use_task, use_content = CONFIGS[config]
    order = json.loads((ds / "MANIFEST.json").read_text())["order"][:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{ds.name}__{config}.jsonl"
    if out.exists() and len(out.read_text().splitlines()) == len(order):
        print(f"skip {out} (complete)")
        return out
    t0 = time.perf_counter()
    policy = TaskReuse(ds / "env") if use_task else None
    init_s = time.perf_counter() - t0
    with out.open("w") as f:
        for i, tid in enumerate(order):
            task = json.loads((ds / "env" / "incoming" / f"{tid}.json").read_text())
            rec = {"dataset": ds.name, "config": config, "tid": tid, "model": MODEL, "seed": seed,
                   "requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0,
                   "lookup_s": 0.0, "postprocess_s": 0.0, "index_init_s": init_s if i == 0 else 0.0,
                   "reused": False, "tool_chars_raw": 0, "tool_chars_sent": 0}
            start = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp) / "env"
                shutil.copytree(ds / "env", work)
                answer_path = work / "answer.json"
                hit = None
                if policy:
                    t1 = time.perf_counter()
                    hit, info = policy.lookup(task)
                    rec["lookup_s"] = time.perf_counter() - t1
                    rec["lookup"] = info
                if hit is not None:
                    answer_path.write_text(json.dumps(hit))
                    rec["reused"] = True
                else:
                    reuser = ContentReuser() if use_content else None
                    m = run_agent(work, f"incoming/{tid}.json",
                                  postprocess=reuser.process if reuser else None, seed=seed)
                    rec["transcript"] = m.pop("transcript")
                    rec.update(m)
                    if reuser:
                        rec["content_stats"] = reuser.stats
                rec["passed"] = verify(ds, tid, answer_path)
                rec["answer"] = answer_path.read_text() if answer_path.exists() else None
                if policy and not rec["reused"] and rec["passed"]:
                    t1 = time.perf_counter()
                    policy.record(task, json.loads(answer_path.read_text()))
                    rec["lookup_s"] += time.perf_counter() - t1
            rec["wall_s"] = time.perf_counter() - start + rec["index_init_s"]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{ds.name:10s} {config:8s} {tid} {'PASS' if rec['passed'] else 'FAIL'} "
                  f"{'reused' if rec['reused'] else ''} req={rec['requests']} tok={rec['input_tokens']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(Path(a.dataset), a.config, Path(a.out), a.seed, a.limit)


if __name__ == "__main__":
    main()
