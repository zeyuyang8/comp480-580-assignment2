"""Offline analyses (no LLM calls).

1. MinHash accuracy: estimated vs exact Jaccard on random set pairs, and the
   empirical LSH candidate probability vs the theoretical 1-(1-J^r)^b.
2. Threshold sweep for task-level reuse, with and without the guards. For
   each tau the policy processes incoming tasks in manifest order; tasks it
   does not reuse are indexed with their ground-truth answer to emulate an
   agent whose answer passed verification. Labels are used only to *score*
   decisions and emulate verification, never inside `lookup`.
Writes results/offline_*.json and figures/{minhash_accuracy,threshold_sweep}.png.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from minhash import LSHIndex, MinHasher, estimate_jaccard, exact_jaccard  # noqa: E402
from policy import TaskReuse  # noqa: E402
from content import ContentReuser  # noqa: E402
import re  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "revisions", "logs"]


def minhash_accuracy(seed: int = 0):
    rng = random.Random(seed)
    h = MinHasher()
    true, est = [], []
    for _ in range(400):
        n, j = rng.randrange(50, 400), rng.random()
        shared = int(round(2 * n * j / (1 + j)))      # |A|=|B|=n, |A∩B|=shared -> J = s/(2n-s)
        common = {f"c{rng.getrandbits(40)}" for _ in range(shared)}
        a = common | {f"a{rng.getrandbits(40)}" for _ in range(n - shared)}
        b = common | {f"b{rng.getrandbits(40)}" for _ in range(n - shared)}
        true.append(exact_jaccard(a, b))
        est.append(estimate_jaccard(h.signature_of_set(a), h.signature_of_set(b)))
    true, est = np.array(true), np.array(est)
    err = est - true
    # LSH S-curve (b=16, r=8 as used by the task policy; b=32, r=4 as used for content)
    curves = {}
    for b, r in [(16, 8), (32, 4)]:
        js, probs = np.linspace(0.05, 1.0, 20), []
        for j in js:
            hits = 0
            for _ in range(40):
                n = 200
                shared = int(round(2 * n * j / (1 + j)))
                common = {f"c{rng.getrandbits(40)}" for _ in range(shared)}
                a = common | {f"a{rng.getrandbits(40)}" for _ in range(n - shared)}
                bb = common | {f"b{rng.getrandbits(40)}" for _ in range(n - shared)}
                idx = LSHIndex(bands=b, rows=r, hasher=h)
                idx.insert("a", h.signature_of_set(a))
                hits += bool(idx.query(h.signature_of_set(bb)))
            probs.append(hits / 40)
        curves[f"b={b}, r={r}"] = (js.tolist(), probs, (1 - (1 - js ** r) ** b).tolist())
    t0 = time.perf_counter()
    for _ in range(200):
        h.signature_of_set({f"x{i}" for i in range(300)})
    sig_ms = (time.perf_counter() - t0) / 200 * 1e3
    stats = {"pairs": len(true), "mean_error": float(err.mean()), "rmse": float(np.sqrt((err ** 2).mean())),
             "theory_sd_at_0.5": float(np.sqrt(0.25 / 128)), "max_abs_error": float(np.abs(err).max()),
             "signature_ms_300_shingles": sig_ms}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(true, est, s=8, alpha=0.6)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set(xlabel="exact Jaccard", ylabel="MinHash estimate (k=128)",
              title=f"Estimator: RMSE {stats['rmse']:.3f}, bias {stats['mean_error']:+.4f}")
    for name, (js, emp, th) in curves.items():
        line, = ax[1].plot(js, th, lw=1.5, label=f"theory {name}")
        ax[1].scatter(js, emp, s=14, color=line.get_color(), label=f"empirical {name}")
    ax[1].set(xlabel="Jaccard similarity", ylabel="P(candidate)", title="LSH S-curves")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "minhash_accuracy.png", dpi=150)
    return stats


def sweep():
    taus = [round(t, 3) for t in np.arange(0.5, 1.0001, 0.025)]
    out = {}
    for name in DATASETS:
        ds = ROOT / "datasets" / name
        labels = json.loads((ds / "hidden" / "labels.json").read_text())
        comp = json.loads((ds / "hidden" / "composition.json").read_text())
        order = json.loads((ds / "MANIFEST.json").read_text())["order"]
        tasks = {t: json.loads((ds / "env" / "incoming" / f"{t}.json").read_text()) for t in order}
        calibrated = TaskReuse(ds / "env").threshold
        rows = []
        for guards in (False, True):
            for tau in taus + ["calibrated"]:
                pol = TaskReuse(ds / "env", threshold=calibrated if tau == "calibrated" else tau, use_guards=guards)
                correct = wrong = 0
                for t in order:
                    ans, _ = pol.lookup(tasks[t])
                    if ans is None:
                        pol.record(tasks[t], labels[t])
                    elif ans == labels[t]:
                        correct += 1
                    else:
                        wrong += 1
                reusable = sum(comp[t] in ("dup", "repeat") for t in order)
                rows.append({"guards": guards, "tau": tau, "correct": correct, "wrong": wrong,
                             "recall": correct / reusable, "n": len(order)})
        out[name] = {"calibrated_tau": calibrated, "rows": rows}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, DATASETS):
        for guards, style in ((False, "--"), (True, "-")):
            rs = [r for r in out[name]["rows"] if r["guards"] == guards and r["tau"] != "calibrated"]
            lbl = "with guards" if guards else "MinHash only"
            ax.plot([r["tau"] for r in rs], [r["correct"] / r["n"] for r in rs], style, color="tab:green",
                    label=f"correct reuse ({lbl})")
            ax.plot([r["tau"] for r in rs], [r["wrong"] / r["n"] for r in rs], style, color="tab:red",
                    label=f"wrong reuse ({lbl})")
        ax.axvline(out[name]["calibrated_tau"], color="gray", lw=1, ls=":")
        ax.set_title(f"{name} (calibrated tau={out[name]['calibrated_tau']:.3f})", fontsize=9)
        ax.set_xlabel("similarity threshold tau")
    axes[0, 0].set_ylabel("fraction of incoming tasks")
    axes[1, 0].set_ylabel("fraction of incoming tasks")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "threshold_sweep.png", dpi=150)
    return out


def apply_diff(ref: str, message: str) -> str:
    """Reconstruct a tool output from its reference and a [content-reuse] diff (losslessness check)."""
    old, out, pos = ref.splitlines(), [], 0
    body = message.split("\n")[1:]
    i = 0
    while i < len(body):
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", body[i])
        a, la = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
        start = a - 1 if la else a                       # zero-length hunk inserts after line a
        out += old[pos:start]
        pos = start + la
        i += 1
        while i < len(body) and not body[i].startswith("@@"):
            if body[i].startswith("+"):
                out.append(body[i][1:])
            i += 1
    return "\n".join(out + old[pos:])


def content_simulation():
    """Replay scripted read_file trajectories (the files each corpus task needs) through ContentReuser."""
    res = {}
    for name in ["hosts", "configs", "revisions", "logs"]:
        ds = ROOT / "datasets" / name
        env = ds / "env"
        order = json.loads((ds / "MANIFEST.json").read_text())["order"]
        raw = sent = reuses = lossless = 0
        for t in order:
            task = json.loads((env / "incoming" / f"{t}.json").read_text())
            if name == "hosts":
                paths = [f"snapshots/{task['host']}/{task[k]}.txt" for k in ("from_snapshot", "to_snapshot")]
            elif name == "configs":
                paths = [f"configs/{task['service']}/{task[k]}.yaml" for k in ("env_a", "env_b")]
            elif name == "revisions":
                paths = [f"documents/{task['document']}/v{n}.md" for n in range(1, 9)]
            else:
                paths = [f"logs/{task['service']}/{task['date']}.log",
                         f"logs/{task['service']}/{sorted((env / 'logs' / task['service']).iterdir())[0].name}"]
            c = ContentReuser()
            for p in paths:
                text = (env / p).read_text()
                out = c.process("read_file", {"path": p}, text)
                raw, sent = raw + len(text), sent + len(out)
                if out.startswith("[content-reuse] Near"):
                    reuses += 1
                    ref_label = out.split("earlier output of ")[1].split(": identical")[0]
                    ref = next(txt for lbl, txt in c.outputs if lbl == ref_label)
                    lossless += apply_diff(ref, out).splitlines() == text.splitlines()
        res[name] = {"tasks": len(order), "chars_raw": raw, "chars_sent": sent,
                     "saved_frac": 1 - sent / raw, "diff_reuses": reuses, "lossless": lossless}
    return res


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    acc = minhash_accuracy()
    print(json.dumps(acc, indent=2))
    (RES / "offline_minhash.json").write_text(json.dumps(acc, indent=2))
    cs = content_simulation()
    print(json.dumps(cs, indent=2))
    (RES / "offline_content.json").write_text(json.dumps(cs, indent=2))
    sw = sweep()
    (RES / "offline_sweep.json").write_text(json.dumps(sw, indent=2))
    for name, d in sw.items():
        g = {r["tau"]: (r["correct"], r["wrong"]) for r in d["rows"] if r["guards"]}
        ng = {r["tau"]: (r["correct"], r["wrong"]) for r in d["rows"] if not r["guards"]}
        print(f"{name:10s} cal={d['calibrated_tau']:.3f}  guards@0.8={g[0.8]} cal={g['calibrated']}  "
              f"noguard@0.8={ng[0.8]} noguard@0.9={ng[0.9]} noguard@1.0={ng[1.0]}")
