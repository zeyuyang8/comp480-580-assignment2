"""Aggregate results/raw/seed*/<dataset>__<config>.jsonl into tables and plots.

Outputs: results/summary.json, results/summary.md, figures/{per_dataset,
efficiency_vs_correctness, overhead_vs_savings, content_compression}.png
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW, FIG, RES = ROOT / "results" / "raw", ROOT / "figures", ROOT / "results"
DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "revisions", "logs"]
CONFIGS = ["baseline", "task", "content", "both"]
COLORS = dict(zip(CONFIGS, ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"]))
METRICS = ["accuracy", "tool_calls", "requests", "input_tokens", "wall_s", "overhead_s", "cost"]


def load():
    runs = defaultdict(list)          # (dataset, config) -> list of per-seed record lists
    for f in sorted(RAW.glob("seed*/*.jsonl")):
        name, config = f.stem.split("__")
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        runs[name, config].append(recs)
    return runs


def summarize(recs):
    s = {"n": len(recs), "accuracy": float(np.mean([r["passed"] for r in recs])),
         "reused": sum(r["reused"] for r in recs)}
    for k in ["tool_calls", "requests", "input_tokens", "output_tokens", "wall_s", "cost",
              "tool_chars_raw", "tool_chars_sent"]:
        s[k] = float(sum(r.get(k, 0) for r in recs))
    s["overhead_s"] = float(sum(r["lookup_s"] + r["postprocess_s"] + r["index_init_s"] for r in recs))
    s["content_diff"] = sum(r.get("content_stats", {}).get("diff", 0) + r.get("content_stats", {}).get("exact", 0)
                            for r in recs)
    s["wrong_reuse"] = sum(r["reused"] and not r["passed"] for r in recs)
    return s


def main():
    runs = load()
    table = {}
    for (name, config), seeds in runs.items():
        per_seed = [summarize(r) for r in seeds]
        table[name, config] = {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0]}
        table[name, config]["acc_per_seed"] = [p["accuracy"] for p in per_seed]
        table[name, config]["seeds"] = len(per_seed)
    names = [d for d in DATASETS if all((d, c) in table for c in CONFIGS)]
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    (RES / "summary.json").write_text(json.dumps({f"{d}/{c}": v for (d, c), v in table.items()}, indent=2))

    # ---- markdown tables
    lines = ["| dataset | config | accuracy | reused | tool calls | requests | input tokens | wall s | MinHash s | cost $ |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    tot = defaultdict(lambda: defaultdict(float))
    for d in names:
        for c in CONFIGS:
            t = table[d, c]
            for k in METRICS + ["reused", "n", "wrong_reuse"]:
                tot[c][k] += t[k] * (t["n"] if k == "accuracy" else 1)
            lines.append(f"| {d} | {c} | {t['accuracy']:.3f} | {t['reused']:.1f} | {t['tool_calls']:.1f} | "
                         f"{t['requests']:.1f} | {t['input_tokens']:,.0f} | {t['wall_s']:.1f} | "
                         f"{t['overhead_s']:.3f} | {t['cost']:.4f} |")
    lines += ["", "**Totals over all datasets (mean over seeds), relative to baseline:**", "",
              "| config | accuracy | reused | wrong reuses | tool calls | requests | input tokens | wall s | MinHash s | cost $ |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    b = tot["baseline"]
    for c in CONFIGS:
        t = tot[c]
        rel = lambda k: f"{t[k]:,.0f} ({100 * (t[k] / b[k] - 1):+.1f}%)"
        lines.append(f"| {c} | {t['accuracy'] / t['n']:.3f} | {t['reused']:.1f} | {t['wrong_reuse']:.1f} | "
                     f"{rel('tool_calls')} | {rel('requests')} | {rel('input_tokens')} | "
                     f"{t['wall_s']:,.0f} ({100 * (t['wall_s'] / b['wall_s'] - 1):+.1f}%) | {t['overhead_s']:.2f} | "
                     f"{t['cost']:.3f} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- per-dataset relative bars
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    x, w = np.arange(len(names)), 0.2
    for ax, k in zip(axes.flat, ["accuracy", "input_tokens", "tool_calls", "requests", "wall_s", "cost"]):
        for i, c in enumerate(CONFIGS):
            if k == "accuracy":
                vals = [table[d, c][k] for d in names]
            else:
                vals = [100 * table[d, c][k] / max(table[d, "baseline"][k], 1e-9) for d in names]
            ax.bar(x + (i - 1.5) * w, vals, w, color=COLORS[c], label=c)
        ax.set_xticks(x, names, rotation=30, fontsize=8)
        ax.set_title(k if k == "accuracy" else f"{k} (% of baseline)")
        if k == "accuracy":
            ax.set_ylim(0, 1.05)
        else:
            ax.axhline(100, color="k", lw=0.8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "per_dataset.png", dpi=150)

    # ---- efficiency vs correctness
    fig, ax = plt.subplots(figsize=(7, 5))
    markers = dict(zip(CONFIGS, "osD^"))
    for c in CONFIGS:
        xs = [100 * table[d, c]["input_tokens"] / table[d, "baseline"]["input_tokens"] for d in names]
        ys = [table[d, c]["accuracy"] for d in names]
        ax.scatter(xs, ys, marker=markers[c], color=COLORS[c], s=50, label=c, alpha=0.8)
        tx = 100 * tot[c]["input_tokens"] / b["input_tokens"]
        ax.scatter([tx], [tot[c]["accuracy"] / tot[c]["n"]], marker=markers[c], color=COLORS[c], s=220,
                   edgecolor="k", linewidth=1.5)
    lo = min(table[d, c]["accuracy"] for d in names for c in CONFIGS)
    ax.set_ylim(min(0.9, lo - 0.02), 1.01)
    ax.set(xlabel="input tokens (% of baseline, per dataset)", ylabel="verified accuracy",
           title="Efficiency vs correctness (large outlined = all datasets)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "efficiency_vs_correctness.png", dpi=150)

    # ---- overhead vs savings
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, c in enumerate(["task", "content", "both"]):
        ov = [table[d, c]["overhead_s"] for d in names]
        sv = [table[d, "baseline"]["wall_s"] - table[d, c]["wall_s"] for d in names]
        ax[0].bar(x + (i - 1) * w, ov, w, color=COLORS[c], label=f"{c}: MinHash overhead")
        ax[1].bar(x + (i - 1) * w, sv, w, color=COLORS[c], label=f"{c}: wall time saved")
    ax[0].set_yscale("log")
    ax[0].set(title="MinHash overhead per dataset (s, log scale)")
    ax[1].set(title="Wall-clock time saved vs baseline (s)")
    ax[1].axhline(0, color="k", lw=0.8)
    for a in ax:
        a.set_xticks(x, names, rotation=30, fontsize=8)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "overhead_vs_savings.png", dpi=150)

    # ---- content compression
    fig, ax = plt.subplots(figsize=(8, 4))
    raw = [table[d, "content"]["tool_chars_raw"] for d in names]
    sent = [table[d, "content"]["tool_chars_sent"] for d in names]
    ax.bar(x - 0.2, raw, 0.4, label="tool output chars (raw)", color="#bbbbbb")
    ax.bar(x + 0.2, sent, 0.4, label="chars sent to model", color=COLORS["content"])
    for i, d in enumerate(names):
        ax.text(i, max(raw[i], sent[i]), f"{table[d, 'content']['content_diff']:.0f} reuses\n"
                f"{100 * (1 - sent[i] / max(raw[i], 1)):.0f}% saved", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, names, rotation=30, fontsize=8)
    ax.set_ylim(0, max(raw) * 1.15)
    ax.set(title="Content-level reuse: tool-output characters (content-only config)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "content_compression.png", dpi=150)


if __name__ == "__main__":
    main()
