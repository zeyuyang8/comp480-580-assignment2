# COMP 480/580 Assignment 2: MinHash reuse for agent trajectories

The solution is three files at the repository root:

| file | what it does |
|---|---|
| `minhash.py` | MinHash over 3-word shingles, 128 hash functions `(a*x+b) mod (2^31-1)`, banded LSH |
| `policy.py`  | task-level reuse: LSH lookup → calibrated threshold → field/identifier guards → answer agreement |
| `content.py` | content-level reuse: near-duplicate tool outputs are sent as a back-reference plus an exact line diff |

The report is `REPORT.pdf` (source `REPORT.md`; rebuild with `uv run --with markdown python experiments/build_pdf.py`) (figures are in `figures/`, numbers are in `results/`).

> **Note on the harness.** The official assignment repository (ten datasets, Spartacus harness and
> evaluation scripts) was not available when this was built. `harness/` contains a minimal stand-in:
> a tool-using agent (`read_file`, `grep`, `list_files`, `bash`, `write_file`) on OpenRouter
> `google/gemini-3.5-flash-lite`, plus a seeded generator for 8 datasets that follow the handout's
> layout (`env/`, `hidden/`, `verify.py`, `MANIFEST.json`). The three solution files depend only on
> the interfaces below, so wiring them into Spartacus takes a few lines in its loop:
>
> ```python
> policy = TaskReuse(env_dir)                       # once per dataset
> answer, info = policy.lookup(task)                # before the agent; None -> run the agent
> policy.record(task, answer)                       # only after verify.py says PASS
> reuser = ContentReuser()                          # once per task trajectory
> output = reuser.process(tool_name, args, output)  # on every tool result before it goes to the model
> ```

## Reproduce

```sh
uv sync                                              # Python 3.12, numpy, matplotlib
echo 'OPENROUTER_API_KEY=sk-or-...' > .env           # or export it; parent-directory .env also works
uv run python harness/make_datasets.py --seed 0      # regenerate datasets/ (deterministic)
uv run python -m unittest discover -s tests -v       # unit tests, no network
uv run python experiments/offline.py                 # MinHash accuracy + threshold sweep (no LLM)
./experiments/run_all.sh                             # 8 datasets x 4 configs x seeds {0,1}
uv run python experiments/analyze.py                 # tables + figures
# a single run:
uv run python harness/run.py --dataset datasets/hosts --config both --seed 0 --out results/raw/seed0
```

Configs: `baseline`, `task` (task-level reuse only), `content` (content-level reuse only), `both`.
