# Assignment 2: MinHash for Efficient Agent Trajectories

**Zeyu Yang** (NetID: zy45) · Code: <https://github.com/zeyuyang8/comp480-580-assignment2>

COMP 480/580, Fall 2026. Model: `google/gemini-3.5-flash-lite` (via OpenRouter), temperature 0, seeds 0 and 1.

> **Status, read first.**
> 1. **Harness and datasets are stand-ins.** The official assignment repository (ten datasets,
>    Spartacus, evaluation scripts) was not available. `harness/` holds a minimal tool-using agent
>    and a seeded generator for 8 datasets that follow the handout's layout and task types. Every
>    number below comes from these stand-ins, not from the official tasks.
> 2. **Run history.** A first pass of the agent experiments was discarded: the agent often skipped
>    `INSTRUCTIONS.md` and wrote the wrong JSON keys, in every config. The harness now puts the
>    instructions in the first message. A generator bug was also fixed: log timestamps were not
>    monotonic, which made “first ERROR” ambiguous. Only the logs dataset was regenerated and re-run;
>    the other datasets are byte-identical. All numbers below come from the final runs: 8 datasets ×
>    4 configs × 2 seeds = 896 task executions (agent runs plus reuses), about $2.4 of API cost.

## 1. Implementation

The solution is three files. The harness only calls `TaskReuse.lookup/record` and `ContentReuser.process`.

### 1.1 `minhash.py`: MinHash and LSH
* **Shingles.** Text is lower-cased and tokenized into words. Identifier-like tokens such as
  `E-1100`, `src/auth/session.py` and `4.2.1` are kept whole, so that a changed version or path
  changes several shingles. A document is the set of contiguous 3-word shingles.
* **Signature.** Each shingle gets a 31-bit fingerprint from `blake2b`, the standard hashing library.
  128 hash functions h_i(x) = (a_i x + b_i) mod (2^31 − 1) use a_i, b_i from a seeded RNG
  (seed 480). Component i of the signature is min over x ∈ S of h_i(x), computed with numpy in one
  vectorized pass. The estimate Ĵ is the fraction of agreeing components; it is unbiased, with
  standard deviation √(J(1−J)/128) ≤ 0.044.
* **LSH.** Banding with b × r = 128, so a pair becomes a candidate with probability
  1 − (1 − J^r)^b. Task reuse uses b = 16, r = 8 (knee ≈ 0.71) to keep candidate lists short and
  precise. Content reuse uses b = 32, r = 4 (knee ≈ 0.42) so it can catch looser near-duplicates.
  Candidates are re-ranked by full-signature Ĵ.

### 1.2 `policy.py`: task-level reuse (methodology for *safe* reuse)
MinHash measures lexical overlap, and a hard negative is designed to have high overlap and a
different answer. So similarity alone only nominates candidates. The decision rule is:

1. **Retrieve.** LSH candidates among the *verified* tasks: `history.jsonl` plus answers produced in
   this run that passed `verify.py`. `record()` is called only after PASS. The `tid` field is
   ignored.
2. **Similarity gate.** Ĵ ≥ τ, where τ is **calibrated on the verified history**, with no labels
   involved. It is set strictly above the similarity of the most similar pair of history tasks that
   the guards cannot tell apart yet have *different* answers (an empirical hard negative), with a
   floor of 0.8. If no such pair exists, τ = 0.8.
3. **Guards** (all must hold):
   * same field names;
   * every *short* field (≤ 3 words: platform, error code, host, date, env, parameter name, ...)
     is identical after normalization. In structured tasks these fields usually *are* the answer
     key, and a one-word edit there barely moves Ĵ;
   * the multiset of *identifier tokens* in the whole task is identical. These are tokens with a
     digit, inner punctuation (`.`, `/`, `-`, `:`) or inner capitals: versions, paths, years, page
     ranges, exception names.
4. **Agreement.** If several candidates pass and their answers differ, abstain.

If any check fails, the agent runs normally. The design is deliberately asymmetric: a wrong reuse
costs correctness, while a missed reuse costs only one agent run.

### 1.3 `content.py`: content-level reuse
One `ContentReuser` exists per task trajectory. Every tool output of at least 600 characters that
was shown to the model *in full* is indexed by sha256 and MinHash. Each new output is handled as
follows:
* **byte-identical** to an indexed output: a one-line back-reference (“identical to the earlier
  output of read_file(...)”);
* **Ĵ ≥ 0.5**: a back-reference plus an **exact unified line diff with 0 context lines** against
  that output. The diff is lossless, so every changed number, identifier or config value appears
  verbatim;
* **otherwise**, or when the compressed message is more than 60% of the original: the original
  output, unchanged.

References always point to full outputs, never to earlier diffs, so the model never has to resolve
a chain of diffs. `write_file` results are never touched.

## 2. Experimental setup

**Stand-in datasets** (`harness/make_datasets.py --seed 0`; byte-identical on regeneration):

| dataset | kind | what decides the answer | answer-changing edit used for hard negatives |
|---|---|---|---|
| tickets | record | (error_code, platform) → resolution matrix | platform changed, body text unchanged |
| bugs | record | source path → component, exception → root cause | path or exception name changed in the traceback |
| docs | record | workstream keyword → category; “confidential” → sensitivity | **one ordinary word** swapped or a sentence added/removed |
| citations | record | match against `refdb.jsonl`; first mismatching field | year changed by ±1 |
| hosts | corpus | package-version diff between two 2.8 kB snapshots | other snapshot date or other host |
| configs | corpus | differing keys between two env YAMLs (70 lines) | other service |
| revisions | corpus | versions (2–8) in which a parameter's sentence changed (3.4 kB × 8 versions) | other parameter |
| logs | corpus | first ERROR line in a 21 kB log | other date |

Each dataset has 14 incoming tasks, in manifest order:
* 4 genuine duplicates of history tasks: new tid plus cosmetic edits (greeting, spacing, field
  order or a symmetric env swap);
* 4 hard negatives that are distinct from every history task;
* 4 novel tasks;
* 2 *repeats* of earlier incoming novel tasks. These are reusable only if the agent's answer was
  verified and indexed.

History holds 36 records (record-based) or 20 (corpus-based), plus 6 embedded duplicate or
hard-negative pairs. Ground truth sits in `hidden/` and is read only by `verify.py` and by the
offline scoring scripts, never by `policy.py` or `content.py`.

**Agent.** The agent has the tools `list_files`, `read_file`, `grep`, `bash` and `write_file`, and
runs in a private copy of `env/`. Its first message contains `INSTRUCTIONS.md` and the task JSON.
It is limited to 20 requests, with temperature 0 and a fixed seed. The prompt, model and limits are
identical across configs.

**Configs.** `baseline`, `task`, `content`, `both`. **Metrics** per task: verified PASS, tool
calls, model requests, input (prompt) tokens summed over requests, wall-clock time, and the MinHash
overhead (index build, calibration, lookup, record and content processing), which is included in
wall time.

## 3. Reproduce
```sh
uv sync && echo 'OPENROUTER_API_KEY=...' > .env
uv run python harness/make_datasets.py --seed 0
uv run python -m unittest discover -s tests -v
uv run python experiments/offline.py          # Sections 4.1-4.3, no LLM
./experiments/run_all.sh                      # Section 4.4: 8 datasets x 4 configs x seeds {0,1}; resumable
uv run python experiments/analyze.py          # results/summary.md + figures
```

## 4. Results

### 4.1 MinHash correctness
![](figures/minhash_accuracy.png)

* **Estimator.** On 400 random set pairs (|A| = |B| ∈ [50, 400], J uniform), Ĵ has bias −0.004 and
  RMSE 0.036, consistent with the theoretical worst case √(0.25/128) = 0.044.
* **LSH.** Empirical candidate rates follow 1 − (1 − J^r)^b for both band settings.
* **Speed.** One 128-permutation signature over 300 shingles takes 0.14 ms.

### 4.2 Task-level reuse: threshold and guards
The policy was replayed over each dataset's incoming tasks in order. Tasks it does not reuse are
indexed with their true answer, which emulates an agent answer that passed verification. Each cell
gives *(correct reuses, wrong reuses)* out of 14 tasks; 6 are truly reusable (4 duplicates + 2
repeats).

| dataset | MinHash only τ=0.7 | τ=0.8 | τ=0.9 | τ=0.95 | τ=1.0 | guards, τ=0.8 | **guards, calibrated τ** |
|---|---|---|---|---|---|---|---|
| tickets | (5, 4) | (6, 4) | (4, 2) | (3, 0) | (3, 0) | (6, 0) | **(6, 0)**, τ=0.80 |
| bugs | (6, 3) | (6, 2) | (6, 0) | (6, 0) | (6, 0) | (6, 0) | **(6, 0)**, τ=0.80 |
| docs | (5, 3) | (5, 4) | (5, 2) | (6, 0) | (6, 0) | (5, 4) | **(6, 0)**, τ=0.969 |
| citations | (4, 3) | (3, 2) | (6, 0) | (6, 0) | (6, 0) | (6, 0) | **(6, 0)**, τ=0.80 |
| hosts | (0, 0) | (0, 0) | (3, 2) | (6, 0) | (6, 0) | (6, 0) | **(6, 0)**, τ=0.80 |
| configs | (0, 0) | (0, 0) | (0, 2) | (6, 1) | (6, 0) | (6, 0) | **(6, 0)**, τ=0.80 |
| revisions | (0, 0) | (0, 0) | (6, 1) | (6, 0) | (6, 0) | (6, 0) | **(6, 0)**, τ=0.80 |
| logs | (0, 0) | (0, 0) | (2, 6) | (6, 1) | (6, 0) | (6, 0) | **(6, 0)**, τ=0.80 |
| **total** | (20, 13) | (20, 12) | (32, 15) | (45, 2) | (45, 0) | (47, 4) | **(48, 0)** |

![](figures/threshold_sweep.png)

* **The final policy reuses 48 of the 48 reusable tasks with 0 wrong reuses**, rejecting all 32 hard
  negatives. That removes 43% of agent invocations per dataset, *conditional on* the 16 repeats
  passing verification on their first occurrence.
* **No single global threshold works without guards.** τ = 1.0 has no errors but loses the
  cosmetic duplicates on tickets: greetings drop Ĵ to about 0.87. τ = 0.9 makes 15 wrong reuses,
  6 of them on logs, where tasks differ only in the date field.
* In the corpus panels, the MinHash-only curves are at 0 for τ ≤ 0.85 because the policy
  **abstains**: these tasks are short and templated, so many history tasks clear a low τ with
  conflicting answers, and the agreement rule (step 4) refuses.
* **Docs is the case guards cannot fix.** A swapped keyword (“payroll” → “procurement”) is an
  ordinary word, not an identifier or a short field, and it leaves Ĵ as high as 0.94 (docs hard negatives span 0.84–0.94). Guards at τ = 0.8
  therefore still make 4 wrong reuses. History calibration finds such pairs in the verified history
  and lifts τ to 0.969 for docs alone, keeping it at 0.8 elsewhere.

### 4.3 Content-level reuse (scripted trajectories, no LLM)
Each corpus task's necessary `read_file` sequence was replayed through `ContentReuser`: two
snapshots, two configs, all 8 revisions, or the task's log plus one other log. Every diff was then
applied back to its reference to check losslessness.

| dataset | chars raw | chars sent | saved | diff reuses | lossless |
|---|---|---|---|---|---|
| revisions | 385,536 | 118,177 | **69.3%** | 98 | 98/98 |
| hosts | 79,356 | 45,768 | **42.3%** | 14 | 14/14 |
| configs | 33,612 | 24,231 | **27.9%** | 14 | 14/14 |
| logs | 606,339 | 606,339 | 0.0% | 0 | n/a |

**Overhead.** The policy's index build plus calibration takes 1.5–7 ms per dataset and a lookup
0.07 ms. Content processing takes 0.27 ms for a 3.4 kB output and 1.6 ms for a 21 kB log. A single
LLM request takes about 1 s, so the overhead is 3–4 orders of magnitude below the latency it can
remove.

**What the live agent does.** These are upper bounds for an agent that reads every needed file in
full. The live agent often uses `grep` or a `bash` one-liner instead (on revisions it grepped the
parameter across `v1..v8`), and outputs that small and unique are left unchanged by design. Live
savings are therefore lower; Section 4.4 measures them.

### 4.4 Agent runs: four configurations × 8 datasets
Model `google/gemini-3.5-flash-lite`; 14 tasks per dataset; values are the mean of seeds 0 and 1.
Wall time includes all MinHash overhead (“MinHash s”). Source data: `results/raw/seed*/`.

| dataset | config | accuracy | reused | tool calls | requests | input tokens | wall s | MinHash s | cost $ |
|---|---|---|---|---|---|---|---|---|---|
| tickets | baseline | 1.000 | 0.0 | 64.0 | 78.0 | 108,654 | 73.3 | 0.000 | 0.0327 |
| tickets | task | 1.000 | 6.0 | 36.5 | 44.5 | 60,114 | 39.1 | 0.017 | 0.0180 |
| tickets | content | 1.000 | 0.0 | 65.0 | 79.0 | 119,717 | 71.4 | 0.007 | 0.0309 |
| tickets | both | 1.000 | 6.0 | 36.0 | 44.0 | 57,440 | 40.3 | 0.017 | 0.0171 |
| bugs | baseline | 1.000 | 0.0 | 80.0 | 94.0 | 184,232 | 85.2 | 0.000 | 0.0331 |
| bugs | task | 1.000 | 6.0 | 45.5 | 53.5 | 103,608 | 46.2 | 0.014 | 0.0241 |
| bugs | content | 1.000 | 0.0 | 79.5 | 93.5 | 183,636 | 83.3 | 0.012 | 0.0331 |
| bugs | both | 1.000 | 6.0 | 44.5 | 52.5 | 93,981 | 47.8 | 0.019 | 0.0196 |
| docs | baseline | 1.000 | 0.0 | 71.0 | 85.0 | 126,454 | 79.7 | 0.000 | 0.0325 |
| docs | task | 1.000 | 6.0 | 41.0 | 49.0 | 60,276 | 42.6 | 0.015 | 0.0179 |
| docs | content | 1.000 | 0.0 | 72.0 | 86.0 | 131,520 | 74.1 | 0.010 | 0.0341 |
| docs | both | 1.000 | 6.0 | 40.5 | 48.5 | 65,284 | 43.0 | 0.021 | 0.0188 |
| citations | baseline | 1.000 | 0.0 | 74.0 | 88.0 | 155,117 | 76.7 | 0.000 | 0.0354 |
| citations | task | 1.000 | 6.0 | 46.0 | 54.0 | 113,414 | 49.6 | 0.012 | 0.0259 |
| citations | content | 1.000 | 0.0 | 79.0 | 93.0 | 192,119 | 86.7 | 0.015 | 0.0381 |
| citations | both | 1.000 | 6.0 | 44.5 | 52.5 | 110,258 | 50.9 | 0.023 | 0.0237 |
| hosts | baseline | 1.000 | 0.0 | 80.5 | 94.5 | 266,142 | 96.4 | 0.000 | 0.0610 |
| hosts | task | 1.000 | 6.0 | 46.5 | 54.5 | 157,256 | 56.7 | 0.014 | 0.0403 |
| hosts | content | 1.000 | 0.0 | 82.5 | 96.5 | 217,756 | 102.9 | 0.020 | 0.0797 |
| hosts | both | 1.000 | 6.0 | 48.5 | 56.5 | 129,934 | 56.4 | 0.024 | 0.0495 |
| configs | baseline | 1.000 | 0.0 | 107.0 | 121.0 | 198,967 | 134.2 | 0.000 | 0.0881 |
| configs | task | 1.000 | 6.0 | 60.0 | 68.0 | 113,151 | 72.8 | 0.014 | 0.0505 |
| configs | content | 1.000 | 0.0 | 107.5 | 121.5 | 216,650 | 124.7 | 0.018 | 0.0823 |
| configs | both | 1.000 | 6.0 | 62.0 | 70.0 | 115,994 | 72.2 | 0.022 | 0.0487 |
| revisions | baseline | 1.000 | 0.0 | 75.0 | 89.0 | 133,974 | 83.5 | 0.000 | 0.0389 |
| revisions | task | 1.000 | 6.0 | 45.5 | 53.5 | 92,765 | 49.8 | 0.015 | 0.0273 |
| revisions | content | 1.000 | 0.0 | 79.0 | 93.0 | 156,215 | 87.0 | 0.008 | 0.0443 |
| revisions | both | 1.000 | 6.0 | 44.5 | 52.5 | 84,340 | 48.9 | 0.017 | 0.0260 |
| logs | baseline | 1.000 | 0.0 | 48.5 | 62.5 | 424,326 | 57.2 | 0.000 | 0.0387 |
| logs | task | 1.000 | 6.0 | 29.0 | 37.0 | 251,682 | 33.8 | 0.016 | 0.0363 |
| logs | content | 1.000 | 0.0 | 48.5 | 62.5 | 446,882 | 57.4 | 0.057 | 0.0417 |
| logs | both | 1.000 | 6.0 | 28.5 | 36.5 | 261,336 | 34.3 | 0.047 | 0.0294 |

**Totals over all datasets (mean over seeds), relative to baseline:**

| config | accuracy | reused | wrong reuses | tool calls | requests | input tokens | wall s | MinHash s | cost $ |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 1.000 | 0.0 | 0.0 | 600 (+0.0%) | 712 (+0.0%) | 1,597,867 (+0.0%) | 686 (+0.0%) | 0.00 | 0.360 |
| task | 1.000 | 48.0 | 0.0 | 350 (-41.7%) | 414 (-41.9%) | 952,266 (-40.4%) | 391 (-43.1%) | 0.12 | 0.240 |
| content | 1.000 | 0.0 | 0.0 | 613 (+2.2%) | 725 (+1.8%) | 1,664,494 (+4.2%) | 687 (+0.2%) | 0.15 | 0.384 |
| both | 1.000 | 48.0 | 0.0 | 349 (-41.8%) | 413 (-42.0%) | 918,566 (-42.5%) | 394 (-42.6%) | 0.19 | 0.233 |

![](figures/per_dataset.png)
![](figures/efficiency_vs_correctness.png)
![](figures/overhead_vs_savings.png)
![](figures/content_compression.png)

**Findings.**
* **Correctness is preserved everywhere.** Every config reaches 100% verified accuracy on every
  dataset, for both seeds. Task-level reuse made 48 reuses per seed (all 4 duplicates + 2 repeats
  in each dataset) with 0 wrong reuses.
* **Task-level reuse removes about 42% of the work.** Tool calls fall 42%, requests 42%, input
  tokens 40% and wall time 43%; per dataset, input tokens fall 27–52%. Its own overhead is
  0.12 s in total across 112 tasks, against about 295 s of wall time saved.
* **Content-level reuse fires only where large near-duplicate files are read in full.** That
  happens on hosts (14 diffs, 34% of tool-output characters removed) and configs (14 diffs, 11%).
  On revisions the live agent grepped instead of reading versions, so there were only 2
  exact-duplicate hits. It never fired on the record datasets or on logs.
* **The content-only effect is within run-to-run noise, except on hosts.** Hosts input tokens fell
  18% (and 51% for `both`, vs 41% for `task`). On datasets where content reuse never fired
  (tickets, bugs, docs, citations, logs), the content-only config should equal baseline, yet its
  input tokens differ by −0% to +24%. That spread is the nondeterminism of the model's trajectories
  even at temperature 0, so smaller effects, such as configs' 11% character saving, cannot be
  resolved with 14 tasks × 2 seeds. The total over all datasets is +4% input tokens for content
  only, and +2% tool calls; neither is distinguishable from noise.
* **Overhead never matters.** Total MinHash time per config is at most 0.19 s across all 112 tasks,
  against an average of about 6 s per agent-run task.

## 5. Discussion

**Q1. When is task reuse beneficial?**
* Task reuse helps when tasks recur verbatim or near-verbatim and the answer is a *deterministic
  function of the task text plus a static environment*. Examples are ticket routing, bug triage,
  citation checks, and corpus questions over fixed snapshots or logs.
* A verified duplicate then removes the whole agent execution: 0 requests, 0 tool calls, 0 tokens,
  and about 0.1 ms instead of about 6 s. In the live runs that applied to 6 of 14 tasks per dataset
  and cut tool calls by 42% and wall time by 43%, at 100% accuracy.
* Reuse is not valid when the environment the answer depends on can change between the two tasks
  (a log that is still growing, a moving “latest” snapshot), or when the answer depends on the
  request time. The cached answer is only as valid as the assumption that the environment is
  unchanged.

**Q2. Is high similarity sufficient?**
* No. Examples from the stand-in data, all with high Ĵ and different answers:
  * a tickets hard negative identical to a history ticket except `platform: ios → android`
    (Ĵ ≈ 0.89–0.93; different resolution);
  * a bugs report whose traceback path changes `src/auth/` → `src/billing/` (Ĵ ≈ 0.80–0.87;
    different component);
  * a logs task with only the date changed (Ĵ ≈ 0.93–0.95; different first error).
* MinHash only nominates candidates. The short-field and identifier guards reject these three
  because the edits land in a short field or an identifier token.
* Where an edit is neither (docs' keyword swap), the history-calibrated threshold rejects it.
  Section 4.2 shows 0 of 32 hard negatives reused.

**Q3. How does the threshold affect performance?**
* Lowering τ finds more cosmetic duplicates (tickets needs τ ≤ 0.87) but admits hard negatives
  (logs at τ = 0.9: 6 wrong reuses). Raising it to 1.0 is safe but misses duplicates.
* The safe operating point differs per dataset: about 0.8 is fine for tickets/bugs/citations
  *with guards*, while docs needs about 0.97.
* So a single threshold is not appropriate. Our answer is a guarded policy plus a per-dataset τ
  calibrated from the dataset's own verified history. This is legitimate because it uses only data
  the agent is allowed to see.

**Q4. When is content-level reuse effective?**
* It helps when the agent reads several large, mostly identical files within one task. In the live
  runs this was **hosts**: the agent reads two 2.8 kB snapshots that differ in a few package lines,
  the second is sent as a 4-line diff, tool-output characters fall 34%, and input tokens fall 18%
  (content only) or 51% (both, vs 41% for task alone). Configs behaved the same way, with an 11%
  character saving. Scripted full-read trajectories give the upper bound: revisions 69%, hosts 42%,
  configs 28%.
* Whether it fires depends on the agent's *access pattern*, not just the data. On revisions the live
  agent grepped the parameter sentence across `v1..v8` instead of reading each version, so the 69%
  upper bound turned into 2 exact-duplicate hits and about 1%.
* It gives little or no benefit on logs. Every line carries a unique timestamp and request id, so
  two daily logs share almost no 3-word shingles (Ĵ ≪ 0.5) even though they are structurally
  alike. The agent also mostly greps logs, producing short outputs that are below the size floor.
* It also does nothing for record datasets, where tool outputs are small and distinct.

**Q5. Which optimization is more valuable?**
* *Task-level* reuse saves the most per hit, the whole trajectory, but only on recurring tasks. Its
  risk is correctness: a wrong reuse is a guaranteed failure, so it needs guards and calibration.
* *Content-level* reuse is correctness-preserving by construction, since the diff is lossless. It
  saves input tokens and some latency on every corpus task, but not tool calls (the read still
  happens), and only when large near-duplicate outputs occur. A remaining risk is that the model
  misreads a diff. In our runs that never happened: all 92 task runs that received a compressed tool output
  passed.
* Measured here, task-level reuse is clearly more valuable: −40% input tokens, −42% tool calls and
  −43% wall time, against content-only effects within noise (+4% tokens overall, −18% on hosts).
* Prefer task reuse for high-volume, repetitive, record-style workloads with a static environment.
  Prefer content reuse for one-off analytical tasks over versioned or replicated artifacts. The two
  compose: `both` applies content reuse to whatever task reuse does not eliminate.

**Q6. Limitations and one improvement.**
* *Lexical ≠ semantic.* A paraphrased duplicate (“login rejected” vs “authentication token
  refused”) has low Ĵ and is missed. Symmetric tasks with swapped fields (configs `env_a`/`env_b`)
  have different shingles and different short fields, so the guards conservatively refuse a
  reuse that would be valid. Conversely, a one-word semantic change (docs) has very high Ĵ.
* *Hidden context.* The task text may not capture everything the answer depends on (the
  environment version, the date of the request).
* *Overhead.* MinHash is cheap here (≤ 2 ms per call), but overhead outweighs savings when outputs
  are small and unique: on logs the content reuser checked every large output (0.06 s in total)
  and saved nothing. Overhead can also dominate with a very large index
  where many candidates must be re-scored.
* *Improvement.* Make the reuse key **schema-aware**: canonicalize the task first (drop the tid,
  sort and order-normalize symmetric fields, normalize dates and paths), then require an exact match
  on the fields the instructions say determine the answer. Use MinHash only on free text, and add an
  embedding similarity check as a second opinion for paraphrases. For content reuse, use per-line
  shingles that mask timestamps and ids (`<TS> INFO svc=<S> req=<ID> ...`), so that templated logs
  become near-duplicates whose diffs carry only the masked values that matter.
