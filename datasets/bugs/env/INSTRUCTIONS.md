# Bug triage

For each bug report in `incoming/<tid>.json`, identify the owning component and the
root cause. The component is determined by the source path of the failing frame (see
`components.md`); the root cause by the exception type (see `root_causes.md`).
`history.jsonl` holds previously verified triage decisions.

Write `answer.json` as: `{"component": "...", "root_cause": "..."}`
