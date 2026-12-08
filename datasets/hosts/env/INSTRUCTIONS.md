# Host inventory differences

Snapshots live in `snapshots/<host>/<date>.txt`. For each task in
`incoming/<tid>.json`, compare the `[packages]` section of `from_snapshot` and `to_snapshot` for the
given host and list every package whose version differs, formatted `name:old->new`, sorted.
`history.jsonl` holds previously verified answers.

Write `answer.json` as: `{"changed": ["pkg:1.2.3->1.2.5", ...]}`
