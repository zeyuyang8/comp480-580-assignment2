# Configuration drift

Configs live in `configs/<service>/<env>.yaml`. For each task in
`incoming/<tid>.json`, list every dotted key (`section.key`) whose value differs between `env_a` and
`env_b` for the service, sorted. `history.jsonl` holds previously verified answers.

Write `answer.json` as: `{"keys": ["section.key", ...]}`
