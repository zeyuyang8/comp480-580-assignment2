# Incident log analysis

Logs live in `logs/<service>/<date>.log`. For each task in
`incoming/<tid>.json`, find the first line with level ERROR in that log and report its request id
(`req=`) and error code (`code=`). `history.jsonl` holds previously verified answers.

Write `answer.json` as: `{"request_id": "...", "error_code": "..."}`
