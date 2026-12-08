# Citation verification

Check each citation in `incoming/<tid>.json` against `refdb.jsonl`
(match by authors and title). If year and pages both match, status is `verified` and field is
`none`. Otherwise status is `mismatch` and field names the first mismatching field, checking
`year` before `pages`. `history.jsonl` holds previously verified checks.

Write `answer.json` as: `{"status": "verified|mismatch", "field": "none|year|pages"}`
