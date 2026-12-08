# Revision tracking

Versions of each document live in `documents/<document>/v1.md` ... `v8.md`.
Parameters map to sentences as follows:

- `retention_days`: "Customer records are retained for N days after account closure."
- `max_login_attempts`: "Accounts lock after N consecutive failed login attempts."
- `review_months`: "Access rights are reviewed every N months by the system owner."
- `backup_hours`: "Full backups run every N hours and are verified weekly."
- `min_password`: "Passwords must contain at least N characters."

For each task in `incoming/<tid>.json`, answer the question for the given document and parameter.
`history.jsonl` holds previously verified answers.

Write `answer.json` as: `{"versions": [3, 5, ...]}`  (an empty list if it never changes)
