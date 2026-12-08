# Support ticket resolution

Each incoming ticket (`incoming/<tid>.json`) needs a resolution id.
The correct resolution depends only on the ticket's `error_code` and `platform`, as given in
`resolution_matrix.md`. `history.jsonl` holds previously verified tickets and answers.

Write `answer.json` as: `{"resolution_id": "R-NN"}`
