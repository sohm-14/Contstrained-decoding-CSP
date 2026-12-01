# Repetition-penalty sweep (session 1)

Qwen2.5-0.5B-Instruct, greedy, 40 items per split. The model's default penalty is 1.1.
"All 4 right" is after cleanup (code fences removed). "Empty" = fields equal to "".

## easy split

| Penalty | prompt only: all 4 right | prompt only: empty | outlines: all 4 right | outlines: empty | outlines (non-empty strings): all 4 right | outlines (non-empty strings): empty |
|---|---|---|---|---|---|---|
| 1.0 | 39/40 | 0 | 40/40 | 0 | 40/40 | 0 |
| 1.05 | 32/40 | 0 | 38/40 | 2 |  |  |
| 1.1 (default) | 25/40 | 1 | 22/40 | 28 | 38/40 | 0 |
| 1.2 | 0/40 | 37 | 7/40 | 72 |  |  |
| 1.3 | 0/40 | 77 | 1/40 | 111 |  |  |

Wrong fields, Outlines with non-empty strings, penalty 1.0: none

Wrong fields, Outlines with non-empty strings, penalty 1.1: `age`: "59" for "60" (1x), `name`: "Ben" for "Ben Brown" (1x), `age`: "30" for "24" (1x)

## hard split

| Penalty | prompt only: all 4 right | prompt only: empty | outlines: all 4 right | outlines: empty | outlines (non-empty strings): all 4 right | outlines (non-empty strings): empty |
|---|---|---|---|---|---|---|
| 1.0 | 40/40 | 0 | 40/40 | 0 | 40/40 | 0 |
| 1.05 | 40/40 | 0 | 38/40 | 5 |  |  |
| 1.1 (default) | 37/40 | 0 | 30/40 | 25 | 39/40 | 0 |
| 1.2 | 14/40 | 48 | 10/40 | 80 |  |  |
| 1.3 | 0/40 | 102 | 0/40 | 110 |  |  |

Wrong fields, Outlines with non-empty strings, penalty 1.0: none

Wrong fields, Outlines with non-empty strings, penalty 1.1: `age`: "59" for "60" (1x)

