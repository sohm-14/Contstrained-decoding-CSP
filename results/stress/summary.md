Model: Qwen/Qwen2.5-0.5B-Instruct (float32), greedy, 40 items, split=stress, CPU.

| Measure | Prompt only, no rep. penalty | Outlines, no rep. penalty | Schema mask, forced keys (this repo) | Grounded, backtracking (no lookahead) | Grounded, forward checking | Grounded, forward checking + beam |
|---|---|---|---|---|---|---|
| Valid output | 0% (0/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| Usable and correct | 0% (0/40) | 42% (17/40) | 45% (18/40) | 45% (18/40) | 45% (18/40) | 45% (18/40) |
| All fields correct after cleanup | 42% (17/40) | 42% (17/40) | 45% (18/40) | 45% (18/40) | 45% (18/40) | 45% (18/40) |
| Field-level accuracy | 76.9% | 77.5% | 77.5% | 77.5% | 77.5% | 77.5% |
|   name correct | 34/40 | 34/40 | 34/40 | 34/40 | 34/40 | 34/40 |
|   age correct | 27/40 | 27/40 | 27/40 | 27/40 | 27/40 | 27/40 |
|   city correct | 27/40 | 27/40 | 28/40 | 28/40 | 28/40 | 28/40 |
|   job correct | 35/40 | 36/40 | 35/40 | 35/40 | 35/40 | 35/40 |
| LM forward passes per output | n/a (not counted) | n/a (not counted) | 12.8 | 12.8 | 12.8 | 31.3 |
| Dead ends hit | 0 | 0 | 0 | 0 | 0 | 0 |
| Backtracks | 0 | 0 | 0 | 0 | 0 | 0 |
| Seconds per output (CPU) | 3.71 | 3.14 | 7.41 | 6.84 | 9.88 | 20.38 |
