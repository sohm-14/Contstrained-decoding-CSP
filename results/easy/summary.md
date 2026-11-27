Model: Qwen/Qwen2.5-0.5B-Instruct, greedy, 40 items, split=easy, CPU.

| Measure | Prompt only (soft) | Outlines schema mask (report's hard) | Schema mask, forced keys (this repo) | Grounded, backtracking (no lookahead) | Grounded, forward checking | Grounded, forward checking + beam |
|---|---|---|---|---|---|---|
| Valid output | 0% (0/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| Usable and correct | 0% (0/40) | 55% (22/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| All fields correct after cleanup | 62% (25/40) | 55% (22/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| Field-level accuracy | 90.6% | 80.6% | 100.0% | 100.0% | 100.0% | 100.0% |
|   name correct | 40/40 | 34/40 | 40/40 | 40/40 | 40/40 | 40/40 |
|   age correct | 40/40 | 38/40 | 40/40 | 40/40 | 40/40 | 40/40 |
|   city correct | 39/40 | 22/40 | 40/40 | 40/40 | 40/40 | 40/40 |
|   job correct | 26/40 | 35/40 | 40/40 | 40/40 | 40/40 | 40/40 |
| LM forward passes per output | n/a (free generation) | n/a (free generation) | 12.6 | 12.6 | 12.6 | 28.9 |
| Dead ends hit | 0 | 0 | 0 | 0 | 0 | 0 |
| Backtracks | 0 | 0 | 0 | 0 | 0 | 0 |
| Seconds per output (CPU) | 3.74 | 16.83 | 6.83 | 6.87 | 6.73 | 16.2 |
