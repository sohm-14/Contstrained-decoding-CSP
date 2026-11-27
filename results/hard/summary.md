Model: Qwen/Qwen2.5-0.5B-Instruct, greedy, 40 items, split=hard, CPU.

| Measure | Prompt only (soft) | Outlines schema mask (report's hard) | Schema mask, forced keys (this repo) | Grounded, backtracking (no lookahead) | Grounded, forward checking | Grounded, forward checking + beam |
|---|---|---|---|---|---|---|
| Valid output | 0% (0/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| Usable and correct | 0% (0/40) | 75% (30/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| All fields correct after cleanup | 92% (37/40) | 75% (30/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| Field-level accuracy | 98.1% | 83.8% | 100.0% | 100.0% | 100.0% | 100.0% |
|   name correct | 40/40 | 32/40 | 40/40 | 40/40 | 40/40 | 40/40 |
|   age correct | 39/40 | 39/40 | 40/40 | 40/40 | 40/40 | 40/40 |
|   city correct | 40/40 | 30/40 | 40/40 | 40/40 | 40/40 | 40/40 |
|   job correct | 38/40 | 33/40 | 40/40 | 40/40 | 40/40 | 40/40 |
| LM forward passes per output | n/a (not counted) | n/a (not counted) | 12.6 | 12.6 | 12.6 | 29.4 |
| Dead ends hit | 0 | 0 | 0 | 0 | 0 | 0 |
| Backtracks | 0 | 0 | 0 | 0 | 0 | 0 |
| Seconds per output (CPU) | 4.21 | 16.93 | 6.92 | 11.34 | 7.98 | 20.63 |
