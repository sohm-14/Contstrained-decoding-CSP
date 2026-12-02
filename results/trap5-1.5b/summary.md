Model: Qwen/Qwen2.5-1.5B-Instruct (bfloat16), greedy, 40 items, split=trap5, CPU.

| Measure | Schema mask, forced keys (this repo) | Grounded, forward checking | Grounded, forward checking + beam |
|---|---|---|---|
| Valid output | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| Usable and correct | 60% (24/40) | 60% (24/40) | 60% (24/40) |
| All fields correct after cleanup | 60% (24/40) | 60% (24/40) | 60% (24/40) |
| Field-level accuracy | 90.0% | 90.0% | 90.0% |
|   name correct | 40/40 | 40/40 | 40/40 |
|   age correct | 40/40 | 40/40 | 40/40 |
|   city correct | 40/40 | 40/40 | 40/40 |
|   job correct | 24/40 | 24/40 | 24/40 |
| LM forward passes per output | 13.6 | 13.4 | 33.2 |
| Dead ends hit | 0 | 0 | 0 |
| Backtracks | 0 | 0 | 0 |
| Seconds per output (CPU) | 7.14 | 6.8 | 17.4 |
