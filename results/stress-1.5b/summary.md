Model: Qwen/Qwen2.5-1.5B-Instruct (bfloat16), greedy, 40 items, split=stress, CPU.

| Measure | Schema mask, forced keys (this repo) | Grounded, forward checking | Grounded, forward checking + beam |
|---|---|---|---|
| Valid output | 100% (40/40) | 100% (40/40) | 100% (40/40) |
| Usable and correct | 45% (18/40) | 45% (18/40) | 50% (20/40) |
| All fields correct after cleanup | 45% (18/40) | 45% (18/40) | 50% (20/40) |
| Field-level accuracy | 80.0% | 80.0% | 81.2% |
|   name correct | 34/40 | 34/40 | 34/40 |
|   age correct | 31/40 | 31/40 | 31/40 |
|   city correct | 30/40 | 30/40 | 30/40 |
|   job correct | 33/40 | 33/40 | 35/40 |
| LM forward passes per output | 12.6 | 12.8 | 30.9 |
| Dead ends hit | 0 | 0 | 0 |
| Backtracks | 0 | 0 | 0 |
| Seconds per output (CPU) | 5.49 | 5.69 | 14.0 |
