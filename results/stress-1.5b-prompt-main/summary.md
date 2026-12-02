Model: Qwen/Qwen2.5-0.5B-Instruct (float32), greedy, 40 items, split=stress, CPU.

| Measure | Schema mask, forced keys (this repo) |
|---|---|
| Valid output | 100% (40/40) |
| Usable and correct | 55% (22/40) |
| All fields correct after cleanup | 55% (22/40) |
| Field-level accuracy | 81.2% |
|   name correct | 33/40 |
|   age correct | 31/40 |
|   city correct | 32/40 |
|   job correct | 34/40 |
| LM forward passes per output | 12.6 |
| Dead ends hit | 0 |
| Backtracks | 0 |
| Seconds per output (CPU) | 9.59 |
