Model: Qwen/Qwen2.5-0.5B-Instruct (float32), greedy, 40 items, split=stress, CPU.

| Measure | Schema mask, forced keys (this repo) |
|---|---|
| Valid output | 100% (40/40) |
| Usable and correct | 40% (16/40) |
| All fields correct after cleanup | 40% (16/40) |
| Field-level accuracy | 75.6% |
|   name correct | 34/40 |
|   age correct | 27/40 |
|   city correct | 26/40 |
|   job correct | 34/40 |
| LM forward passes per output | 13.5 |
| Dead ends hit | 0 |
| Backtracks | 0 |
| Seconds per output (CPU) | 11.28 |
