# Constrained decoding as a CSP

An extension of our CMPSC 442 (Artificial Intelligence, Penn State, Fall 2026) project,
*Constraint-Guided Generation in LLMs* (Soham Gosaliya and Ellyot Castillo).
Original report: [`report/CMPSC442_constraint_guided_generation_report.pdf`](report/CMPSC442_constraint_guided_generation_report.pdf).

The course project asked two questions:

1. How are logical and syntactic constraints enforced during neural text generation, and do they give better results?
2. Does pruning tokens give the **best** valid output, or merely **a** valid one?

The report treated each output position as a CSP variable and the vocabulary as its domain.
Token masking (constrained decoding) is then a form of **forward checking**: after each token,
it removes every next token that cannot lead to a valid output. It ran one experiment
(Qwen2.5-0.5B-Instruct + Outlines, 40 extraction prompts) and found:

- Masking made 100% of outputs valid, against 0% with the prompt alone.
- But 60% of the masked outputs still had a wrong field, for example `"city": ""` and
  `"job": "newest mechanic"`. **The mask enforces syntax, not truth**, and a greedy decoder
  never revisits an early choice.

The report ended with a hypothesis: *the path from a valid output to a better one runs through
search and stronger consistency, the same tools classical CSP solvers use.*

**This repo tests that hypothesis.** It is the start of a longer study; see
[Status and next steps](#status-and-next-steps).

**First finding (Nov 2026):** in a rerun of the report's setup, Outlines' "valid but wrong"
fields were almost all **empty strings** (53 of 57). With the same model, prompt, schema and
greedy decoding, they came from *how the mask was laid over the tokens*, not from the
constraint idea. A decoder that forces the JSON keys and lets the
model choose only the values got 40/40 records fully correct on both test sets; Outlines got
22/40 and 30/40.

## Question

Starting from the report's hard condition, which classical CSP idea closes the gap between
*valid* and *correct*?

- **Stronger constraints** (a tighter domain per variable), and
- **Search** (do not commit greedily to the first token),

and what does **forward checking** buy over **plain backtracking** when the stronger
constraint can only be checked at the end of a value?

## Method

Same task design as the report: information extraction from synthetic sentences built from
5 templates with random names, ages, cities and jobs (40 items, fixed seed). Two splits:

- **easy**: the report's style, e.g. *"Our newest mechanic is Zara Weber from Boston, who just turned 45."*
- **hard**: each sentence adds a distractor of the kind the report saw fail: a second city,
  a second person with an age and a job, or extra words beside the job, e.g.
  *"Born in Salem, Amara Petrov (46) now lives in Portland, where they work as a teacher."*

 The model must
return `{"name": str, "age": int, "city": str, "job": str}`. Qwen2.5-0.5B-Instruct, greedy,
CPU, the same prompt for every method.

Apart from the `outlines` baseline, I wrote the decoder myself, so every CSP step is visible in
[`cdcsp/decoders.py`](cdcsp/decoders.py). The JSON keys and punctuation are forced; the model
chooses only the value tokens. The masked argmax is exact: candidates are scanned in
probability order and the first legal token wins.

| Method | CSP analogue | Constraint on each value |
|---|---|---|
| `soft` | generate-and-test | none during decoding (prompt only) |
| `outlines` | forward checking, schema only | JSON schema compiled by Outlines 1.3; the model also writes the keys and whitespace (the report's exact hard condition) |
| `fc_schema` | forward checking, schema only | JSON type; keys and punctuation forced by my decoder |
| `bt_grounded` | backtracking, no lookahead | type during decoding; *grounding* checked only when the value closes, then chronological backtracking (8 candidates per node, 60-call budget per field) |
| `fc_grounded` | forward checking | type + grounding, checked at every token |
| `beam_grounded` | forward checking + search | as `fc_grounded`, with best-first beam search (width 4) per field; returns the most probable complete valid value |

**Grounding** is a unary constraint from domain knowledge: a string value must be a non-empty
span of the input sentence, and `age` must be a number that appears in it. For forward
checking this has a cheap exact test: a prefix can still be completed if and only if it occurs
in the sentence ([`cdcsp/constraints.py`](cdcsp/constraints.py)). This is the same idea as
the bank-form problem that started this project: a form value must come from the client's
data, not from the model's imagination.

Measures (same as the report): **valid** = raw output parses and matches the schema;
**usable and correct** = valid and all 4 fields exactly right; **all correct after cleanup** =
strip code fences and take the first JSON object, then all 4 fields right; **field-level
accuracy** over all 160 fields. I also count **LM forward passes**, **dead ends** (a finished
value that breaks a constraint) and **backtracks**.

## Result

All runs: Qwen2.5-0.5B-Instruct, greedy, 40 items per split, 2 CPU cores. Full tables:
[`results/easy/summary.md`](results/easy/summary.md), [`results/hard/summary.md`](results/hard/summary.md).
Every output with its score is in `raw.jsonl` next to each summary.

### 1. The report's gap reproduces, and it comes from how the mask is built

| | easy: all 4 fields right | easy: field accuracy | hard: all 4 fields right | hard: field accuracy |
|---|---|---|---|---|
| Prompt only (soft), after cleanup | 25/40 | 90.6% | 37/40 | 98.1% |
| Outlines schema mask (report's hard) | 22/40 | 80.6% | 30/40 | 83.8% |
| Schema mask, forced keys (this repo) | **40/40** | **100%** | **40/40** | **100%** |

- **Valid output:** both masks 40/40 on both splits. Prompt only: 0/40, because all 80 soft
  outputs were wrapped in a Markdown code fence (the same pattern as the report). On the easy
  split, 14 soft outputs also left out `job`.
- **Outlines reproduces the report's failure.** 55% fully correct on easy, against 40% in the
  report, with the same error type. Of its 31 wrong fields on easy, **28 are empty strings**
  (`"city": ""` 18 times). On hard, 25 of 26 wrong fields are empty strings.
- **Same schema, same model, same prompt, no empty strings.** When the keys and punctuation are
  forced and the model only chooses value tokens, every field is right.
- On the hard split, Outlines (30/40) is *worse* than the prompt alone after cleanup (37/40).
  A hard constraint guaranteed validity and still cost accuracy.

**Why the empty strings? (first look, item 0)** [`probe_outlines_tokens.py`](probe_outlines_tokens.py)
prints the tokens Outlines chose next to the model's own top choices. For
*"Our newest pilot is Sofia Patel from Dallas, who just turned 60."*:

| Value position | Model's top token (log-prob) | Outlines chose |
|---|---|---|
| after `{"name":` | ` "` (-0.19, p = 0.83) | ` "",` |
| after `"city":` | ` "",` (-0.28) | ` "",` |
| after `"job":` | ` "` (-0.30) | ` ""` |

- ` "",` is **one token** that opens a string, closes it, and writes the next comma. It assigns a
  CSP variable *and* moves past it in one step, the mismatch between tokens and variables that
  Bonlarron et al. (2025) describe. The schema allows `""`, so the mask accepts it.
- Greedy decoding takes the best **legal** token. So at `name` and `job` the model's top
  token ` "` (open a string, then write the value) must have been masked. Why the automaton
  removed it there, while it allowed the same token in front of the key `"age"`, is open.
- **Errors cascade.** At `city`, after one empty value was already in the record, the model
  itself preferred the empty token. One bad early assignment changed the model's later choices,
  which is the greedy, no-backtracking problem from the report.

This is one item. Next step 1 runs the probe on every empty output.

### 2. With a clean layout, stronger constraints and search had nothing left to fix

| Method | easy: all 4 right | hard: all 4 right | LM passes / record (easy, hard) | dead ends | backtracks | sec / record (easy, hard) |
|---|---|---|---|---|---|---|
| Schema mask, forced keys | 40/40 | 40/40 | 12.6, 12.6 | 0 | 0 | 6.83, 6.92 |
| Grounded, backtracking | 40/40 | 40/40 | 12.6, 12.6 | 0 | 0 | 6.87, 11.34 |
| Grounded, forward checking | 40/40 | 40/40 | 12.6, 12.6 | 0 | 0 | 6.73, 7.98 |
| Grounded, forward checking + beam | 40/40 | 40/40 | 28.9, 29.4 | 0 | 0 | 16.2, 20.63 |

Seconds on the hard split are inflated: other jobs shared the 2 CPU cores during that run.
Compare cost by LM forward passes.

- Grounding, backtracking, forward checking and beam search all score 40/40 on both splits.
- **No dead ends.** Under the forced layout the model never wrote an ungrounded value, so
  backtracking never had to undo anything and behaved exactly like forward checking.
  The difference between them shows only in the unit test
  ([`tests/test_csp_decoding.py`](tests/test_csp_decoding.py)): with a scripted model, backtracking
  hits a dead end, backtracks once and spends an extra model call; forward checking prunes the
  dead prefix and never enters it.
- **Beam search costs about 2.3x the model calls** (28.9 forward passes per record against
  12.6 on easy) and changed no output here.

### What this means for the report's two questions

1. *Do hard constraints give better results?* It depends less on "hard vs soft" than on **how
   the constraint is laid out over tokens**. The same JSON schema gave 55% or 100% fully correct
   records depending on the decoder.
2. *Best valid output, or merely a valid one?* With Outlines, often merely valid: the schema
   admitted `""`, and greedy decoding took it. With the forced layout the greedy valid output was
   also the correct one on these inputs, so this study has not yet found a case where search
   (beam) beats greedy on a real model. Finding that case is next step 2.

## Limitations

- Small study: 40 synthetic sentences, one 0.5B model, greedy decoding, exact-match scoring.
  It shows the mechanism; it is not a benchmark.
- New data. The report's original 40 Colab sentences were not saved, so this repo regenerates
  a set with the same design. Numbers are close in spirit to the report, not identical.
- Ceiling effect. Every method from `fc_schema` onward scored 100%, so these inputs cannot rank
  those methods against each other. They only show that the forced layout removes the
  Outlines failure.
- The empty-string mechanism is checked on one item so far (next step 1 covers all of them).
- My decoder re-tokenizes the text at each step and forces the JSON punctuation. Outlines
  works on a compiled automaton over tokens. Validity and the greedy choice are the same
  idea, but speed numbers are not comparable to optimized engines (Geng et al., 2025).
- Grounding fits extraction, where every answer is a span of the input. It does not fit tasks
  where the answer must be computed or normalized (for example "forty-five" -> 45).
- The beam returns the most probable valid value under the model. That is not always the
  correct value; it only removes the cost of one bad early commitment.

## Status and next steps

Started Nov 26, 2026. Done so far: decoders, tests, the Outlines baseline, and the first
results on 2 splits. **Session 1 (step 1 below) is in progress:** plan and status in
[`sessions/session-1.md`](sessions/session-1.md). Planned next:

1. **Find the empty-string cause.** Run the probe on every empty Outlines output. Check that each
   one comes from a token such as ` "",` that spans more than one CSP variable, and find out
   why ` "` is masked at a value start. Then test a fix inside the mask (require a non-empty
   string, or forbid a value and its closing quote in one token) against the forced layout.
2. **Make "valid but not best" happen under the forced layout.** Harder inputs (two people in a
   sentence, titles such as "Dr.", ages in words, longer paragraphs) and larger models (1.5B, 3B),
   so that greedy commits to a wrong first token. That is where beam search and lookahead
   should show a gain, or fail to.
3. **Distribution distortion.** Compare the model's unconstrained probability of each masked
   output with that of the gold value (Park et al., 2024).
4. **Variable ordering.** Put a free-text "evidence" field before or after the answer fields and
   measure the effect, the report's claim about poor variable ordering.
5. **Sampling.** Repeat with temperature sampling over several seeds, with confidence intervals.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt   # Linux without a GPU: add --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q          # model-free tests of the CSP behaviour (1 s)
python run_experiment.py                 # all methods, easy split (about 40 min on 2 CPU cores)
python run_experiment.py --split hard    # distractor split
python run_experiment.py --n 5 --methods fc_schema outlines --out results/check   # quick check (about 3 min)
python run_experiment.py --summarize-only --split hard        # rebuild tables from raw.jsonl
```

The first run downloads the model (about 1 GB) from Hugging Face. A run resumes where it stopped, so the committed `results/` are skipped; pass `--out` to a new folder for a fresh run.
Outputs go to `results/<split>/`: `raw.jsonl` (every output with its score), `summary.json`, `summary.md`.
Peak memory is about 3 GB; run one experiment at a time on an 8 GB machine.

## Files

```
cdcsp/data.py         synthetic sentences (5 templates, seed 442)
cdcsp/constraints.py  consistent / feasible / complete checks per field
cdcsp/decoders.py     the methods (Outlines baseline is in cdcsp/lm.py)
cdcsp/lm.py           Hugging Face wrapper with a per-step cache, and a fake LM for tests
cdcsp/scoring.py      the report's measures
run_experiment.py     runs everything and writes results/
probe_outlines_tokens.py  token-level view of one Outlines output
probe_empties.py      session 1: token-level probe of every empty Outlines field
sessions/             one plan-and-status file per working session
tests/                dead-end, pruning and beam tests without a model
report/               the original CMPSC 442 report (PDF)
```

## References

- Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.). Ch. 6.
- Willard, B. T., & Louf, R. (2023). Efficient guided generation for large language models. arXiv:2307.09702.
- Lu, X., et al. (2022). NeuroLogic A\*esque decoding: Constrained text generation with lookahead heuristics. NAACL.
- Park, K., et al. (2024). Grammar-aligned decoding. NeurIPS 37.
- Bonlarron, A., Régin, F., De Maria, E., & Régin, J.-C. (2025). Large language model meets constraint propagation. arXiv:2505.24012.
- Geng, S., et al. (2025). Generating structured outputs from language models: Benchmark and studies. arXiv:2501.10868.
- Tam, Z. R., et al. (2024). Let me speak freely? EMNLP Industry.
- Kurt, W. (2024). Say what you mean: A response to "Let Me Speak Freely". .txt blog.
