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

**Main finding so far (corrected Nov 27, 2026):** in a rerun of the report's setup, Outlines'
"valid but wrong" fields were almost all **empty strings** (53 of 57). They were caused by a
**hidden decoding default, not by constrained decoding**. Qwen2.5-Instruct ships with
`repetition_penalty: 1.1`, and Hugging Face applies it even to greedy decoding. JSON repeats
the token ` "` by design, so the penalty pushes the model toward the empty-string token
` "",`. With the penalty off, the same Outlines setup got **40/40** records fully correct on
both test sets (22/40 and 30/40 with it on).

> Correction: on Nov 26 this README said the empty strings came from token misalignment in
> the mask. Session 1 tested that and found it wrong: the mask allowed the model's preferred
> token, and the repetition penalty pushed it down. Details in
> [`sessions/session-1.md`](sessions/session-1.md).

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

### 1. The report's gap reproduces, and a hidden repetition penalty causes it

"All 4 fields right" is counted after cleanup (code fences removed). Rep. penalty = the
model's default `repetition_penalty` of 1.1, which Hugging Face applies even with greedy decoding.

| | easy: all 4 right | easy: field acc. | hard: all 4 right | hard: field acc. |
|---|---|---|---|---|
| Prompt only, rep. penalty 1.1 (default) | 25/40 | 90.6% | 37/40 | 98.1% |
| Prompt only, no rep. penalty | 39/40 | 99.4% | 40/40 | 100% |
| Outlines, rep. penalty 1.1 (default, the report's setup) | 22/40 | 80.6% | 30/40 | 83.8% |
| Outlines, no rep. penalty | **40/40** | **100%** | **40/40** | **100%** |
| My decoder, schema mask with forced keys (raw scores, no penalty) | **40/40** | **100%** | **40/40** | **100%** |

- **Valid output:** every masked method 40/40 on both splits. Prompt only: 0/40 in all 4
  prompt-only runs, because every output was wrapped in a Markdown code fence (as in the report).
- **With the default penalty, Outlines reproduces the report's failure:** 55% fully correct on
  easy (the report had 40%), with the same error type. 53 of its 57 wrong fields are empty strings.
- **With the penalty off, the failure goes away** for Outlines and almost goes away for the
  prompt alone. The constraint was never the problem.
- **The penalty hurts constrained output more than free text.** With the penalty on, Outlines
  (30/40 on hard) did worse than the prompt alone (37/40). A schema forces the model to repeat
  structural tokens (` "`, `":`, `, "`), and a repetition penalty punishes exactly those tokens.
- **The one error left without the penalty** is the report's own example: prompt-only wrote
  `"job": "newest mechanic"` for *"Our newest mechanic is Omar Dubois..."*. Every masked method
  got that record right.

**How we found it** ([`probe_empties.py`](probe_empties.py), session 1). The probe reruns every
Outlines record that has an empty field and logs, at each value start, the token Outlines chose
next to the model's top tokens. On raw scores, the model's top token after `"name":` was
usually ` "` (open a string), but Outlines chose ` "",` (open, close, comma: an empty value in
one token). Next we fed the same prefix to the Outlines mask by hand: the mask **allowed** ` "`,
and it was the top legal token. So something else in `generate` changed the scores. That was
the repetition penalty: ` "` occurs many times in the prompt and the JSON, so its score is cut,
and ` "",` wins. Over all 53 empty fields, the penalty flipped the top token in 31. In 19 of
the other 22, an earlier field in the same record was already empty: one forced empty value
made the model expect more.

### 1b. Dose-response: the stronger the penalty, the more empty fields

Session 1, part 2 (Nov 30). Same 40 + 40 items, the penalty set by hand. Each cell: records
with all 4 fields right (after cleanup), and the number of empty fields. Full table with
the wrong values: [`results/penalty_sweep.md`](results/penalty_sweep.md).

| Penalty | Outlines, easy | Outlines, hard | Prompt only, easy | Prompt only, hard |
|---|---|---|---|---|
| 1.0 (off) | 40/40 (0 empty) | 40/40 (0 empty) | 39/40 (0 empty) | 40/40 (0 empty) |
| 1.05 | 38/40 (2 empty) | 38/40 (5 empty) | 32/40 (0 empty) | 40/40 (0 empty) |
| 1.1 (model default) | 22/40 (28 empty) | 30/40 (25 empty) | 25/40 (1 empty) | 37/40 (0 empty) |
| 1.2 | 7/40 (72 empty) | 10/40 (80 empty) | 0/40 (37 empty) | 14/40 (48 empty) |
| 1.3 | 1/40 (111 empty) | 0/40 (110 empty) | 0/40 (77 empty) | 0/40 (102 empty) |

- **Accuracy falls fast and steadily as the penalty rises.** Already at 1.05, a few fields
  are empty. At 1.3, almost every string field is empty.
- **It is not only Outlines.** Prompt-only output also fills with empty strings at 1.2 and
  1.3, and it starts to leave out the last key (`job`). The penalty, not the mask, is the cause.
- **Numbers break too.** At 1.2 and 1.3, ages go wrong (59 for 60; at 1.3 even
  -1250896472). The digits of the right age are already in the sentence, so the penalty
  lowers them. **Extraction means copying from the input, and a repetition penalty punishes
  copying.** That is why it is so harmful for this task.

### 1c. Forbid the empty string: the model knew the answer

Outlines with `min_length=1` on every string field (regex `{1,}` in place of `*`), so `""` is
illegal.

| Outlines setting | easy: all 4 right | hard: all 4 right |
|---|---|---|
| default penalty 1.1, `""` allowed (the report's setup) | 22/40 (28 empty) | 30/40 (25 empty) |
| default penalty 1.1, strings must be non-empty | 38/40 (0 empty) | 39/40 (0 empty) |
| penalty off, strings must be non-empty | 40/40 (0 empty) | 40/40 (0 empty) |

- With the default penalty still on, forbidding `""` brings Outlines from 22/40 to 38/40 on
  easy. The model does not invent other wrong values. It writes the right ones.
- The errors left over are the same few non-empty errors the original Outlines run made
  (for example `"age": 59` for 60, and `"name": "Ben"` for "Ben Brown").
- So in the CSP view: the empty string was a legal value that should not have been in the
  domain. Removing it from the domain (a unary constraint) fixes most records, even with
  the penalty on. The better fix is still to turn the penalty off.

### 2. Without the penalty, stronger constraints and search had nothing left to fix

| Method | easy: all 4 right | hard: all 4 right | LM passes / record (easy, hard) | dead ends | backtracks | sec / record (easy, hard) |
|---|---|---|---|---|---|---|
| Schema mask, forced keys | 40/40 | 40/40 | 12.6, 12.6 | 0 | 0 | 6.83, 6.92 |
| Grounded, backtracking | 40/40 | 40/40 | 12.6, 12.6 | 0 | 0 | 6.87, 11.34 |
| Grounded, forward checking | 40/40 | 40/40 | 12.6, 12.6 | 0 | 0 | 6.73, 7.98 |
| Grounded, forward checking + beam | 40/40 | 40/40 | 28.9, 29.4 | 0 | 0 | 16.2, 20.63 |

Seconds on the hard split are inflated: other jobs shared the 2 CPU cores during that run.
Compare cost by LM forward passes.

- Grounding, backtracking, forward checking and beam search all score 40/40 on both splits.
  (These run on raw scores, so the penalty never applied to them.)
- **No dead ends.** Under the forced layout the model never wrote an ungrounded value, so
  backtracking never had to undo anything and behaved exactly like forward checking.
  The difference between them shows only in the unit test
  ([`tests/test_csp_decoding.py`](tests/test_csp_decoding.py)): with a scripted model, backtracking
  hits a dead end, backtracks once and spends an extra model call; forward checking prunes the
  dead prefix and never enters it.
- **Beam search costs about 2.3x the model calls** (28.9 forward passes per record against
  12.6 on easy) and changed no output here.

### 3. Session 2: when greedy picks a wrong valid output, is it a search error or a model error?

New `stress` split (40 items, 8 traps such as a second person in the sentence, an old city
written first, or an age to compute). Penalty off everywhere. Details:
[`sessions/session-2.md`](sessions/session-2.md).

| Method | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|
| Prompt only / Outlines | 17/40 / 17/40 | not run |
| Schema mask, greedy | 18/40 | 18/40 |
| Grounded, greedy | 18/40 | 18/40 |
| Grounded + beam search (width 4) | 18/40 | **20/40** |

- A wrong record is a **search error** if the model scores the correct record higher than the
  output (better search could find it), and a **model error** if not (Stahlberg & Byrne, 2019).
  [`search_vs_model_error.py`](search_vs_model_error.py) tests every wrong record.
- **Almost all errors are model errors:** 22 of 22 at 0.5B, 21 of 22 at 1.5B. At 0.5B, beam
  search returned exactly the greedy output in all 40 records.
- **Where search can help, it does.** At 1.5B, two records were search errors (with grounding),
  and beam search fixed both. Example: for *"...used to be a farmer but is now a plumber"*, greedy
  wrote "farmer, plumber"; grounded greedy wrote "farmer but is now a plumber" (valid, but it
  could not undo the first token "farmer"); grounded beam wrote "plumber".
- **A wider or whole-record beam does not help.** On the 20 records grounded beam 4 got wrong
  (1.5B), beams of width 8 and 16, and a beam over the whole record (width 4 and 8), changed
  no output at all, at up to 3.3 times the model calls. These records are model errors.
- **More items of the "used to be X, now Y" trap (40, 1.5B):** greedy, grounded greedy and
  grounded beam all got 24/40. Beam search did not fix the one search error there and made two
  outputs longer ("used to be a dentist but is now a pilot"). The 2-record gain above did not
  hold on more items.
- **A prompt fixes what search could not, at 1.5B.** A prompt that says to extract the main
  person's *current* age, city and job (`--prompt main`) raised 1.5B from 18 to 22/40 on the
  stress split and from 24 to 40/40 on the trap5 split. At 0.5B it lowered stress from 18 to
  16/40. Caveat: the prompt was written after seeing the errors, so a fresh test set is needed.
- **A constraint can turn a model error into a search error.** One record was a model error with
  the schema alone (the model preferred a made-up value). Grounding removed that value, the
  correct one became the model's favorite, and beam search found it.

### What this means for the report's two questions

1. *Do hard constraints give better results?* On these inputs, yes, but only once a hidden
   default is turned off. With the default repetition penalty, Outlines was worse than the
   prompt alone. A decoding setting that is harmless for free text can break structured output.
2. *Best valid output, or merely a valid one?* The report's "valid but wrong" outputs, as far as
   this rerun can tell, were a side effect of the penalty. On the stress split (session 2),
   masking almost always returned the model's best valid output; its errors were the model's
   errors. Search helped in the few cases where the model ranked the right answer first.

**Practical lesson:** state every decoding setting. "Greedy" in Hugging Face is not the same as
"argmax of the raw scores" when the model's `generation_config.json` sets a repetition penalty.

## Limitations

- Small study: 40 synthetic sentences per split, 0.5B (and 1.5B on the stress split), greedy
  decoding, exact-match scoring.
  It shows the mechanism; it is not a benchmark.
- New data. The report's original 40 Colab sentences were not saved, so this repo regenerates
  a set with the same design. Numbers are close in spirit to the report, not identical.
- Ceiling effect. Every method without the penalty scored (almost) 100%, so these inputs cannot
  rank those methods against each other.
- We cannot check the report's original run, so "the report's empty strings came from the same
  penalty" is likely but not proven. Outlines calls Hugging Face `generate`, which reads the
  model's `generation_config.json`, so the report's run very probably had it.
- One model. Other models ship other defaults (or none), so the size of this effect will vary.
- My decoder re-tokenizes the text at each step and forces the JSON punctuation. Outlines
  works on a compiled automaton over tokens. Validity and the greedy choice are the same
  idea, but speed numbers are not comparable to optimized engines (Geng et al., 2025).
- Grounding fits extraction, where every answer is a span of the input. It does not fit tasks
  where the answer must be computed or normalized (for example "forty-five" -> 45).
- The beam returns the most probable valid value under the model. That is not always the
  correct value; it only removes the cost of one bad early commitment.

## Status and next steps

Started Nov 26, 2026. Done so far: decoders, tests, the Outlines baseline, and the first
results on 2 splits. **Session 1** (Nov 27–30, closed): the empty strings came from the
default repetition penalty; see [`sessions/session-1.md`](sessions/session-1.md).
**Session 2** (in progress): search errors vs model errors on a harder `stress` split; see
[`sessions/session-2.md`](sessions/session-2.md). Planned next:

1. **Find the empty-string cause.** *Done in session 1:* the default repetition penalty
   (probe over all 53 empty fields, a penalty sweep from 1.0 to 1.3, and a non-empty-string
   test). See [`sessions/session-1.md`](sessions/session-1.md).
2. **Make "valid but not best" happen under the forced layout.** *Started in session 2:* a
   stress split, 0.5B and 1.5B, search errors vs model errors, wider and whole-record beams
   (no gain), a trap5 split (no gain from search), and a prompt fix (large gain at 1.5B).
   Next: test the prompt on fresh sentences, and beam search on top of the new prompt.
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
python run_experiment.py --methods outlines@1.2 soft@1.2      # set the repetition penalty by hand
python summarize_sweep.py                                     # penalty sweep table -> results/penalty_sweep.md
```

Prompt-only and Outlines methods: `soft` / `outlines` keep the model's default repetition
penalty (1.1); `soft_norp` / `outlines_norp` turn it off (1.0); `soft@1.2` / `outlines@1.2`
set it by hand; `outlinesmin1` makes every string non-empty.
The first run downloads the model (about 1 GB) from Hugging Face. A run resumes where it stopped, so the committed `results/` are skipped; pass `--out` to a new folder for a fresh run.
Outputs go to `results/<split>/`: `raw.jsonl` (every output with its score), `summary.json`, `summary.md`.
Peak memory is about 3 GB; run one experiment at a time on an 8 GB machine.

## Files

```
cdcsp/data.py         synthetic sentences: easy, hard, stress and trap5 splits (seed 442)
cdcsp/constraints.py  consistent / feasible / complete checks per field
cdcsp/decoders.py     the methods (Outlines baseline is in cdcsp/lm.py)
cdcsp/lm.py           Hugging Face wrapper with a per-step cache, and a fake LM for tests
cdcsp/scoring.py      the report's measures
run_experiment.py     runs everything and writes results/
probe_outlines_tokens.py  token-level view of one Outlines output
probe_empties.py      session 1: token-level probe of every empty Outlines field
summarize_sweep.py    session 1: repetition-penalty sweep table
search_vs_model_error.py  session 2: is each wrong record a search error or a model error?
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
