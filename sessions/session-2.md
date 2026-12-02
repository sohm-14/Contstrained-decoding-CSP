# Session 2: when greedy decoding picks a wrong valid output, can search fix it?

Status: **started Dec 1, 2026; first results the same day.** See the checklist at the end.

## Result in one paragraph

On the stress split, greedy decoding with a schema mask gets 18/40 records right (penalty off),
at both 0.5B and 1.5B. **Almost every wrong record is a model error:** the model itself gives
the wrong record a higher probability than the correct one (22 of 22 at 0.5B, 21 of 22 at
1.5B). No search can fix a model error, and indeed beam search changed nothing at 0.5B. At
1.5B there were **two search errors**, and beam search with grounding fixed **both** (18 to
20/40). So the report's answer to question 2 is: masking gives the model's best valid output
in almost all cases; search helps only in the few cases where the model prefers the correct
answer, and there it works. Most errors need something other than search.

## Where we are

- Session 1 showed that the report's "valid but wrong" outputs came from a decoding default
  (the repetition penalty), not from constrained decoding. With the penalty off, every masked
  method got 40/40 on the easy and hard splits.
- So the report's **question 2** is still open:
  *does pruning tokens give the best valid output, or merely a valid one?*
- On easy and hard inputs we could not test it: greedy was always right, so there was
  nothing for search to fix.

## Why this session matters

The report's own hypothesis was: *the path from a valid output to a better one runs through
search and stronger consistency, the classical CSP tools.* This session tests that, on inputs
where greedy decoding really makes mistakes.

## The idea in one picture

A greedy decoder builds the answer one token at a time and never goes back. That is
backtracking search that **never backtracks**. If its first choice is wrong, it cannot recover.
Two kinds of wrong answer are possible, and they need different fixes:

| Kind | What it means | What fixes it |
|---|---|---|
| **Search error** | The model gives the *correct* full answer a higher probability than the answer greedy picked. Greedy just did not find it. | Better search (beam, backtracking) |
| **Model error** | The model itself prefers the wrong answer. | Not search. A stronger constraint, a better prompt, or a bigger model |

This split comes from machine translation research (Stahlberg & Byrne, 2019, "On NMT search
errors and model errors"). To tell the two apart, we score the correct record and the greedy
record under the model and compare their probabilities. If the correct record scores higher, it
is a search error.

## The new test set: `stress` (40 items, 8 templates)

Each sentence has one feature that can pull greedy decoding off the right value. The right
answer stays clear to a human reader.

| # | Example | Trap |
|---|---|---|
| 0 | *At 19, Sofia Patel left Salem; now 60, they work as a pilot in Dallas...* | an earlier age, a second city |
| 1 | *Lena Dubois's sister, a 31-year-old farmer in Salem, says Lena Dubois is 45...* | a second person with an age, a job and a city |
| 2 | *..., 46, has been a teacher in Portland for 9 years and owns 3 bikes.* | extra numbers |
| 3 | *... (32) spent 12 years in Salem as a cashier and now works in Dallas as a carpenter.* | old city and old job first |
| 4 | *Ask Jordan Miller, 52, about Kwame Sato: the 33-year-old pharmacist...* | a second person named first |
| 5 | *... lives on Salem Street in Denver, and used to be a farmer but is now a plumber.* | a street named like a city, an old job |
| 6 | *The teacher Omar Mensah turns 58 next month...* (gold age 57) | the age must be **computed**; it is not in the sentence |
| 7 | *Profile: Dallas \| teacher \| age 62 \| Ben Fischer (formerly a farmer in Salem...)* | the city comes first, in the name's usual place |

Template 6 is also a test of **over-constraining**: the grounding rule says "the age must be a
number in the sentence", so it rules out the right answer (57). A constraint that is too strong
must make that item fail. This checks that our grounded methods behave as the CSP view predicts.

A first check (16 items, schema mask with forced keys, penalty off): **9 of 16 records wrong.**

## Results

All runs: penalty off (raw scores for our decoders, `repetition_penalty=1.0` for Outlines and
prompt only), greedy, 40 stress items. 1.5B ran in bfloat16 (float32 did not fit in 7 GB).

### Accuracy (records with all 4 fields right, after cleanup)

| Method | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|
| Prompt only | 17/40 | not run |
| Outlines | 17/40 | not run |
| Schema mask, forced keys (greedy) | 18/40 | 18/40 |
| Grounded, backtracking | 18/40 | not run |
| Grounded, forward checking (greedy) | 18/40 | 18/40 |
| Grounded, forward checking + beam (width 4) | 18/40 | **20/40** |

At 0.5B, beam search gave **exactly** the greedy output in all 40 records.

### By trap (0.5B, schema mask; each template has 5 items)

| Trap | Right |
|---|---|
| 0: an earlier age, a second city | 5/5 |
| 1: a second person with age, job, city | 0/5 (1.5B: 3/5) |
| 2: extra numbers | 5/5 |
| 3: old city and old job written first | 0/5 |
| 4: a second person named first | 0/5 |
| 5: a street named like a city, an old job | 5/5 (1.5B: 3/5) |
| 6: age must be computed (not in the sentence) | 0/5 |
| 7: city in the name's usual place | 3/5 |

Prompt only and Outlines fail the same traps. Grounding cannot help with these traps: the
wrong values ("Salem", "31", "Jordan Miller") are real spans of the sentence.

### Search errors vs model errors (`results/stress*/errors_*.jsonl`)

| Model, method | Wrong records | Search errors | Model errors |
|---|---|---|---|
| 0.5B, schema mask greedy | 22 | 0 | 22 |
| 1.5B, schema mask greedy | 22 | 1 (#05) | 21 |
| 1.5B, grounded greedy | 22 | 2 (#05, #13) | 20 |

The model errors are not close calls. At 0.5B the wrong record scores higher by 1.3 to 16
log-probability units (median 6.6).

### The one place search helped (1.5B, trap 5)

*"Lena Mensah is 30, lives on Salem Street in Denver, and used to be a farmer but is now a plumber."*

| Method | `job` | log P(record): gold vs output |
|---|---|---|
| Schema mask, greedy | "farmer, plumber" (made up, not in the sentence) | -9.59 vs -10.14: search error |
| + grounding, greedy | "farmer but is now a plumber" (a real span) | -9.59 vs -11.04: search error |
| + grounding + beam | **"plumber"** | correct |

- Greedy took "farmer" as the first token and could not go back. Grounding kept the output
  a real span, so it had to continue "...but is now a plumber". It was valid, but not the best.
  This is the report's "valid but not best" case, seen exactly.
- Beam search kept "plumber" as a second option and found that the full record scores higher.
- Record #13 shows one more effect: with the schema alone it was a **model error** (the model
  preferred the made-up "farmer, pilot"). Grounding removed that value from the domain. Inside
  the smaller domain the correct value was the model's favorite, so the error became a
  **search error**, and beam fixed it. **A stronger constraint can turn a model error into a
  search error, which search can then fix.** That is the CSP idea of propagation plus search,
  working together.

### What this means for the report's question 2

- *Best valid output, or merely a valid one?* For these models and traps, masking almost
  always returns the model's best valid output. When that output is wrong, it is because the
  model prefers the wrong answer (a model error), not because greedy missed a better one.
- Search pays off only when the model ranks the correct answer first. Then it works (2 of 2 at
  1.5B). Constraints such as grounding can make that happen more often.
- The common traps (a second person, an old city written first, an age to compute) are model
  errors. Fixes there must change what the model prefers: a bigger or better model, a prompt
  that says which person, or a constraint that encodes the rule (for example "the current city").

### Step 1 (Dec 2, scheduled run): a wider beam and a whole-record beam

Question: the field-by-field beam of width 4 fixed 2 records. Does a wider beam, or a beam
over the whole record at once, fix more?

Setup: Qwen2.5-1.5B (bfloat16), grounded, stress split. To fit the run in the time budget,
the new beams ran only on the **20 records that beam 4 got wrong**: a wider beam can only
add correct records there. (It could in principle break one of the 20 records beam 4 got
right; we did not test that.)

| Search | Width | Fixed (of the 20 records beam 4 got wrong) | Output changed vs beam 4 | LM forward passes per record |
|---|---|---|---|---|
| per field | 4 | 0/20 | 0/20 | 31.6 |
| per field | 8 | 0/20 | 0/20 | 55.6 |
| per field | 16 | 0/20 | 0/20 | 102.8 |
| whole record | 4 | 0/20 | 0/20 | 45.7 |
| whole record | 8 | 0/20 | 0/20 | 86.7 |

- **Null result: no wider or whole-record beam changed a single output** of the 20.
- This is what the search-error analysis predicts: these 20 records are model errors (the
  model scores the wrong record higher), so no search, however wide, picks the right one.
- The cost grows fast: a width-16 beam needs about 3.3 times the model calls of width 4, for
  no gain here.
- The whole-record beam (`rbeam4_grounded`, `rbeam8_grounded`) scores the full record, so
  a field's value can depend on the other fields. That did not help either.

### Step 2 (Dec 2, scheduled run): more items of trap 5

Question: on the stress split, beam search fixed 2 records, both of trap 5 ("used to be a
farmer but is now a plumber"). Does that hold on more items of this trap?

New `trap5` split: 40 items, 8 templates, each with an old job and a current job (gold = the
current job). Qwen2.5-1.5B (bfloat16), penalty off.

| Method | All 4 fields right | `job` right |
|---|---|---|
| Schema mask, greedy | 24/40 | 24/40 |
| Grounded, greedy | 24/40 | 24/40 |
| Grounded + beam (width 4) | 24/40 | 24/40 |

- **Null result: beam search did not help here.** All three methods got the same 24 records
  right. Name, age and city were right in all 40 records; every error is in `job`.
- **Search errors: 1 of 16** wrong records (#16, for both greedy methods). The other 15 are
  model errors.
- Beam search changed 2 outputs, and both stayed wrong. It even made them longer:
  "dentist" became "used to be a dentist but is now a pilot", and #16 (the one search error)
  became "used to be an electrician but is now a nurse". A per-field beam ranks complete
  values of one field, and a longer grounded span can score higher than the short right one.
- By template (5 items each): "was a teacher for years; now they work as a carpenter" 0/5
  (the old job is picked), "carpenter (previously teacher)" 0/5 (the whole span is copied,
  which exact-match scoring counts as wrong), "used to be X but is now Y" 1/5,
  "switched from X to Y" 3/5, the other four templates 5/5.
- **So the stress-split gain from beam search (2 records) does not hold on more items of the
  same trap.** It was a small effect on 2 sentences, not a general one.

### Step 3 (Dec 2): change what the model prefers, with the prompt

Question: steps 1 and 2 showed that the errors are model errors, so search cannot fix them.
Does a prompt that names the rules behind the errors fix them?

New prompt (`--prompt main`, in `cdcsp/scoring.py`): *the sentence is about one main person;
extract their information as it is now: full name, current age (compute it if needed), the
city where they live or work now, and their current job (just the job, without old jobs or
extra words); ignore other people, past cities and past jobs.* Same JSON keys. Method: schema
mask with forced keys, greedy, penalty off.

| Split, model | Report's prompt | New prompt | Records fixed | Records broken |
|---|---|---|---|---|
| stress, 0.5B | 18/40 | 16/40 | 1 | 3 |
| stress, 1.5B | 18/40 | **22/40** | 5 | 1 |
| trap5, 1.5B | 24/40 | **40/40** | 16 | 0 |

By trap at 1.5B on the stress split (each 5 items, old prompt → new prompt): old city and old
job written first 0 → 2; a street named like a city 3 → 5; city in the name's place 2 → 3;
a second person with age, job, city 3 → 2; **a second person named first 0 → 0**; **an age
to compute 0 → 0**; the other two traps 5 → 5.

- **At 1.5B, the prompt fixes many of the errors that search could not.** On trap5 every
  record is now right. This fits the diagnosis: these were model errors, and the prompt
  changes what the model prefers.
- **At 0.5B, the same prompt makes results slightly worse** (18 → 16). The small model does not
  follow the longer instructions; for example it wrote "Salem Street, Denver" as the city.
- Two traps stay at 0/5 at 1.5B: a second person named first, and an age to compute. The
  prompt says how to handle both, and the model still gets them wrong.
- Search errors vs model errors with the new prompt (1.5B, stress): 18 wrong records,
  **3 search errors**, 15 model errors. Beam search was not run on these yet.
- **Caveat:** I wrote this prompt after seeing the errors, and it names the traps ("old
  jobs", "past cities"). That makes the test easier than a fresh one. A fair test needs new
  sentences written after the prompt was fixed.

## Limitations of this session

- 40 items per split, 8 templates, 2 small models, greedy.
- Exact-match scoring: "carpenter (previously teacher)" counts as wrong for "carpenter".
- 1.5B in bfloat16: log-probabilities are a little less exact than in float32.
- The search-error test scores each record with its standard tokenization, not the token path
  the decoder took.
- Trap 6 (age to compute) is a case where grounding *must* fail: the right age is not in the
  sentence. The schema-only decoders failed it too, by copying the number from the sentence.

## The plan (as written at the start of the session)

| Step | What we do | What it tells us |
|---|---|---|
| 1 | Run all methods on the stress split, penalty off (`soft_norp`, `outlines_norp`, `fc_schema`, `bt_grounded`, `fc_grounded`, `beam_grounded`) | Which methods fix which traps |
| 2 | For each wrong greedy record: compare log P(correct record) with log P(greedy record) (`search_vs_model_error.py`) | Search errors or model errors? That is question 2, measured |
| 3 | If there are search errors: does beam search catch them? A wider beam? | Does the report's "search" fix work when it can? |
| 4 | If most are model errors: try a bigger model (Qwen2.5-1.5B) on the same items | Does scale turn model errors into correct answers? |

## What each result would mean

- **Mostly search errors, and beam fixes them:** the report's hypothesis holds. Greedy masking
  gives *a* valid output, and search finds the *best* one.
- **Mostly search errors, but beam (width 4, per field) misses them:** search helps in principle,
  but our search is too narrow or too local (it decides each field alone).
- **Mostly model errors:** the model's best valid answer is wrong. No search can fix that. Then
  the answer to question 2 is "merely valid, and search does not help". The fix must change what
  the model prefers (constraints such as grounding, or a bigger model).

## Checklist

- [x] Session plan (this file)
- [x] Stress split (`--split stress`), checked on 16 items
- [x] `search_vs_model_error.py`: search error vs model error per wrong record
- [x] All methods on the stress split (40 items, 0.5B)
- [x] Search-vs-model-error table (0.5B and 1.5B)
- [x] Bigger model: Qwen2.5-1.5B, schema mask, grounded, grounded + beam
- [x] README updated
- [x] Wider beam (8, 16) and whole-record beam (4, 8), at 1.5B: no output changed (Dec 2)
- [x] Prompt fix for the common model errors (Dec 2): 1.5B stress 18 → 22/40, trap5 24 → 40/40; 0.5B 18 → 16/40
- [ ] Next: beam search with the new prompt (3 search errors at 1.5B); new sentences to test the prompt fairly; a constraint fix
- [x] More items for trap 5 (40, 1.5B): beam search did not help, 24/40 for all methods (Dec 2)
