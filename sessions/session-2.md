# Session 2: when greedy decoding picks a wrong valid output, can search fix it?

Status: **started Dec 1, 2026.** See the checklist at the end.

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

## The plan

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
- [ ] All methods on the stress split (40 items)
- [ ] Search-vs-model-error table
- [ ] Beam width test, if there are search errors
- [ ] Bigger model, if most are model errors
- [ ] README updated
