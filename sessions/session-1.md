# Session 1: why does Outlines write empty strings?

Status: **closed Nov 30, 2026.** Main question answered Nov 27; the dose-response and the
non-empty-string test done Nov 30. See the checklist at the end.

## Result in one paragraph

The empty strings are **not** caused by the mask. They are caused by a **hidden default**:
Qwen2.5-Instruct's `generation_config.json` sets `repetition_penalty: 1.1`, and Hugging Face
applies it even when decoding is greedy. The penalty lowers the score of every token that has
already appeared. JSON repeats ` "` again and again, so the model's natural "start the value"
token ` "` is pushed below ` "",`, a single token that writes an **empty** value and the next
comma. With the penalty off, Outlines gets **40/40** on both test sets (22/40 and 30/40 with it on).

**This corrects the Nov 26 README**, which blamed token misalignment in the mask.

## Where we are (the short version)

- Our 442 report used Outlines to force valid JSON. Every output was valid, but many fields
  were wrong. The report said: "the mask enforces syntax, not truth."
- In this repo we reran that setup. 53 of the 57 wrong fields were **empty strings**,
  for example `"city": ""`.
- Our own decoder used the same model, the same prompt and the same schema. It got every
  field right (40/40 on both test sets).

So the errors are **not** caused by constrained decoding as an idea. At the start of this
session we thought they came from **how Outlines applies the mask to the model's tokens**.
That turned out to be wrong (see "What we found").

## Why this session matters

The report's main claim was "valid is not the same as correct." The data now says
something more exact: *with Outlines, valid-but-wrong mostly means empty, and a different
mask removes it.* Before we build anything on top of that (search, bigger models), we must
know **why** it happens. If we do not, every later result has an unexplained hole under it.

## The question

When Outlines writes an empty value, what token does it choose, and what token did the
model want?

## What we already know (from 1 item)

For *"Our newest pilot is Sofia Patel from Dallas, who just turned 60."*:

- After `{"name":` the model wanted ` "` (space + quote, probability 0.83), which
  starts a string so that the name can follow.
- Outlines chose ` "",`, which is **one token** that opens the string, closes it,
  and writes the comma. The result is an empty name.
- So the model's best token was **removed by the mask**, and the empty-string token was
  the best one left.

Other researchers call this **token misalignment**: one token covers more than one part of
the grammar (Beurer-Kellner et al., 2024, "DOMINO"). In CSP words: one token assigns a
variable **and** moves on to the next one, so the decoder cannot check the value first.

## What we found (in order)

1. **Probe, raw scores** (`probe_empties.py`, first version). At most empty fields, the
   model's raw top token was ` "`, but Outlines chose ` "",`. We read this as "the mask
   removed ` "`". That reading assumed greedy picks the best legal token *from the raw scores*.
2. **Mask check by hand.** We fed the exact prefix `{"name":` to a fresh Outlines mask. The mask
   **allowed** ` "`, and ` "` was the top legal token. So the mask was not the cause.
3. **Regex check.** The regex Outlines builds from our schema is
   `\{[ ]?"name"[ ]?:[ ]?"(...)*"...`. It allows ` "` at a value start and also allows an
   empty string. Nothing there removes ` "`.
4. **Generation settings.** The model's `generation_config.json` has
   `repetition_penalty: 1.1`. `generate(do_sample=False)` still applies it.
5. **Test, 5 records:** Outlines with penalty 1.1 gave empty fields in 3 records. With 1.0,
   5/5 records were fully correct.
6. **Full rerun, both splits, penalty off:** Outlines 40/40 and 40/40. Prompt only 39/40 and
   40/40 (it was 25/40 and 37/40 with the penalty). The one error left is the report's own
   example, `"job": "newest mechanic"`, from prompt only.
7. **Probe, penalized scores** (second version of `probe_empties.py`): it applies the same
   penalty and checks that the penalized top token is the token Outlines chose.
   Result over all 53 empty fields (28 records, both splits):
   - **31 of 53:** the raw top token was ` "`, and the penalty flipped the top token to the
     empty-string token that Outlines chose.
   - **22 of 53:** the raw scores themselves already preferred the empty token. **19 of these
     22** came after an earlier empty field in the same record. One forced empty value made
     the model expect more empty values: errors cascade, as the report said greedy decoding
     cannot undo an early choice.
   - In **25 of 28 records**, the *first* empty field came from a penalty flip.
   - Caveat: the probe's rerun gave exactly the original output for 21 of 28 records. The other
     7 differ in small ways (the original run went through the Outlines `Generator` call,
     the probe calls `generate` by hand).

### Why the old idea looked right

` "",` really is one token that spans several grammar parts (open quote, close quote, comma),
which is the "bridge token" problem in DOMINO (Beurer-Kellner et al., 2024). It is how the
empty value gets in. But it was not why the model chose it. The penalty made it the best
choice. Bridge tokens make the damage possible; the penalty triggers it.

### What this means

- "Greedy decoding" in Hugging Face is not "argmax of the raw scores" when the model ships a
  repetition penalty. Every decoding setting must be stated in a paper's method section.
- A repetition penalty is reasonable for free text, but harmful for structured output, because
  a schema **requires** the model to repeat structural tokens.
- The report's question 2 ("best or merely valid?") is still open. On these inputs, without the
  penalty, greedy masking was always right. Session 2 needs inputs where it is not.

## Part 2 (Nov 30): how strong is the effect, and did the model know the answer?

**Penalty sweep** (records with all 4 fields right, and empty fields):

| Penalty | Outlines, easy | Outlines, hard | Prompt only, easy | Prompt only, hard |
|---|---|---|---|---|
| 1.0 (off) | 40/40 (0 empty) | 40/40 (0 empty) | 39/40 (0 empty) | 40/40 (0 empty) |
| 1.05 | 38/40 (2 empty) | 38/40 (5 empty) | 32/40 (0 empty) | 40/40 (0 empty) |
| 1.1 (model default) | 22/40 (28 empty) | 30/40 (25 empty) | 25/40 (1 empty) | 37/40 (0 empty) |
| 1.2 | 7/40 (72 empty) | 10/40 (80 empty) | 0/40 (37 empty) | 14/40 (48 empty) |
| 1.3 | 1/40 (111 empty) | 0/40 (110 empty) | 0/40 (77 empty) | 0/40 (102 empty) |

- The effect grows steadily with the penalty. It also hits prompt-only output, so it is not
  about Outlines.
- At high penalty, ages go wrong too: the right digits are in the input, and the penalty
  lowers them. Extraction is copying; a repetition penalty punishes copying.

**Non-empty strings** (`min_length=1`, so `""` is not a legal value):

| Outlines setting | easy: all 4 right | hard: all 4 right |
|---|---|---|
| default penalty 1.1, `""` allowed (the report's setup) | 22/40 (28 empty) | 30/40 (25 empty) |
| default penalty 1.1, strings must be non-empty | 38/40 (0 empty) | 39/40 (0 empty) |
| penalty off, strings must be non-empty | 40/40 (0 empty) | 40/40 (0 empty) |

- With the penalty still on, forbidding `""` recovers almost every record. The model knew the
  right values. The penalty only made the empty token score a little higher, and the empty
  string was a legal value that should not have been in the domain.

### What session 1 adds to the report

- The report's "valid but wrong" outputs were, in this rerun, a side effect of a decoding
  default, not a limit of constrained decoding.
- One sentence for a methods section: *greedy decoding in Hugging Face applies the model's
  `repetition_penalty` from `generation_config.json`; for extraction this must be set to 1.0,
  because the task is to copy from the input.*
- The report's question 2 ("best valid output, or merely a valid one?") is still open, and
  is the subject of session 2.

## The plan (as written at the start of the session)

| Step | What we do | What it tells us |
|---|---|---|
| 1 | Run the token probe on **every** Outlines output that has an empty field (`probe_empties.py`) | Is the 1-item story true for all 53 empty fields, or only some? |
| 2 | Print the regex Outlines builds from our schema and look at its whitespace rule after `":` | **Why** the mask removes ` "` at the start of a value |
| 3 | Rerun Outlines with fixes: (a) strings must be non-empty (`min_length=1`), (b) a fixed whitespace rule, (c) both | Does a small fix inside Outlines close the gap to 40/40? Or do empty strings turn into **wrong** values? |
| 4 | Write the results into the README, citing DOMINO | One clean claim we can defend in an email |

## What each result would mean

- **Most empty fields come from a bridge token like ` "",`, and fix (b) removes them:**
  the failure is about tokens and whitespace, as DOMINO says. Good, simple story.
- **Fix (a) removes empty fields, but the values become wrong:** the mask was hiding a
  deeper problem. The model is pushed off its preferred path and then makes things up.
  This is the "valid but not best" case from the report, and it leads straight into
  session 2 (search).
- **Neither fix helps:** the cause is something else, and step 2 has to find it.

## Why session 2 comes after this

Session 2 asks: when greedy decoding makes a bad early choice, can search (beam, sampling)
fix it? With our own decoder there were no bad choices to fix (100%). Session 2 needs harder
inputs and bigger models to create them. Session 1 first makes sure we understand the
errors we *already* have.

## Checklist

- [x] Session plan written (this file)
- [x] `probe_empties.py`: probe every empty field, write `results/<split>/empty_probe.jsonl`
- [x] Probe results for both splits (raw scores, then penalized scores)
- [x] Outlines regex inspected: it allows ` "` and empty strings; not the cause
- [x] Cause found: default `repetition_penalty: 1.1`
- [x] Rerun with penalty off on both splits (`outlines_norp`, `soft_norp`)
- [x] README corrected
- [x] Fix (a), `min_length=1`, run with the penalty on and off (Nov 30)
- [ ] Dropped: fix (b), fixed whitespace. It targets the wrong cause.
- [x] Penalty sweep 1.0, 1.05, 1.1, 1.2, 1.3 for Outlines and prompt only (Nov 30)
