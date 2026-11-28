# Session 1: why does Outlines write empty strings?

Status: **started Nov 27, 2026.** See the checklist at the end.

## Where we are (the short version)

- Our 442 report used Outlines to force valid JSON. Every output was valid, but many fields
  were wrong. The report said: "the mask enforces syntax, not truth."
- In this repo we reran that setup. 53 of the 57 wrong fields were **empty strings**,
  for example `"city": ""`.
- Our own decoder used the same model, the same prompt and the same schema. It got every
  field right (40/40 on both test sets).

So the errors are **not** caused by constrained decoding as an idea. They are caused by
**how Outlines applies the mask to the model's tokens.** We do not yet know the exact cause.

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

## The plan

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
- [ ] Probe results for both splits, summarized in a table
- [ ] Outlines regex inspected, whitespace rule written down
- [ ] Fix runs (a), (b), (a+b) on both splits
- [ ] README updated
