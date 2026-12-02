"""Session 1, step 1: probe every Outlines output that has an empty field.

For each such record, rerun Outlines (greedy, deterministic, with the model's default
repetition penalty of 1.1, as in the main run) and record at each value position:

* the token Outlines chose,
* the model's top tokens from the raw scores, and
* the model's top tokens after the repetition penalty (what `generate` really used).

Finding (Nov 27): the mask allows ` "` at a value start. The repetition penalty, not the
mask, pushes ` "` below the empty-string token ` "",`. See sessions/session-1.md.

    python probe_empties.py --split easy
    python probe_empties.py --split hard --limit 3    # quick check

Writes results/<split>/empty_probe.jsonl and prints a summary.
"""
import argparse
import json
import os
from collections import Counter

import outlines
import torch
from pydantic import BaseModel
from transformers import RepetitionPenaltyLogitsProcessor

from cdcsp.data import FIELDS, make_dataset
from cdcsp.lm import HFLM
from cdcsp.scoring import PROMPT


class Person(BaseModel):
    name: str
    age: int
    city: str
    job: str


@torch.no_grad()
def probe(lm, om, sentence, topn=4):
    gen = outlines.Generator(om, Person)  # fresh mask state for every record
    lm.set_prompt(PROMPT.format(sentence=sentence))
    ids = lm.tok(lm.prompt, return_tensors="pt", add_special_tokens=False).input_ids
    out = lm.model.generate(ids, max_new_tokens=60, do_sample=False,
                            logits_processor=[gen.logits_processor],
                            pad_token_id=lm.tok.eos_token_id)
    seq = out[0, ids.shape[1]:].tolist()
    seq = [t for t in seq if t not in lm.tok.all_special_ids]
    toks = [lm.tok.decode([t]) for t in seq]
    steps, text = [], ""
    field_order = iter(FIELDS)
    for k, tok in enumerate(toks):
        if text.endswith('":'):  # a value starts at this token
            ctx = torch.tensor([ids[0].tolist() + seq[:k]])
            logits = lm.model(ctx).logits[:, -1].float()
            pen = RepetitionPenaltyLogitsProcessor(1.1)(ctx, logits.clone())

            def top_of(x):
                lp = torch.log_softmax(x[0], -1)
                v, i = torch.topk(lp, topn)
                return [(lm.tok.decode([j]), round(y, 2)) for j, y in zip(i.tolist(), v.tolist())]
            raw, after = top_of(logits), top_of(pen)
            steps.append({"field": next(field_order, "?"), "chosen": tok,
                          "raw_top": raw, "penalized_top": after,
                          "raw_top_is_chosen": raw[0][0] == tok,
                          "penalty_flipped": raw[0][0] != tok and after[0][0] == tok})
        text += tok
    return {"tokens": toks, "text": text, "value_starts": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="easy", choices=["easy", "hard", "stress"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    raw = os.path.join("results", a.split, "raw.jsonl")
    rows = [json.loads(l) for l in open(raw)]
    todo = [r for r in rows if r["method"] == "outlines" and r["score"]["parsed"]
            and any(r["score"]["parsed"].get(f) == "" for f in FIELDS)]
    todo = todo[: a.limit] if a.limit else todo
    lm = HFLM()
    om = outlines.from_transformers(lm.model, lm.tok)
    out_path = os.path.join("results", a.split, "empty_probe.jsonl")
    results = []
    with open(out_path, "w") as fh:
        for r in todo:
            p = probe(lm, om, r["sentence"])
            p.update({"id": r["id"], "sentence": r["sentence"],
                      "same_as_run": p["text"].strip() == r["output"].strip()})
            for s in p["value_starts"]:
                s["empty"] = (r["score"]["parsed"] or {}).get(s["field"]) == ""
            results.append(p)
            fh.write(json.dumps(p) + "\n")
            fh.flush()
            print(f"#{r['id']:02d} " + " | ".join(
                f"{s['field']}: chose {s['chosen']!r} (raw top {s['raw_top'][0][0]!r}, "
                f"after penalty {s['penalized_top'][0][0]!r})"
                for s in p["value_starts"]), flush=True)
    # summary
    empties = [s for p in results for s in p["value_starts"] if s["empty"]]
    print(f"\n{len(results)} records, {len(empties)} empty fields")
    print("token that made the field empty:", Counter(s["chosen"] for s in empties).most_common())
    print("raw scores already preferred the chosen token:",
          sum(s["raw_top_is_chosen"] for s in empties), "of", len(empties))
    print("repetition penalty flipped the top token to the chosen one:",
          sum(s["penalty_flipped"] for s in empties), "of", len(empties))
    print("probe reproduced the original run:", sum(p["same_as_run"] for p in results), "of", len(results))


if __name__ == "__main__":
    main()
