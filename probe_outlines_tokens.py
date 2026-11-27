"""Print the token sequence Outlines produces for one item, next to the model's own
top choices at each value position. This is next step 1 in the README.

    python probe_outlines_tokens.py --id 0 --split easy
"""
import argparse

import outlines
import torch
from pydantic import BaseModel

from cdcsp.data import make_dataset
from cdcsp.lm import HFLM
from cdcsp.scoring import PROMPT


class Person(BaseModel):
    name: str
    age: int
    city: str
    job: str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--split", default="easy")
    a = ap.parse_args()
    item = make_dataset(40, split=a.split)[a.id]
    lm = HFLM()
    lm.set_prompt(PROMPT.format(sentence=item["sentence"]))
    gen = outlines.Generator(outlines.from_transformers(lm.model, lm.tok), Person)
    ids = lm.tok(lm.prompt, return_tensors="pt", add_special_tokens=False).input_ids
    with torch.no_grad():
        out = lm.model.generate(ids, max_new_tokens=60, do_sample=False,
                                logits_processor=[gen.logits_processor],
                                pad_token_id=lm.tok.eos_token_id)
    seq = [lm.tok.decode([t]) for t in out[0, ids.shape[1]:].tolist()]
    print("sentence:", item["sentence"])
    print("outlines tokens:", seq)
    text = ""
    for tok in seq:
        if text.endswith('":'):  # a value starts here: what did the model itself prefer?
            top = [(t, round(lp, 2)) for t, lp in list(lm.ranked(text))[:4]]
            print(f"  after {text[-10:]!r}: outlines chose {tok!r}; model's top-4: {top}")
        text += tok


if __name__ == "__main__":
    main()
