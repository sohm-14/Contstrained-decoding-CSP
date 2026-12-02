"""Session 2: is a wrong greedy record a search error or a model error?

For every record a method got wrong, score two texts under the model (raw scores,
no repetition penalty), in this repo's forced JSON layout:

    gold   = {"name": "<gold>", "age": <gold>, "city": "<gold>", "job": "<gold>"}
    output = the same layout filled with the method's (parsed) values

search error : log P(gold) > log P(output)  -> the model prefers the correct record;
               the decoder did not find it, so better search could fix it.
model error  : log P(gold) <= log P(output) -> the model prefers the wrong record;
               no search can fix it.

    python search_vs_model_error.py --split stress --method fc_schema

Writes results/<split>/errors_<method>.jsonl and prints a summary.
Note: each text is scored with its standard tokenization, which can differ from the
token path a decoder took. The comparison is between two full records, so this is the
usual way to measure search errors (Stahlberg & Byrne, 2019).
"""
import argparse
import json
import os

import torch

from cdcsp.data import FIELDS
from cdcsp.lm import HFLM
from cdcsp.scoring import PROMPTS


def layout(values):
    return ('{"name": "%s", "age": %s, "city": "%s", "job": "%s"}'
            % (values["name"], values["age"], values["city"], values["job"]))


@torch.no_grad()
def logprob(lm, text):
    """Sum of log-probabilities of `text` after the chat prompt (teacher forcing)."""
    p_ids = lm.tok(lm.prompt, add_special_tokens=False).input_ids
    t_ids = lm.tok(lm.prompt + text, add_special_tokens=False).input_ids
    assert t_ids[:len(p_ids)] == p_ids, "prompt tokens changed at the boundary"
    ids = torch.tensor([t_ids])
    lp = torch.log_softmax(lm.model(ids).logits[0, :-1].float(), -1)
    tgt = ids[0, 1:]
    tok_lp = lp[torch.arange(len(tgt)), tgt]
    return tok_lp[len(p_ids) - 1:].sum().item()


def classify(lm, row, prompt="base"):
    lm.set_prompt(PROMPTS[prompt].format(sentence=row["sentence"]))
    parsed = row["score"]["parsed"] or {}
    filled = {f: parsed.get(f, "") for f in FIELDS}
    gold_lp = logprob(lm, layout(row["gold"]))
    out_lp = logprob(lm, layout(filled))
    wrong = [f for f in FIELDS if not row["score"]["field_hits"][f]]
    return {"id": row["id"], "method": row["method"], "sentence": row["sentence"],
            "wrong_fields": wrong, "output": filled, "gold": row["gold"],
            "logp_gold": round(gold_lp, 3), "logp_output": round(out_lp, 3),
            "kind": "search error" if gold_lp > out_lp else "model error"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="stress")
    ap.add_argument("--method", default="fc_schema")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompt", default="base", choices=["base", "main"],
                    help="base = the report's prompt; main = names the main person, current city/job (session 2, step 3)")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--results", default=None, help="folder with raw.jsonl (default results/<split>)")
    a = ap.parse_args()
    folder = a.results or os.path.join("results", a.split)
    rows = {}
    for line in open(os.path.join(folder, "raw.jsonl")):
        r = json.loads(line)
        if r["method"] == a.method:
            rows[r["id"]] = r
    wrong = [r for r in rows.values() if not r["score"]["clean_all_correct"]]
    lm = HFLM(a.model, dtype=a.dtype)
    out = [classify(lm, r, a.prompt) for r in sorted(wrong, key=lambda r: r["id"])]
    path = os.path.join(folder, f"errors_{a.method}.jsonl")
    with open(path, "w") as fh:
        for o in out:
            fh.write(json.dumps(o) + "\n")
    n_search = sum(o["kind"] == "search error" for o in out)
    print(f"{a.method} on {a.split}: {len(wrong)} wrong of {len(rows)}; "
          f"search errors {n_search}, model errors {len(out) - n_search}")
    for o in out:
        print(f"  #{o['id']:02d} {o['kind']:12s} gold {o['logp_gold']:8.2f}  output {o['logp_output']:8.2f}  "
              "wrong: " + ", ".join(f"{f}={o['output'][f]!r}" for f in o["wrong_fields"]))


if __name__ == "__main__":
    main()
