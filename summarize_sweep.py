"""Session 1: repetition-penalty sweep table, built from results/<split>/raw.jsonl.

    python summarize_sweep.py        # writes results/penalty_sweep.md

Rows come from the methods soft / outlines (default penalty 1.1), *_norp (1.0),
soft@x / outlines@x, and outlinesmin1[@x] (Outlines with non-empty strings).
"""
import json
import os
from collections import Counter, defaultdict

from cdcsp.data import FIELDS
from cdcsp.decoders import parse_free_method

DEFAULT_RP = 1.1  # Qwen2.5-Instruct generation_config.json


def load(split):
    rows = {}
    for line in open(os.path.join("results", split, "raw.jsonl")):
        r = json.loads(line)
        rows[(r["method"], r["id"])] = r  # last one wins if a row was rerun
    return list(rows.values())


def key(method):
    p = parse_free_method(method)
    if p is None:
        return None
    base, rp, min_len = p
    name = "outlines (non-empty strings)" if min_len else ("prompt only" if base == "soft" else "outlines")
    return name, rp if rp is not None else DEFAULT_RP


def stats(rs):
    n = len(rs)
    allc = sum(r["score"]["clean_all_correct"] for r in rs)
    fields = sum(sum(r["score"]["field_hits"].values()) for r in rs)
    empty = sum(1 for r in rs for f in FIELDS if (r["score"]["parsed"] or {}).get(f) == "")
    valid = sum(r["score"]["valid"] for r in rs)
    return {"n": n, "all": allc, "field_acc": 100 * fields / (4 * n), "empty": empty, "valid": valid}


def wrong_values(rs):
    out = Counter()
    for r in rs:
        p = r["score"]["parsed"] or {}
        for f in FIELDS:
            if not r["score"]["field_hits"][f]:
                out[(f, str(p.get(f)), str(r["gold"][f]))] += 1
    return out


def fmt(rp):
    s = f"{rp:.2f}"
    return s[:-1] if s.endswith("0") else s


def main():
    lines = ["# Repetition-penalty sweep (session 1)", "",
             "Qwen2.5-0.5B-Instruct, greedy, 40 items per split. The model's default penalty is 1.1.",
             "\"All 4 right\" is after cleanup (code fences removed). \"Empty\" = fields equal to \"\".", ""]
    for split in ("easy", "hard"):
        groups = defaultdict(list)
        for r in load(split):
            k = key(r["method"])
            if k:
                groups[k].append(r)
        rps = sorted({rp for _, rp in groups})
        names = ["prompt only", "outlines", "outlines (non-empty strings)"]
        lines += [f"## {split} split", "",
                  "| Penalty | " + " | ".join(f"{n}: all 4 right | {n}: empty" for n in names) + " |",
                  "|---|" + "---|---|" * len(names)]
        for rp in rps:
            cells = []
            for n in names:
                rs = groups.get((n, rp))
                if rs:
                    s = stats(rs)
                    cells += [f"{s['all']}/{s['n']}", str(s["empty"])]
                else:
                    cells += ["", ""]
            lines.append(f"| {fmt(rp)}{' (default)' if rp == DEFAULT_RP else ''} | " + " | ".join(cells) + " |")
        lines.append("")
        for rp in rps:
            rs = groups.get(("outlines (non-empty strings)", rp))
            if rs:
                wv = wrong_values(rs)
                lines.append(f"Wrong fields, Outlines with non-empty strings, penalty {fmt(rp)}: "
                             + (", ".join(f"`{f}`: \"{got}\" for \"{gold}\" ({c}x)"
                                          for (f, got, gold), c in wv.most_common(8)) or "none"))
                lines.append("")
    out = "\n".join(lines)
    open(os.path.join("results", "penalty_sweep.md"), "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
