"""Run every decoding method on the synthetic extraction set and write results/.

    python run_experiment.py                 # all 5 methods, 40 items, easy split
    python run_experiment.py --split hard    # sentences with distractors
    python run_experiment.py --n 5 --methods fc_schema fc_grounded
"""
import argparse
import json
import os
import time

from cdcsp.data import FIELDS, make_dataset
from cdcsp.decoders import run
from cdcsp.lm import HFLM
from cdcsp.scoring import PROMPTS, score

METHODS = ["soft", "soft_norp", "outlines", "outlines_norp", "fc_schema", "bt_grounded", "fc_grounded", "beam_grounded"]
LABELS = {
    "soft": "Prompt only, default rep. penalty 1.1",
    "soft_norp": "Prompt only, no rep. penalty",
    "outlines": "Outlines, default rep. penalty 1.1 (report's setup)",
    "outlines_norp": "Outlines, no rep. penalty",
    "fc_schema": "Schema mask, forced keys (this repo)",
    "bt_grounded": "Grounded, backtracking (no lookahead)",
    "fc_grounded": "Grounded, forward checking",
    "beam_grounded": "Grounded, forward checking + beam",
}


def summarize(rows, methods):
    out = {}
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        n = len(rs)
        fh = sum(sum(r["score"]["field_hits"].values()) for r in rs)
        calls = [r["lm_calls"] for r in rs if r["lm_calls"] is not None]
        out[m] = {
            "n": n,
            "valid": sum(r["score"]["valid"] for r in rs),
            "usable_correct": sum(r["score"]["usable_correct"] for r in rs),
            "clean_all_correct": sum(r["score"]["clean_all_correct"] for r in rs),
            "field_acc": round(100 * fh / (4 * n), 1),
            "per_field": {f: sum(r["score"]["field_hits"][f] for r in rs) for f in FIELDS},
            "sec_per_output": round(sum(r["seconds"] for r in rs) / n, 2),
            "lm_calls_per_output": round(sum(calls) / len(calls), 1) if calls else None,
            "dead_ends": sum(r["dead_ends"] for r in rs),
            "backtracks": sum(r["backtracks"] for r in rs),
            "gave_up": sum(r["gave_up"] for r in rs),
        }
    return out


def table(summary):
    ms = list(summary)
    pct = lambda k, m: f"{100*summary[m][k]/summary[m]['n']:.0f}% ({summary[m][k]}/{summary[m]['n']})"
    lines = ["| Measure | " + " | ".join(LABELS[m] for m in ms) + " |",
             "|---|" + "---|" * len(ms)]
    rows = [("Valid output", lambda m: pct("valid", m)),
            ("Usable and correct", lambda m: pct("usable_correct", m)),
            ("All fields correct after cleanup", lambda m: pct("clean_all_correct", m)),
            ("Field-level accuracy", lambda m: f"{summary[m]['field_acc']}%")]
    rows += [(f"  {f} correct", (lambda f: lambda m: f"{summary[m]['per_field'][f]}/{summary[m]['n']}")(f))
             for f in FIELDS]
    rows += [("LM forward passes per output", lambda m: str(summary[m]["lm_calls_per_output"] or "n/a (not counted)")),
             ("Dead ends hit", lambda m: str(summary[m]["dead_ends"])),
             ("Backtracks", lambda m: str(summary[m]["backtracks"])),
             ("Seconds per output (CPU)", lambda m: str(summary[m]["sec_per_output"]))]
    for name, fn in rows:
        lines.append(f"| {name} | " + " | ".join(fn(m) for m in ms) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompt", default="base", choices=["base", "main"],
                    help="base = the report's prompt; main = names the main person, current city/job (session 2, step 3)")
    ap.add_argument("--dtype", default="float32", help="float32, or bfloat16 to halve memory")
    ap.add_argument("--split", choices=["easy", "hard", "stress", "trap5"], default="easy")
    ap.add_argument("--out", default=None, help="default: results/<split>")
    ap.add_argument("--ids", default=None, help="comma-separated item ids to run (default: all)")
    ap.add_argument("--summarize-only", action="store_true",
                    help="rebuild summary.md / summary.json from raw.jsonl, no model")
    a = ap.parse_args()
    a.out = a.out or os.path.join("results", a.split)
    os.makedirs(a.out, exist_ok=True)
    data = make_dataset(a.n, split=a.split)
    if a.ids:
        keep = {int(x) for x in a.ids.split(",")}
        data = [d for d in data if d["id"] in keep]
    lm = None if a.summarize_only else HFLM(a.model, dtype=a.dtype)
    raw = os.path.join(a.out, "raw.jsonl")
    done = set()
    rows = []
    if os.path.exists(raw):
        for line in open(raw):
            r = json.loads(line)
            if (r["method"], r["id"]) not in done:
                done.add((r["method"], r["id"]))
                rows.append(r)
    if a.summarize_only:
        a.methods = []
    with open(raw, "a") as fh:
        for m in a.methods:
            for item in data:
                if (m, item["id"]) in done:
                    continue
                r = run(lm, item, m, PROMPTS[a.prompt].format(sentence=item["sentence"]))
                r["sentence"], r["gold"] = item["sentence"], item["gold"]
                r["score"] = score(r["output"], item["gold"])
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"[{time.strftime('%H:%M:%S')}] {m:14s} #{item['id']:02d} "
                      f"valid={r['score']['valid']!s:5} ok={r['score']['clean_all_correct']!s:5} "
                      f"{r['seconds']}s  {r['output'][:90]!r}", flush=True)
    s = summarize(rows, [m for m in METHODS if any(r["method"] == m for r in rows)])
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    open(os.path.join(a.out, "summary.md"), "w").write(
        f"Model: {a.model} ({a.dtype}), greedy, {a.n} items, split={a.split}, CPU.\n\n" + table(s) + "\n")
    print(table(s))


if __name__ == "__main__":
    main()
