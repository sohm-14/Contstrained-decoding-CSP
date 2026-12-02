"""Five ways to get a JSON record out of a language model.

    soft        prompt only, free greedy generation        (generate-and-test)
    fc_schema   greedy + mask from the JSON schema          (the report's hard condition)
    bt_grounded greedy + schema mask; grounding checked only
                when a value is finished, then chronological
                backtracking                                (backtracking, no lookahead)
    fc_grounded greedy + mask that forward-checks grounding (forward checking)
    beam_grounded forward-checked mask + best-first beam
                search per field                            (forward checking + search)

The JSON keys and punctuation are forced. The model only chooses the value tokens.
"""
import json
import re
import time

from .constraints import StringField, make_fields
from .data import FIELDS

MAX_VALUE_STEPS = 24
BT_K = 8            # candidates tried per node in backtracking
BT_BUDGET = 60      # LM calls per field before backtracking gives up
BEAM = 4


def layout():
    """Forced text before each field value, and the text that closes the record."""
    pre = {}
    for i, f in enumerate(FIELDS):
        lead = "{" if i == 0 else ", "
        pre[f] = f'{lead}"{f}": ' + ('"' if f != "age" else "")
    return pre, "}"


class Stats:
    def __init__(self):
        self.lm_calls = 0
        self.dead_ends = 0
        self.backtracks = 0
        self.gave_up = 0


# ---------------------------------------------------------------- token moves

def moves(lm, text, value, field, closer, mode, limit=None):
    """Yield allowed (token_text, logprob, new_value, closed, used_closer) in model order.

    mode 'fc' : a token is allowed only if the new prefix is still *feasible*
                (some completion satisfies every constraint), and a closing
                token only if the value is *complete*.
    mode 'bt' : a token is allowed if the new prefix is *consistent* (syntax only);
                a closing token is allowed on syntax only; grounding is checked
                by the caller after the value closes.
    """
    is_str = isinstance(field, StringField)
    n = 0
    for tok_text, lp in lm.ranked(text):
        if limit is not None and n >= limit:
            return
        if not tok_text:
            continue
        if is_str:
            q = tok_text.find('"')
            if q == -1:
                body, rest = tok_text, None
            else:
                body, rest = tok_text[:q], tok_text[q:]
        else:
            j = 0
            while j < len(tok_text) and tok_text[j].isdigit():
                j += 1
            body, rest = tok_text[:j], (tok_text[j:] or None)
        new = value + body
        if rest is None:  # continue the value
            ok = field.feasible(new) if mode == "fc" else field.consistent(new)
            if ok:
                n += 1
                yield tok_text, lp, new, False, ""
        else:  # this token closes the value
            if not closer.startswith(rest):
                continue
            if mode == "fc":
                ok = field.complete(new)
            else:
                ok = field.consistent(new) and (new != "" or is_str)
            if ok:
                n += 1
                yield tok_text, lp, new, True, rest


def finish(text, closer, used):
    return text + closer[len(used):]


# ---------------------------------------------------------------- per-field search

def greedy_field(lm, text, field, closer, stats):
    value = ""
    for _ in range(MAX_VALUE_STEPS):
        stats.lm_calls += lm.cost(text)
        m = next(moves(lm, text, value, field, closer, "fc"), None)
        if m is None:  # cannot happen with a feasible start; kept as a guard
            stats.dead_ends += 1
            break
        tok, _, value, closed, used = m
        if closed:
            return finish(text + tok, closer, used), value
        text += tok
    stats.gave_up += 1
    return text + closer, value


def backtrack_field(lm, text, field, closer, stats):
    budget = [BT_BUDGET]

    def dfs(text, value, depth):
        if depth >= MAX_VALUE_STEPS or budget[0] <= 0:
            return None
        c = lm.cost(text)
        stats.lm_calls += c
        budget[0] -= c
        for tok, _, new, closed, used in moves(lm, text, value, field, closer, "bt", limit=BT_K):
            if closed:
                if field.complete(new):          # constraint checked only now
                    return finish(text + tok, closer, used), new
                stats.dead_ends += 1             # full assignment broke a rule
                continue
            r = dfs(text + tok, new, depth + 1)
            if r is not None:
                return r
            if budget[0] <= 0:
                return None
        stats.backtracks += 1
        return None

    r = dfs(text, "", 0)
    if r is None:
        stats.gave_up += 1
        return greedy_field_schema(lm, text, field, closer, stats)
    return r


def greedy_field_schema(lm, text, field, closer, stats):
    """Fallback when backtracking runs out of budget: plain schema greedy."""
    loose = type(field)(None)
    return greedy_field(lm, text, loose, closer, stats)


def beam_field(lm, text, field, closer, stats, width=BEAM):
    beams = [(0.0, text, "")]        # (log-prob, text, value)
    done = []
    for _ in range(MAX_VALUE_STEPS):
        cand = []
        for score, t, v in beams:
            stats.lm_calls += lm.cost(t)
            for tok, lp, new, closed, used in moves(lm, t, v, field, closer, "fc", limit=width):
                if closed:
                    done.append((score + lp, finish(t + tok, closer, used), new))
                else:
                    cand.append((score + lp, t + tok, new))
        cand.sort(key=lambda x: -x[0])
        beams = cand[:width]
        best_done = max((d[0] for d in done), default=float("-inf"))
        # log-probs only go down, so no open beam can beat a finished one that is better
        if not beams or best_done >= beams[0][0]:
            break
    if not done:
        stats.gave_up += 1
        return greedy_field(lm, text, field, closer, stats)
    _, t, v = max(done, key=lambda d: d[0])
    return t, v


# ---------------------------------------------------------------- full records

def record_beam(lm, sentence, fields, width, stats):
    """Whole-record beam: one beam over all four fields together, so a value is chosen by
    the probability of the full record, not only of its own field. Keeps `width` partial
    records; stops when the best finished record beats every open one."""
    pre, end = layout()
    closers = []
    for i, f in enumerate(FIELDS):
        nxt = pre[FIELDS[i + 1]] if i + 1 < len(FIELDS) else end
        closers.append(('"' if f != "age" else "") + nxt)
    beams = [(0.0, pre[FIELDS[0]], 0, "")]          # (log-prob, text, field index, value)
    done = []
    for _ in range(MAX_VALUE_STEPS * len(FIELDS)):
        cand = []
        for score, t, k, v in beams:
            stats.lm_calls += lm.cost(t)
            f = FIELDS[k]
            for tok, lp, new, closed, used in moves(lm, t, v, fields[f], closers[k], "fc", limit=width):
                if not closed:
                    cand.append((score + lp, t + tok, k, new))
                elif k + 1 == len(FIELDS):
                    done.append((score + lp, finish(t + tok, closers[k], used)))
                else:
                    cand.append((score + lp, finish(t + tok, closers[k], used), k + 1, ""))
        cand.sort(key=lambda x: -x[0])
        beams = cand[:width]
        best_done = max((d[0] for d in done), default=float("-inf"))
        if not beams or best_done >= beams[0][0]:
            break
    if not done:
        stats.gave_up += 1
        return None
    return max(done, key=lambda d: d[0])[1]


BEAM_METHOD = re.compile(r"^(r?)beam(\d*)_grounded$")


def constrained(lm, sentence, method):
    """Methods: fc_schema, fc_grounded, bt_grounded, beam_grounded (width 4, per field),
    beam8_grounded / beam16_grounded (wider per-field beam), rbeam4_grounded /
    rbeam8_grounded (whole-record beam)."""
    m = BEAM_METHOD.match(method)
    if m and m.group(1):                             # whole-record beam
        stats = Stats()
        out = record_beam(lm, sentence, make_fields(sentence, True), int(m.group(2) or BEAM), stats)
        if out is not None:
            return out, stats
        return constrained(lm, sentence, "fc_grounded")
    if m:                                            # per-field beam, any width
        width = int(m.group(2) or BEAM)
        method = "beam_grounded"
    grounded = method != "fc_schema"
    fields = make_fields(sentence, grounded)
    search = {"fc_schema": greedy_field, "fc_grounded": greedy_field,
              "bt_grounded": backtrack_field,
              "beam_grounded": (lambda *a: beam_field(*a, width=width)) if m else beam_field}[method]
    if method == "bt_grounded":
        fields = make_fields(sentence, True)
    pre, end = layout()
    stats = Stats()
    text = ""
    for i, f in enumerate(FIELDS):
        text += pre[f] if i == 0 else ""
        nxt = pre[FIELDS[i + 1]] if i + 1 < len(FIELDS) else end
        closer = ('"' if f != "age" else "") + nxt
        text, _ = search(lm, text, fields[f], closer, stats)
    return text, stats


def parse_free_method(method):
    """Methods that go through Hugging Face `generate` (prompt only, or Outlines).

    soft / outlines          model's default repetition penalty (1.1 for Qwen2.5-Instruct)
    soft_norp / outlines_norp  penalty off (1.0)
    soft@1.2 / outlines@1.2    penalty set to the given value
    outlinesmin1[@x]         Outlines with non-empty strings (min_length=1)

    Returns (base, repetition_penalty or None for the default, min_length) or None.
    """
    name, _, rp = method.partition("@")
    if name.endswith("_norp"):
        name, rp = name[:-5], "1.0"
    if name not in ("soft", "outlines", "outlinesmin1"):
        return None
    base = "soft" if name == "soft" else "outlines"
    return base, (float(rp) if rp else None), (1 if name == "outlinesmin1" else None)


def run(lm, item, method, prompt):
    lm.set_prompt(prompt)
    t0 = time.time()
    free = parse_free_method(method)
    if free is not None:
        base, rp, min_len = free
        stats = Stats()
        if base == "soft":
            out = lm.generate_free(max_new_tokens=80, repetition_penalty=rp)
        else:
            out = lm.generate_outlines(max_new_tokens=80, repetition_penalty=rp, min_length=min_len)
        stats.lm_calls = None
    else:
        out, stats = constrained(lm, item["sentence"], method)
    return {"id": item["id"], "method": method, "output": out,
            "seconds": round(time.time() - t0, 2),
            "lm_calls": stats.lm_calls, "dead_ends": stats.dead_ends,
            "backtracks": stats.backtracks, "gave_up": stats.gave_up}


def check_json(out):
    try:
        json.loads(out)
        return True
    except Exception:
        return False
