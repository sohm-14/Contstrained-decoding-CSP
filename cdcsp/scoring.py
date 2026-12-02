"""The report's measures: valid, usable-and-correct, all-correct-after-cleanup,
field-level accuracy (after cleanup)."""
import json
import re

from .data import FIELDS

PROMPT = ("Extract the person's information from the sentence below. Return only a JSON "
          "object with these keys: \"name\" (string), \"age\" (integer), \"city\" (string), "
          "\"job\" (string).\n\nSentence: {sentence}")

# Session 2, step 3: a prompt that names the rules behind the common model errors
# (a second person, an old city or job, an age to compute).
PROMPT_MAIN = ("The sentence below is about one main person. Extract that person's information "
               "as it is now: their full name, their current age (compute it if the sentence "
               "only gives it indirectly), the city where they live or work now, and their current "
               "job (just the job, without old jobs or extra words). Ignore any other people, and "
               "ignore past cities and past jobs. Return only a JSON object with these keys: "
               "\"name\" (string), \"age\" (integer), \"city\" (string), \"job\" (string)."
               "\n\nSentence: {sentence}")
PROMPTS = {"base": PROMPT, "main": PROMPT_MAIN}


def schema_ok(obj):
    return (isinstance(obj, dict) and all(k in obj for k in FIELDS)
            and isinstance(obj["age"], int) and not isinstance(obj["age"], bool)
            and all(isinstance(obj[k], str) for k in ("name", "city", "job")))


def parse_strict(out):
    try:
        obj = json.loads(out)
    except Exception:
        return None
    return obj if schema_ok(obj) else None


def parse_clean(out):
    s = re.sub(r"```(?:json)?", "", out)
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    for j in range(start, len(s)):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            try:
                obj = json.loads(s[start:j + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def field_hits(obj, gold):
    if obj is None:
        return {f: False for f in FIELDS}
    return {f: (str(obj.get(f, "")).strip() == str(gold[f])) for f in FIELDS}


def score(out, gold):
    strict = parse_strict(out)
    clean = parse_clean(out)
    hits = field_hits(clean, gold)
    return {
        "valid": strict is not None,
        "usable_correct": strict is not None and all(field_hits(strict, gold).values()),
        "clean_all_correct": all(hits.values()),
        "field_hits": hits,
        "parsed": clean,
    }
