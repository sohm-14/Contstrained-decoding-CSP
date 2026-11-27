"""Constraints on one JSON field value, written as a CSP over tokens.

Each value position is a variable; the token vocabulary is its domain. A field
constraint answers two questions about a partial value (a prefix):

* ``consistent(prefix)``  - plain backtracking check: does the prefix break a rule
  that we can already see? (only syntax: legal characters, digit count)
* ``feasible(prefix)``    - forward checking: does at least one *completion* of the
  prefix still satisfy every rule? If not, the prefix is a dead end.
* ``complete(value)``     - is this a legal final value?

Two levels of constraint:

* ``schema``   - what a JSON schema says (string / integer). This is what Outlines
  enforced in the report.
* ``grounded`` - schema + the value must be a non-empty span of the source
  sentence (for integers: a number that appears in the sentence). This adds
  domain knowledge, like a unary constraint that shrinks each variable's domain.
"""
import re

BAD_CHARS = set('"\\\n\r\t{}')


class StringField:
    kind = "string"

    def __init__(self, source=None):
        self.source = source  # None = schema only; str = grounded in this sentence

    def consistent(self, prefix):
        return not any(c in BAD_CHARS for c in prefix) and len(prefix) <= 60

    def feasible(self, prefix):
        if not self.consistent(prefix):
            return False
        if self.source is None:
            return True
        return prefix in self.source  # some extension (maybe prefix itself) is a span

    def complete(self, value):
        if not self.consistent(value):
            return False
        if self.source is None:
            return True  # the schema allows "" (the report's "city": "" failure)
        return len(value.strip()) > 0 and value in self.source


class IntField:
    kind = "integer"

    def __init__(self, source=None):
        self.numbers = None if source is None else set(re.findall(r"\d+", source))

    def consistent(self, prefix):
        return prefix.isdigit() and len(prefix) <= 3 and not (len(prefix) > 1 and prefix[0] == "0") \
            if prefix else True

    def feasible(self, prefix):
        if not self.consistent(prefix):
            return False
        if self.numbers is None:
            return True
        return any(n.startswith(prefix) for n in self.numbers)

    def complete(self, value):
        if not value or not self.consistent(value):
            return False
        return self.numbers is None or value in self.numbers


def make_fields(sentence, grounded):
    src = sentence if grounded else None
    return {"name": StringField(src), "age": IntField(src),
            "city": StringField(src), "job": StringField(src)}
