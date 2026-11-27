"""Model-free tests of the CSP behaviour. Run: python -m pytest -q"""
from cdcsp.constraints import IntField, StringField
from cdcsp.decoders import Stats, backtrack_field, beam_field, greedy_field
from cdcsp.lm import FakeLM
from cdcsp.scoring import score

SRC = "We met in Boston today."
CLOSER = '"}'


def script(text):
    """An LM that likes 'Bo' + 'sx' (not in the sentence) more than 'Bo' + 'ston'."""
    if text.endswith("Bosx"):
        return ['"}']
    if text.endswith("Boston"):
        return ['"}']
    if text.endswith("Bo"):
        return ["sx", "ston", '"}']
    return ["Bo", '"}']


def test_schema_allows_empty_string_but_grounding_does_not():
    assert StringField(None).complete("")          # why the report saw "city": ""
    assert not StringField(SRC).complete("")
    assert StringField(SRC).complete("Boston")


def test_forward_checking_prunes_dead_prefix():
    f = StringField(SRC)
    assert f.consistent("Bosx")                    # plain check: nothing wrong yet
    assert not f.feasible("Bosx")                  # lookahead: no completion exists


def test_int_forward_checking():
    f = IntField("Zara Weber, 45, from Boston")
    assert f.feasible("4") and not f.feasible("5") and f.complete("45")
    assert not f.complete("4")


def test_backtracking_hits_dead_end_forward_checking_does_not():
    bt, fc = Stats(), Stats()
    t_bt, v_bt = backtrack_field(FakeLM(script), '"', StringField(SRC), CLOSER, bt)
    t_fc, v_fc = greedy_field(FakeLM(script), '"', StringField(SRC), CLOSER, fc)
    assert v_bt == v_fc == "Boston"
    assert bt.dead_ends == 1 and bt.backtracks == 1
    assert fc.dead_ends == 0 and fc.backtracks == 0
    assert bt.lm_calls > fc.lm_calls               # the dead end cost extra model calls


def test_greedy_commits_beam_recovers():
    """Greedy takes the best first token and cannot undo it; beam compares full values."""
    def lm(text):
        if text.endswith('"'):
            return ["newest", "mechanic"]           # "newest" is the best first token...
        if text.endswith("newest"):
            return [" mechanic", '"}']
        return ['"}']
    src = "Our newest mechanic is Zara."
    g, b = Stats(), Stats()

    class Peaky(FakeLM):                            # ...but the whole value scores lower
        def ranked(self, text):
            self.cache.add(text)
            if text.endswith('"') and not text.endswith('"}'):
                yield "newest", -0.5
                yield "mechanic", -0.9
            elif text.endswith("newest"):
                yield " mechanic", -2.0
                yield '"}', -2.5
            else:
                yield '"}', -0.05

    _, vg = greedy_field(Peaky(lm), '"', StringField(src), CLOSER, g)
    _, vb = beam_field(Peaky(lm), '"', StringField(src), CLOSER, b)
    assert vg == "newest mechanic"
    assert vb == "mechanic"


def test_cleanup_scoring():
    out = '```json\n{"name": "Zara Weber", "age": 45, "city": "Boston", "job": "mechanic"}\n```'
    s = score(out, {"name": "Zara Weber", "age": 45, "city": "Boston", "job": "mechanic"})
    assert not s["valid"] and s["clean_all_correct"]
