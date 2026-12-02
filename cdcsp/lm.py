"""Language-model wrapper. ``ranked(text)`` returns the next-token candidates for
prompt + text, best first, as (token_text, log_prob). Results are cached, so
``cost(text)`` tells how many new forward passes a call needs (0 or 1)."""
import torch

TOP = 3000  # candidates kept per step; masked argmax only needs the first legal one


class HFLM:
    def __init__(self, name="Qwen/Qwen2.5-0.5B-Instruct", threads=None, dtype="float32"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).eval()
        special = set(self.tok.all_special_ids) | set(self.tok.added_tokens_decoder.keys())
        self.vocab = [("" if i in special else self.tok.decode([i]))
                      for i in range(self.model.config.vocab_size)]
        self.prompt = ""
        self.cache = {}

    def set_prompt(self, user_msg):
        msgs = [{"role": "user", "content": user_msg}]
        self.prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        self.cache = {}

    def cost(self, text):
        return 0 if text in self.cache else 1

    @torch.no_grad()
    def _forward(self, text):
        ids = self.tok(self.prompt + text, return_tensors="pt", add_special_tokens=False).input_ids
        logits = self.model(ids).logits[0, -1]
        lp = torch.log_softmax(logits.float(), -1)
        v, i = torch.topk(lp, TOP)
        return list(zip(i.tolist(), v.tolist()))

    def ranked(self, text):
        if text not in self.cache:
            self.cache[text] = self._forward(text)
        for i, lp in self.cache[text]:
            yield self.vocab[i], lp

    @torch.no_grad()
    def generate_free(self, max_new_tokens=80, repetition_penalty=None):
        """repetition_penalty=None keeps the model's default (1.1 for Qwen2.5-Instruct,
        applied by Hugging Face even with greedy decoding). 1.0 turns it off."""
        ids = self.tok(self.prompt, return_tensors="pt", add_special_tokens=False).input_ids
        extra = {} if repetition_penalty is None else {"repetition_penalty": repetition_penalty}
        out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id, **extra)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


    def generate_outlines(self, max_new_tokens=80, repetition_penalty=None, min_length=None):
        """The report's hard condition: Outlines compiles the JSON schema into an
        automaton and masks tokens, but the model writes keys and whitespace itself.
        min_length=1 makes every string field non-empty (regex {1,} in place of *)."""
        import outlines
        from pydantic import BaseModel, Field

        if not hasattr(self, "_outlines"):
            self._outlines = {}
            self._outlines_model = outlines.from_transformers(self.model, self.tok)
        if min_length not in self._outlines:
            s = Field(min_length=min_length) if min_length else Field()

            class Person(BaseModel):
                name: str = s
                age: int
                city: str = s
                job: str = s
            self._outlines[min_length] = outlines.Generator(self._outlines_model, Person)
        extra = {} if repetition_penalty is None else {"repetition_penalty": repetition_penalty}
        return self._outlines[min_length](self.prompt, max_new_tokens=max_new_tokens,
                                          do_sample=False, **extra)


class FakeLM:
    """Tiny scripted LM for tests. ``preference`` is a list of token strings (same
    order at every step) or a function text -> list."""

    def __init__(self, preference, free_output=""):
        self.preference = preference
        self.free_output = free_output
        self.cache = set()

    def set_prompt(self, _):
        self.cache = set()

    def cost(self, text):
        return 0 if text in self.cache else 1

    def ranked(self, text):
        self.cache.add(text)
        pref = self.preference(text) if callable(self.preference) else self.preference
        for k, t in enumerate(pref):
            yield t, -0.1 * (k + 1)

    def generate_free(self, max_new_tokens=80, repetition_penalty=None):
        return self.free_output
