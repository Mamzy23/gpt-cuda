"""GPT-2 byte-pair-encoding (BPE) tokenizer.

A thin wrapper around tiktoken's "gpt2" encoding. We wrap it (instead of calling
tiktoken directly everywhere) so the rest of the project depends on one small,
explicit interface: text <-> list[int].

For the hand-built word/punctuation version used to learn the idea first,
see simple_tokenizer.py.
"""

import tiktoken

# The special token GPT-2 uses to mark "a new document starts here".
END_OF_TEXT = "<|endoftext|>"


class Tokenizer:
    def __init__(self) -> None:
        self._enc = tiktoken.get_encoding("gpt2")
        # Look the id up instead of hard-coding 50256, so a typo can't hide.
        self.eot_id: int = self._enc.encode(END_OF_TEXT, allowed_special={END_OF_TEXT})[0]
        self.vocab_size: int = self._enc.n_vocab  # 50257 for GPT-2

    def encode(self, text: str) -> list[int]:
        # tiktoken refuses special tokens in the input by default (a safety
        # feature: user text must not be able to inject control tokens).
        # We allow ONLY <|endoftext|>, which our own data pipeline inserts
        # between documents.
        return self._enc.encode(text, allowed_special={END_OF_TEXT})

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)
