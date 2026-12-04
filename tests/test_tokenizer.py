import pytest
import tiktoken

from model.tokenizer import END_OF_TEXT, Tokenizer


@pytest.fixture(scope="module")
def tok():
    return Tokenizer()


def test_known_ids(tok):
    # Hand-checkable GPT-2 ids: "Hello" "," " world" "." (note the leading
    # space is part of the " world" token).
    assert tok.encode("Hello, world.") == [15496, 11, 995, 13]


def test_vocab_and_eot(tok):
    assert tok.vocab_size == 50257
    assert tok.eot_id == 50256


@pytest.mark.parametrize(
    "text",
    [
        "Hello, world.",
        "  leading and   multiple   spaces\n\nand newlines\t",
        "Unicode: café, naïve, 日本語, emoji 🙂",
        "",
    ],
)
def test_roundtrip_is_lossless(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_matches_raw_tiktoken(tok):
    text = "Some pretty arbitrary text, with punctuation -- and numbers 12345."
    assert tok.encode(text) == tiktoken.get_encoding("gpt2").encode(text)


def test_endoftext_is_single_token(tok):
    ids = tok.encode(f"a{END_OF_TEXT}b")
    assert ids.count(tok.eot_id) == 1
    assert tok.decode(ids) == f"a{END_OF_TEXT}b"


def test_unknown_word_is_split_not_rejected(tok):
    # The simple tokenizer would fail on this; BPE falls back to sub-words/bytes.
    word = "Floopzorbulation"
    ids = tok.encode(word)
    assert len(ids) > 1
    assert tok.decode(ids) == word
