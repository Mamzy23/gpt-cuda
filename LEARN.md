# LEARN.md: study guide

## 1. Tokenizer (`model/tokenizer.py`, BPE via tiktoken)

**What it does.** Turns text into a list of integer ids and back. `encode("Hello, world.")` gives `[15496, 11, 995, 13]`: the tokens `Hello`, `,`, ` world` (the leading space is part of the token), `.`. `decode` reverses it exactly.

**Why it is designed this way.** We wrap tiktoken's `gpt2` encoding in a tiny class so the rest of the project depends on one small interface. We use the real GPT-2 BPE vocabulary (50,257 ids) because we will load OpenAI's pretrained weights later, and those weights only make sense with the exact same token ids.

**How BPE differs from the simple tokenizer (`model/simple_tokenizer.py`).**

| | Simple regex tokenizer | GPT-2 BPE |
|---|---|---|
| Unit | Whole words and punctuation, cut by a regex | Sub-word pieces learned from data |
| Vocabulary | Built from the training text, so it depends on that text | Fixed (50,257), learned once from a huge corpus |
| Unseen word | No id, so you need a `<\|unk\|>` token and the information is lost | Split into smaller known pieces, down to single bytes. Never fails |
| Whitespace | Thrown away | Kept. A leading space is part of the token (`" world"` vs `"world"`) |
| Round trip | Lossy (spacing is gone) | Lossless for any string |

The idea of BPE: start with the 256 possible bytes as the alphabet. Repeatedly find the pair of neighbouring tokens that occurs most often in the training corpus and merge it into one new token. After about 50,000 merges, common words are single tokens (`" the"`), rarer words are a few pieces (`"Floop"+"zor"+...`), and nothing is ever out of vocabulary because the byte tokens are always there. GPT-2's 50,257 = 256 bytes + 50,000 merges + 1 special token (`<|endoftext|>`, id 50256).

**Shapes.** `encode`: `str -> list[int]` of length L (varies with the text). No tensors yet.

**Questions you should be able to answer.**
1. Why can BPE encode any string, including ones in a language it never saw, while the simple tokenizer cannot?
2. Why does `" world"` (with a space) have a different id from `"world"`, and why is that useful?
3. Why does tiktoken refuse `<|endoftext|>` in the input by default, and why do we explicitly allow it?

**Break it on purpose.** In `encode`, remove `allowed_special={END_OF_TEXT}` and run `tok.encode("a<|endoftext|>b")`. Read the error and explain why tiktoken raises it. Then try a text of only `"🙂"` and print `len(ids)`: one character, several tokens. Why?
