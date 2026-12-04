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

**Break it on purpose.** In `encode`, remove `allowed_special={END_OF_TEXT}` and run `tok.encode("a<|endoftext|>b")`. Read the error and explain why tiktoken raises it. Then try a text of only `"🙂"` and print `len(ids)`: one character, more than one token (I checked: 2 ids). Why?

## 2. Sliding-window dataloader (`model/dataloader.py`)

**What it does.** Turns one long list of token ids into training pairs `(x, y)`. `x` is a window of `max_length` ids and `y` is the same window shifted one token to the right, so `y[t]` is the token that follows `x[t]`. `stride` is how far the window moves between samples. `create_dataloader` tokenizes text and batches the pairs.

**Why it is designed this way.**
- Predicting the next token at *every* position gives `max_length` training signals from one window, not just one.
- The whole corpus is stored once as a single `int64` tensor, and each sample is a slice (a view). Overlapping windows (`stride < max_length`) cost no extra memory.
- `int64` because `nn.Embedding` and `cross_entropy` need `Long` indices.
- The window count is `(N - max_length - 1) // stride + 1`. The `- 1` is there because the last window needs one extra token for its final target. Too-short input raises `ValueError` instead of silently giving an empty dataset.
- `stride == max_length` gives disjoint windows (no token is seen twice per epoch). Smaller strides give overlap, which means more samples but more repetition.

**Shapes.** `GPTDataset[i]`: `x` and `y`, both `(max_length,)`, dtype `int64`. One batch from the `DataLoader`: `x` and `y`, both `(batch_size, max_length)`.

**Questions you should be able to answer.**
1. With 1,000 tokens, `max_length=4`, `stride=4`, how many samples are there? Why not 250?
2. Why is `y` a shifted copy of `x` and not, say, a single label per window?
3. What is the trade-off between `stride=1` and `stride=max_length`?

**Break it on purpose.** In `__getitem__`, change `y`'s slice to `start : start + max_length` (no shift). The tests will fail. Then think about what a model trained like that would learn (hint: the answer is in its input).

## 3. Token + positional embeddings (`model/embeddings.py`)

**What it does.** Turns integer token ids into vectors the transformer can compute with. Each token becomes the sum of two learned vectors: a *token embedding* (which token is it?) and a *position embedding* (where in the window is it?). Dropout is applied to the sum.

**Why it is designed this way.**
- An embedding is just a table lookup: row `id` of a `(vocab, D)` matrix. Training adjusts the rows. It is the same as a one-hot vector times the matrix, without building the huge one-hot.
- Attention treats its input as a *set*: shuffle the tokens and, without positions, the output is shuffled the same way. Adding a position vector is what lets the model tell "dog bites man" from "man bites dog".
- GPT-2 *learns* positions (one table row per position). The table has `context_length = 1024` rows, so the model cannot read a longer window. We raise `ValueError` instead of letting PyTorch fail with an index error.
- We **add** the two vectors (not concatenate) so the width stays `D` and the blocks do not change size.
- The `(T, D)` position table broadcasts over the batch: every sequence gets the same position vectors.
- Size at GPT-2 124M: token table 50,257 x 768 = 38.6M parameters (nearly a third of the model), position table 1024 x 768 = 0.79M. Later the output head will reuse the token table (weight tying), as the OpenAI weights do.

**Shapes** (real run: the-verdict text, `batch_size=8`, `max_length=4`, `D=768`):

| Stage | Tensor | Shape | dtype |
|---|---|---|---|
| dataloader input `x` | token ids | `(8, 4)` | int64 |
| dataloader target `y` | ids shifted by one (not used here) | `(8, 4)` | int64 |
| `tok_emb(x)` | token vectors | `(8, 4, 768)` | float32 |
| `pos_emb(arange(4))` | position vectors | `(4, 768)` | float32 |
| `tok + pos` | broadcast sum | `(8, 4, 768)` | float32 |
| `dropout(...)` = module output | input to block 1 | `(8, 4, 768)` | float32 |

First row of `x`: `[40, 367, 2885, 1464]`. The shape stays `(B, T, D)` from here until the output head.

**Questions you should be able to answer.**
1. Why does the model need position embeddings at all? What would two sentences with the same words in a different order look like to attention without them?
2. In `tok + pos`, shapes are `(8, 4, 768)` and `(4, 768)`. Walk through how broadcasting lines them up, and why `pos` needs no batch dimension.
3. Why can GPT-2 not process 2,000 tokens at once, and which exact tensor sets that limit?

**Break it on purpose.** In `forward`, return `self.drop(tok)` (drop the position term). The tests `test_matches_manual_table_lookup` and `test_position_matters` fail, because the same token now gets the same vector at every position. Also feed a `(1, 1025)` batch to see the `ValueError`.