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
## 4. Single-head self-attention (`model/attention.py`, class `SelfAttention`)

**What it does.** For every token, builds a weighted average of all tokens' value vectors. The weights say "how relevant is token j to token i". Each token turns into a query (what am I looking for), a key (what do I contain) and a value (what do I hand over if picked). This version has no mask, so every token sees every other token.

**Why it is designed this way.**
- Three separate `Linear` projections let the same token play three roles. Relevance is the dot product `q_i . k_j`, and what is passed on is `v_j`.
- The scores are divided by `sqrt(d_out)`. A dot product of `d` unit-variance numbers has variance about `d`, so large `d` gives huge scores, softmax collapses to one-hot, and gradients vanish.
- Softmax runs over the last dim (`j`), so each row is a probability distribution over the tokens that row attends to.
- This code is intentionally *unfused*: separate matmul, divide, softmax, matmul, with the full `(T, T)` matrix in memory. It is the baseline the CUDA kernel will be measured against. The `(T, T)` matrix is what a FlashAttention-style kernel avoids storing.

**Shapes** (test config: `B=2, T=5, d_in=16, d_out=8`):

| Step | Tensor | Shape |
|---|---|---|
| input | `x` | `(B, T, d_in)` = `(2, 5, 16)` |
| projections | `q`, `k`, `v` | `(B, T, d_out)` = `(2, 5, 8)` |
| `k.transpose(-2, -1)` | `k^T` | `(B, d_out, T)` = `(2, 8, 5)` |
| `q @ k^T` | raw scores | `(B, T, T)` = `(2, 5, 5)` |
| `/ sqrt(d_out)` | scaled scores | `(2, 5, 5)` |
| `softmax(dim=-1)` | weights, each row sums to 1 | `(2, 5, 5)` |
| `weights @ v` | output | `(B, T, d_out)` = `(2, 5, 8)` |

**The softmax over the scores, step by step.** One real row from a run (seed 0, `T=4`, `d_out=4`, so the scale is `sqrt(4) = 2`). This is row 3: token 3 scoring tokens 0 to 3.

| Step | What we do | Result for row 3 |
|---|---|---|
| 1. raw scores | `q_3 . k_j` for each j | `[-0.977, -0.287, 1.029, -0.528]` |
| 2. scale | divide by `sqrt(d_out) = 2` | `[-0.489, -0.143, 0.515, -0.264]` |
| 3. subtract the row max | max is `0.515`. This changes nothing mathematically (it cancels in step 5) but keeps `exp` from overflowing | `[-1.003, -0.658, 0.000, -0.779]` |
| 4. exponentiate | `exp(.)` makes everything positive. Bigger score means a much bigger number | `[0.367, 0.518, 1.000, 0.459]` |
| 5. sum and divide | sum is `2.344`. Dividing makes the row sum to 1 | `[0.156, 0.221, 0.427, 0.196]` |

So token 3 takes 43% of its output from token 2's value, 22% from token 1, and so on. The formula is `w_j = exp(s_j - max) / sum_k exp(s_k - max)`. The same thing, vectorized over all rows and batches, is `torch.softmax(scores, dim=-1)`. The max-subtraction trick (step 3) is also what the "online softmax" kernel will have to do incrementally.

**Questions you should be able to answer.**
1. Why divide by `sqrt(d_out)` and not by `d_out` or not at all? What happens to the softmax row if all scores are multiplied by 100?
2. Why does subtracting the row max not change the softmax result, and what goes wrong without it for a score of 1000?
3. This module gives the same output (just permuted) if you shuffle the input tokens. Why? And what in the full model fixes it?

**Break it on purpose.** Remove `/ self.d_out**0.5`, use `d_out=512`, and print `w.max(-1).values.mean()`. Compare with the scaled version. The weights get close to one-hot. Also change `dim=-1` to `dim=-2` in softmax: rows no longer sum to 1 and `test_weights_are_distributions` fails.
## 5. Causal mask (`SelfAttention(..., causal=True)`)

**What it does.** Stops token `i` from attending to any token `j > i`. After this, the output at position `i` depends only on tokens `0..i`. The cells above the diagonal of the `(T, T)` score matrix are set to `-inf` just before softmax, so their weights come out exactly 0.

**Why it is designed this way.**
- GPT-2 is trained so that position `i` predicts token `i+1` (that is the shifted `y` from the dataloader). If position `i` could look at token `i+1`, it would just copy the answer and learn nothing. The mask also makes all `T` predictions of one window valid at once, instead of needing `T` separate runs.
- It must also hold at generation time: the model sees at inference exactly the situation it was trained on.
- We use `-inf` *before* softmax, not "zero after". `exp(-inf) = 0`, and softmax still divides by the sum of the *remaining* entries, so each row still sums to 1. Zeroing the weights after softmax would leave rows summing to less than 1.
- The diagonal is never masked, so no row is entirely `-inf` (that would give `nan`).
- The mask is built from `T` on the fly (`torch.triu(ones(T, T), diagonal=1)`), so any `T` works. `diagonal=1` means "start one above the main diagonal", which keeps the diagonal itself visible.
- `causal` defaults to `False` so the unmasked head from entry 4 stays available as a plain object to study. The multi-head module in entry 6 is always causal, like GPT-2.

**Shapes.** Same as entry 4. The mask is `(T, T)` bool and broadcasts over the batch: `scores (B, T, T)`, `future (T, T)`.

**The softmax with the mask, step by step.** Same run as entry 4 (seed 0, `T=4`). Take row 1 (token 1 may see tokens 0 and 1 only):

| Step | Result for row 1 |
|---|---|
| scaled scores | `[0.261, 0.156, -0.308, -0.301]` |
| mask `j > 1` with `-inf` | `[0.261, 0.156, -inf, -inf]` |
| subtract max (`0.261`) | `[0, -0.105, -inf, -inf]` |
| `exp` | `[1.000, 0.900, 0, 0]` (`exp(-inf)` is exactly 0) |
| sum = `1.900`, divide | `[0.526, 0.474, 0, 0]` |

The full weight matrix for that run (row `i` = token `i`, column `j` = token it looks at):

```
[[1.000, 0,     0,     0    ],     token 0 can only see itself, so weight 1
 [0.526, 0.474, 0,     0    ],
 [0.311, 0.405, 0.284, 0    ],
 [0.156, 0.221, 0.427, 0.196]]     last row: unchanged from entry 4, it was never masked
```

**Questions you should be able to answer.**
1. Why does the mask go on the scores before softmax, and what is wrong with multiplying the weights by a 0/1 mask after softmax?
2. Why is row 0 of the weights always `[1, 0, 0, ...]`? What would `diagonal=0` in `triu` do instead, and why would that break the first row?
3. If you change token 5 of an input, which output positions can change? Which cannot? (Test: `test_output_does_not_depend_on_future_tokens`.)

**Break it on purpose.** Set `causal=False` in the test above (or delete the `masked_fill`). `test_output_does_not_depend_on_future_tokens` and `test_causal_weights_are_lower_triangular` fail. Then try the "mask after softmax" bug: replace the masked fill with `weights = weights.masked_fill(future, 0)` after the softmax and print `w.sum(-1)`. The rows no longer sum to 1.
## 6. Multi-head attention (`model/attention.py`, class `MultiHeadAttention`)

**What it does.** Runs `num_heads` causal attentions side by side, each on its own `head_dim = d_out / num_heads` slice of the query/key/value vectors, concatenates their outputs and mixes them with a final linear layer (`out_proj`). For GPT-2 124M: `d_out = 768`, `num_heads = 12`, `head_dim = 64`.

**Why it is designed this way.**
- One head produces one weighted average per token, so it can only express one kind of relation at a time. With 12 heads, each can specialize (the previous token, a related noun, punctuation, ...), at the same cost as one 768-wide head, because the 12 heads split the 768 numbers instead of repeating them.
- The split is done with a `view` on the output of ONE `Linear` per role (not 12 small `Linear` layers). Output columns `h*64 : (h+1)*64` belong to head `h`. `test_each_head_equals_a_single_head_on_its_slice` verifies exactly that against entry 5's single head.
- The `transpose(1, 2)` moves the head axis next to the batch axis, so a matmul treats `(B, H)` as batch dims: `B*H` independent small attention problems.
- The scale is `sqrt(head_dim)` (64), not `sqrt(d_out)`, because one score is a dot product of `head_dim` numbers.
- `out_proj` lets information from different heads mix. Without it the heads would stay in separate columns of the output forever.
- Dropout on the attention weights is a GPT-2 regularizer. It is off in `eval()`.
- Still unfused on purpose: the `(B, H, T, T)` score tensor is fully materialized. For GPT-2 at `T=1024` that is `12 * 1024 * 1024 = 12.6M` floats per sequence per layer, which is the memory traffic the CUDA kernel is meant to remove. This is the baseline.

**Shapes** (real run, GPT-2 size: `B=2, T=10, d_in=d_out=768, H=12, hd=64`):

| Step | Tensor | Shape |
|---|---|---|
| input | `x` | `(B, T, d_in)` = `(2, 10, 768)` |
| `W_query(x)` (same for k, v) | all heads together | `(B, T, d_out)` = `(2, 10, 768)` |
| `view` + `transpose(1, 2)` | split into heads | `(B, H, T, hd)` = `(2, 12, 10, 64)` |
| `q @ k.transpose(-2, -1)` | scores, one `T x T` per head | `(B, H, T, T)` = `(2, 12, 10, 10)` |
| mask, `/ sqrt(hd)`, softmax(dim=-1), dropout | weights | `(2, 12, 10, 10)` |
| `weights @ v` | per-head context | `(B, H, T, hd)` = `(2, 12, 10, 64)` |
| `transpose(1, 2)` + `reshape` | heads concatenated | `(B, T, d_out)` = `(2, 10, 768)` |
| `out_proj` | module output | `(2, 10, 768)` |

Parameters at 768/12 heads: `4 * 768 * 768 + 768 = 2,360,064` (q, k, v, out matrices, plus the `out_proj` bias; `qkv_bias=False`). The output shape equals the input shape, so blocks can be stacked.

**The softmax here, step by step.** It is exactly the softmax from entries 4 and 5, just applied to every row of every head at once. `scores` has `B * H * T = 2 * 12 * 10 = 240` rows of length `T`, and `softmax(dim=-1)` treats each row on its own:
1. take one row of scaled scores (with `-inf` in the future cells);
2. subtract that row's max;
3. `exp` every cell (the `-inf` cells give 0);
4. divide by the row's sum.

Rows never interact, which is also why a GPU kernel can give each row to its own warp or block. The dimension to get right is `-1`. In a `(B, H, T, T)` tensor, `dim=-2` would normalize over the *queries* instead of the keys.

**Questions you should be able to answer.**
1. Walk through the shapes from `(B, T, 768)` to `(B, 12, T, 64)` and back. Why `transpose(1, 2)` before the matmul, and why does the way back need `reshape` (or `contiguous().view`) and not just `view`?
2. 12 heads of 64 vs one head of 768: what is the same, what differs, in parameter count and in what the model can express?
3. What would break if the scale were `sqrt(d_out)` instead of `sqrt(head_dim)`? Would any test catch it?

**Break it on purpose.** In `_split_heads`, replace `.view(B, T, H, hd).transpose(1, 2)` with `.view(B, H, T, hd)` (no transpose). The code still runs and the shapes are right, but the head slices are now scrambled across tokens. `test_each_head_equals_a_single_head_on_its_slice` and the reference comparison both fail. This is the classic silent shape bug, and it is the reason the tests compare values and not only shapes.
## 7. LayerNorm (`model/layers.py`, class `LayerNorm`)

**What it does.** For every token separately, takes its `D` numbers, shifts them to mean 0, scales them to variance 1, then applies a learned per-feature gain (`scale`) and offset (`shift`). Output shape equals input shape.

**Why it is designed this way.**
- A transformer multiplies activations through many layers. Without re-centring, their size drifts and training becomes unstable. LayerNorm resets each token's scale on every pass.
- Statistics are taken over the **last dim only** (the `D` features of one token). Nothing is shared between tokens or sequences, so a batch of 1 at generation time behaves exactly like a batch of 32 in training. (BatchNorm would not.)
- `var(unbiased=False)` divides by `D`, not `D-1`. We normalize these exact numbers, we are not estimating a population variance. GPT-2 uses the biased one, and `nn.LayerNorm` does too. `test_layernorm_unbiased_variance_would_differ` guards this.
- `eps = 1e-5` goes **inside** the square root, so a constant vector (variance 0) gives `shift` instead of `nan`.
- `scale` and `shift` start at 1 and 0 (identity) and are learned, so the network can undo the normalization where that is useful.
- Unfused on purpose: mean, var, subtract, divide, scale, shift are separate passes over the data. The CUDA kernel in step 7 fuses them into one read of `x`, with a warp-shuffle reduction for mean and variance. This is the baseline.

**Shapes.** `x: (B, T, D)` -> `mean: (B, T, 1)`, `var: (B, T, 1)` -> `x_hat: (B, T, D)` -> output `(B, T, D)`. `scale`, `shift`: `(D,)`, broadcast over `B` and `T`. Parameters: `2 * D` = 1,536 for `D=768`.

**Worked example** (one token, `D=4`, `x = [2, 4, 6, 8]`, `scale=1`, `shift=0`):

| Step | Value |
|---|---|
| mean | `5` |
| variance (divide by `D`) | `((-3)^2 + (-1)^2 + 1^2 + 3^2) / 4 = 5` (the unbiased `D-1` version would give 6.667) |
| `sqrt(var + eps)` | `2.236` |
| `(x - mean) / that` | `[-1.342, -0.447, 0.447, 1.342]` |

Real run on `x ~ 3*randn + 2`, shape `(2, 10, 768)`: input token had mean 2.19 and std 3.08. Output token has mean 3e-8 and std 0.9999995, same shape `(2, 10, 768)`.

**Questions you should be able to answer.**
1. Over which dimension are the mean and variance computed, and why is it not over the batch?
2. Why is `eps` needed, and what is the output when all `D` inputs are equal?
3. LayerNorm output always has mean 0 and variance 1 before `scale`/`shift`. Why is it still useful to add the learned `scale` and `shift`?

**Break it on purpose.** Change `dim=-1` to `dim=0` in both `mean` and `var` (normalizing over the batch). Shapes still work, but `test_layernorm_tokens_are_independent` and the comparison tests fail. Or remove `+ self.eps` and run `test_layernorm_constant_vector_gives_shift_not_nan`.
## 8. GELU (`model/layers.py`, class `GELU`)

**What it does.** An elementwise non-linearity: `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`. Roughly `x` for large positive `x`, roughly 0 for large negative `x`, with a soft curve (and a small dip below zero) in between. Same shape in and out.

**Why it is designed this way.**
- Without a non-linearity, two stacked `Linear` layers collapse into one `Linear`. The feed-forward network needs one between its two matrices to be able to compute anything interesting.
- ReLU has a hard corner at 0 and kills all negative inputs. GELU is smooth and lets small negative values through, which trains better in transformers. Exactly, it is `x * Phi(x)`, with `Phi` the standard normal CDF: "keep `x` with probability `Phi(x)`".
- GPT-2 was trained with the **tanh approximation** of that formula. The exact erf version differs by up to about 4.7e-4 (measured on `[-6, 6]`). That is tiny per element but it compounds over 12 layers, so we must match the OpenAI choice for the pretrained weights. `test_gelu_is_close_to_exact_but_not_identical` pins both facts.
- `math.sqrt(2/pi)` is a plain Python float (the reference builds a tensor each call). Same value, less overhead.
- Elementwise and unfused: several temporaries (`x**3`, the product, `tanh`, ...) are written to memory and read back. A fused kernel would do it in one pass. It is a candidate, not a planned kernel (the plan only has LayerNorm and attention).

**Shapes.** `x: (..., D)` -> `(..., D)`. In the model it sees `(B, T, 4*D)` = `(B, T, 3072)`, the widest tensor in the network. No parameters.

**Real values** (from a run):

| x | -3 | -1 | -0.5 | 0 | 0.5 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| GELU (tanh) | -0.0036 | -0.1588 | -0.1543 | 0 | 0.3457 | 0.8412 | 2.9964 |
| ReLU | 0 | 0 | 0 | 0 | 0.5 | 1 | 3 |
| GELU (exact erf) | -0.0040 | -0.1587 | -0.1543 | 0 | 0.3457 | 0.8413 | 2.9960 |

Minimum of GELU is -0.170, near `x = -0.75`.

**Questions you should be able to answer.**
1. Why can't the feed-forward network drop the activation function and keep only the two `Linear` layers?
2. How does GELU differ from ReLU for `x = -0.5` and for `x = 3`? What does "smooth" buy during training?
3. Why do we use the tanh approximation and not `F.gelu(x)` (exact), given they differ by under 0.001?

**Break it on purpose.** Replace the body of `forward` with `return torch.relu(x)`. The shape test still passes, but `test_gelu_matches_torch_tanh_version`, `test_gelu_matches_reference` and `test_gelu_is_not_relu_it_dips_below_zero` fail. Later, once the model loads real weights, swap in exact `F.gelu` and compare the logits: they drift slightly.
## 9. Feed-forward network (`model/layers.py`, class `FeedForward`)

**What it does.** Two linear layers with GELU between them: widen each token's vector from `D` to `4D`, apply GELU, shrink back to `D`. The same two matrices are applied independently to every token.

**Why it is designed this way.**
- Division of labour inside a block: **attention** moves information *between* tokens; the **feed-forward** layer then *computes* on each token's own vector. Tokens never interact inside `FeedForward` (`test_feedforward_acts_on_each_token_independently`).
- Widening to `4D` (3072 for GPT-2 small) gives the layer many hidden features to compute before projecting back. `4` is GPT-2's design choice, not a law.
- The output goes back to `D` so the block's output can be added to its input (the residual connection) and blocks can be stacked.
- Roughly two thirds of each block's parameters live here: 4,722,432 of 7,087,872 (66.6%). The attention layer, with its four `768 x 768` matrices, has the other third (2,362,368 including the q/k/v biases).
- The attribute is called `layers` and is an `nn.Sequential` like the reference, so layer indices `[0]` and `[2]` line up when we load pretrained weights.

**Shapes** (`B=2, T=5`, `D=768`):

| Step | Tensor | Shape |
|---|---|---|
| input | `x` | `(2, 5, 768)` |
| `Linear(768, 3072)` | hidden | `(2, 5, 3072)` (weight `(3072, 768)`) |
| `GELU` | hidden | `(2, 5, 3072)` |
| `Linear(3072, 768)` | output | `(2, 5, 768)` (weight `(768, 3072)`) |

Parameters: `768*3072 + 3072 + 3072*768 + 768 = 4,722,432`. `nn.Linear` stores its weight as `(out_features, in_features)` and computes `x @ W.T + b`. This matters when loading OpenAI weights, which are stored transposed.

**Questions you should be able to answer.**
1. If attention already mixes information, why do we need the feed-forward layer? What can't attention do on its own?
2. What would change if `FeedForward` had no GELU between the two `Linear` layers?
3. Where are most of a transformer block's parameters, and what does that say about where a speed-up would pay off most (as a matmul), compared with LayerNorm (no matmul)?

**Break it on purpose.** Replace `GELU()` with `nn.Identity()` in `layers`. The shape test passes, but `test_feedforward_matches_manual_matrix_math` and the reference test fail. Then show on paper (or numerically) that `W2 @ (W1 @ x)` equals a single matrix `(W2 @ W1) @ x`: two linear layers without an activation are one linear layer.
## 10. Transformer block with residual connections (`model/block.py`)

**What it does.** One layer of GPT-2: `x -> x + Attn(LN(x)) -> x + FFN(LN(x))`. Attention lets tokens exchange information, the feed-forward layer then computes on each token, and each is wrapped in "LayerNorm first, add the input back afterwards". Output shape equals input shape, so 12 of them stack.

**Why it is designed this way.**
- **Residual (shortcut) connection** `x + f(x)`: the signal, and the gradient on the way back, have a direct path around each sub-layer. Each sub-layer only learns a *correction* to `x`. Without it, a deep stack is very hard to train. Measured on a toy 12-block stack (`D=128`, untrained, loss = mean of squared outputs): the gradient norm of `W_query` was `5.5e-2` (block 0) and `3.7e-2` (block 11) with shortcuts, but `7.5e-5` (block 0) and `4.3e-8` (block 11) without them. That is 3 to 6 orders of magnitude smaller. This is one toy run, not a proof, but it shows the effect.
- **Pre-LN** (LayerNorm *inside* the branch, before the sub-layer): GPT-2's layout. The shortcut path stays an untouched identity, which keeps training stable. The original Transformer normalized after the addition.
- Dropout is applied to each sub-layer's output right before the addition (`drop_shortcut`), as in GPT-2 and the reference. It does nothing in `eval()`.
- The block takes plain arguments (`emb_dim, n_heads, drop_rate, qkv_bias`) rather than a config dict, so it does not depend on the model file. Attribute names (`att`, `ff`, `norm1`, `norm2`) match the reference.

**Shapes** (`B=2, T=5, D=768`, 12 heads):

| Step | Tensor | Shape |
|---|---|---|
| input | `x` | `(2, 5, 768)` |
| `norm1(x)` | normalized | `(2, 5, 768)` |
| `att(...)` | attention output (internally `(B, 12, T, T)` weights) | `(2, 5, 768)` |
| `x + drop(att(...))` | after first residual | `(2, 5, 768)` |
| `norm2` -> `ff` (internally `(2, 5, 3072)`) | feed-forward output | `(2, 5, 768)` |
| `x + drop(ff(...))` | block output | `(2, 5, 768)` |

Parameters for GPT-2 small: `norm1` 1,536 + attention 2,362,368 + `norm2` 1,536 + feed-forward 4,722,432 = **7,087,872**. `test_block_parameter_count_gpt2_small` checks this.

**Questions you should be able to answer.**
1. What does `x + f(x)` give a deep network that `f(x)` alone does not? What happens to the gradient on the backward pass?
2. What is the difference between pre-LN and post-LN? Which one is GPT-2, and where exactly does `norm1` sit in `forward`?
3. If both sub-layers output exactly zero, what does the block return? (See `test_block_is_identity_when_both_branches_output_zero`.)

**Break it on purpose.** Remove the shortcuts: `x = self.drop_shortcut(self.att(self.norm1(x)))` and the same for `ff` (no `x +`). `test_block_is_identity_when_both_branches_output_zero`, `test_block_is_pre_layernorm_residual_composition` and the reference test fail. To see why it matters, stack 12 such blocks, call `.backward()` and print `W_query.weight.grad.norm()` per block. That is what produced the numbers above.
## 11. The full GPT-2 model (`model/gpt.py`, class `GPTModel`, `GPT_CONFIG_124M`)

**What it does.** Maps a batch of token ids to, for every position, a score for each of the 50,257 vocabulary tokens as the *next* token: `ids -> embeddings -> 12 transformer blocks -> final LayerNorm -> output head -> logits`. Softmax of `logits[b, t]` is the model's probability distribution for the token after position `t`.

**Why it is designed this way.**
- Everything between the embeddings and the head keeps the shape `(B, T, D)`, which is why blocks stack and why depth is just a config number (`n_layers`).
- **Final LayerNorm** is needed because pre-LN blocks leave the residual stream un-normalized; the head expects a normalized vector.
- **Weight tying.** `out_head.weight` *is* `tok_emb.weight`, one shared `(50257, 768)` tensor (`test_output_head_is_tied_to_token_embedding`). The embedding turns a token into a vector, the head scores "how much does this vector look like token t". OpenAI's GPT-2 is trained this way. It saves 38.6M parameters and `parameters()` counts the shared tensor once.
- **Logits for every position** (not just the last) because training uses all `T` shifted targets at once (entry 2). Generation only reads `logits[:, -1]`.
- The config is a plain dict. `drop_rate=0.1` is the training value; call `.eval()` (or use 0.0) for inference. `qkv_bias=True` because the OpenAI checkpoint has q/k/v biases (needed in step 5).

**Shapes** (real run: dataloader batch from the-verdict, `B=2, T=4`, full 124M config):

| Stage | Tensor | Shape |
|---|---|---|
| dataloader | `ids` (int64) | `(2, 4)` |
| `emb` (token + position, dropout) | `x` | `(2, 4, 768)` |
| after `trf_blocks[0]` ... `trf_blocks[11]` | `x` (same shape after every block) | `(2, 4, 768)` |
| `final_norm` | `x` | `(2, 4, 768)` |
| `out_head` | logits | `(2, 4, 50257)` |

**Parameter count (GPT-2 small = 124,439,808).** `test_parameter_count_matches_gpt2_small` rebuilds this number by formula and compares it with the real model:

| Part | Parameters |
|---|---|
| token embedding `50257 x 768` | 38,597,376 |
| position embedding `1024 x 768` | 786,432 |
| 12 blocks x 7,087,872 | 85,054,464 |
| final LayerNorm | 1,536 |
| output head | 0 extra (tied) |
| **Total** | **124,439,808** (about 498 MB in float32) |

Without tying, the head adds another 38,597,376, giving 163,037,184. With `qkv_bias=False` as well (the book's default config) that is 163,009,536, the number the reference chapter prints.

**Questions you should be able to answer.**
1. Starting from `ids` of shape `(B, T)`, list every tensor shape until the logits. Why does the model output a vocabulary-sized vector for *every* position?
2. What is weight tying, why does it make sense, and how many parameters does it save for GPT-2 small?
3. Where do the 124M parameters live? (Which part is largest: embeddings, attention, or feed-forward across the 12 blocks?)

**Break it on purpose.** Delete the `self.out_head.weight = self.emb.tok_emb.weight` line. The model still runs, but `test_output_head_is_tied_to_token_embedding` and `test_parameter_count_matches_gpt2_small` fail (163M parameters), and the logits no longer match the reference test, whose head we tie by hand. Or remove `final_norm` from `forward` and watch the logits comparison fail.
## 12. Loading the OpenAI GPT-2 weights (`model/load_weights.py`)

**What it does.** `download_gpt2()` fetches OpenAI's released GPT-2 small checkpoint (548,105,171 bytes, hosted as `model.safetensors` in the `openai-community/gpt2` repo on Hugging Face) into `weights/gpt2/`. `load_gpt2_weights(model)` copies those 160 tensors into our `GPTModel`. After that the model is the real GPT-2.

**Why it is designed this way.**
- **Pinned and verified.** The URL contains an exact repo commit (`607a30d7...`) and we check the file's SHA-256 (`248dfc39...`) against a value recorded from the Hub API. A changed upstream file or a corrupted download is rejected, not silently loaded. This is the habit to have for any file you download and then execute or load.
- **Safe on failure.** Bytes go to `model.safetensors.part` and are renamed only after the hash matches. A dropped connection cannot leave a half-file that looks complete. The download is also **resumable** (HTTP `Range` request for the missing bytes, also across runs) and retries after connection errors. `test_download_*` exercises resume, a mid-stream drop, a corrupt file and a valid file already present, against a fake server.
- **safetensors** is a plain tensor container (JSON header plus raw bytes). Unlike a pickle-based `.pt` file, loading it cannot run arbitrary code.
- **Two layout differences** between OpenAI's file and our model:
  1. OpenAI's layers are `Conv1D` with weight shape `(in, out)`. `nn.Linear` wants `(out, in)`, so **every matrix is transposed**.
  2. q, k, v are stored as one fused matrix `c_attn` of shape `(768, 2304)`. We have three separate `Linear` layers, so we split along the output axis: columns `[0:768]` are q, `[768:1536]` k, `[1536:2304]` v.
- **`copy_` into existing parameters** (not replacing the `Parameter` objects), so the tie between `tok_emb` and `out_head` survives. The OpenAI file has no separate output head: `wte` serves as both.
- **Strict checks:** every tensor is shape-checked; a model with more layers than the file raises `KeyError`; one with fewer layers raises `ValueError` ("not used") rather than loading half a network. `h.N.attn.bias` is a stored causal-mask buffer that we do not need (we build the mask on the fly).
- The tests compare against the reference's **own** `load_weights_into_gpt` (extracted from its source with `ast`, because that file imports tensorflow). A different implementation of the same mapping must give the same logits.

**Shapes: checkpoint -> our model** (`D=768`):

| Checkpoint tensor | Shape | Goes to | Our shape |
|---|---|---|---|
| `wte.weight` | `(50257, 768)` | `emb.tok_emb.weight` (and `out_head.weight`, tied) | `(50257, 768)` |
| `wpe.weight` | `(1024, 768)` | `emb.pos_emb.weight` | `(1024, 768)` |
| `h.i.attn.c_attn.weight` | `(768, 2304)` | split into 3, each `.T` -> `att.W_query / W_key / W_value.weight` | `(768, 768)` each |
| `h.i.attn.c_attn.bias` | `(2304,)` | split into 3 -> `W_query / W_key / W_value.bias` | `(768,)` each |
| `h.i.attn.c_proj.weight` | `(768, 768)` | `.T` -> `att.out_proj.weight` | `(768, 768)` |
| `h.i.mlp.c_fc.weight` | `(768, 3072)` | `.T` -> `ff.layers[0].weight` | `(3072, 768)` |
| `h.i.mlp.c_proj.weight` | `(3072, 768)` | `.T` -> `ff.layers[2].weight` | `(768, 3072)` |
| `h.i.ln_1.weight` / `.bias` | `(768,)` | `norm1.scale` / `norm1.shift` | `(768,)` |
| `ln_f.weight` / `.bias` | `(768,)` | `final_norm.scale` / `.shift` | `(768,)` |

160 tensors in total: 13 per block x 12 blocks (including the ignored `attn.bias`) plus `wte`, `wpe`, `ln_f.weight`, `ln_f.bias`.

**Questions you should be able to answer.**
1. Why do we check a SHA-256 and pin a commit, rather than just downloading `main`? What does the `.part` file and rename protect against?
2. Why must the weights be transposed, and why is there no shape error if you forget it for `W_query`, `W_key`, `W_value`, `out_proj` (but there is for the feed-forward matrices)?
3. How is the fused `c_attn` split into q, k and v, and why would swapping k and v still run without any error?

**Break it on purpose.** In `load_gpt2_weights`, change `put(lin.weight, w.T)` to `put(lin.weight, w)`. Nothing raises, because the matrices are square, but `test_loader_matches_reference_loader_on_synthetic_checkpoint` and `test_loader_splits_and_transposes_qkv_correctly` fail (checked). This is the dangerous kind of bug: silent, with plausible-looking output shapes. With real weights, the generated text would turn to nonsense.
**Result with the real weights** (file downloaded, SHA-256 `248dfc39...a707` checked twice: by our code and independently with `Get-FileHash`):
- Max absolute difference between our logits and the reference model's (loaded with the reference's own loader) on a 9-token prompt: **6.1e-5**, on logits of magnitude up to about 167. The argmax of every position is identical.
- Greedy continuation of "Every effort moves you" (20 tokens) is token-for-token identical to the reference's `generate_text_simple`.
- Cross-entropy on 256 tokens of the-verdict: **4.05 nats**, against 10.83 (`ln 50257`) for a model that knows nothing. (This is one short text, a sanity check and not an evaluation.)
- Caveat: the file is OpenAI's checkpoint as republished on Hugging Face, and the "reference" is the book's loader applied to the same file. This shows our model and loader agree with the reference. It does not independently check the checkpoint against OpenAI's original TensorFlow files, which we cannot load here.

## 13. Text generation (`model/generate.py`)

**What it does.** Extends a prompt one token at a time. Each step: run the model on the text so far, take the scores of the **last position only** (`logits[:, -1, :]`, shape `(B, vocab)`), choose one token, append it, repeat. `generate_text(model, "prompt")` wraps tokenizer, loop and decoder.

**Why it is designed this way.**
- The model predicts "the next token" at every position, but only the last position's prediction is new information. The earlier ones just re-predict tokens we already have.
- **Choosing the token** is a separate decision from the model:
  - `temperature = 0` is *greedy*: always the highest score. Deterministic, which is what lets us compare against the reference exactly.
  - `temperature > 0` samples from `softmax(logits / temperature)`. Dividing by a small `T` sharpens the distribution (towards greedy), a large `T` flattens it (towards uniform random).
  - `top_k` first throws away everything except the `k` best tokens (sets them to `-inf`), so a rare nonsense token can never be sampled however hot the temperature.
- **Context cropping:** the position table has 1024 rows, so each step feeds only the last `context_length` tokens (`ids[:, -context_length:]`). Longer prompts still work; the model just cannot see the oldest tokens.
- **No KV cache** on purpose: every step re-runs the full forward pass over the whole window. That is wasteful (a cache would avoid recomputing old keys and values) but simple and obviously correct, and it makes generation a clean full-model benchmark for the kernels later. This is a speed limitation, not a correctness one.
- `eos_id` stops when `<|endoftext|>` appears; finished rows in a batch keep emitting it. A seeded `torch.Generator` makes sampling reproducible.
- `model.eval()` is called inside, so dropout can never leak into generation.

**Shapes** (one step, batch `B`, current length `T`):

| Step | Tensor | Shape |
|---|---|---|
| prompt / running sequence | `ids` | `(B, T)` |
| crop to context | `window` | `(B, min(T, 1024))` |
| model | logits for every position | `(B, T', 50257)` |
| last position only | `logits[:, -1, :]` | `(B, 50257)` |
| top-k, temperature, softmax | `probs` | `(B, 50257)` |
| argmax or `multinomial` | `next_id` | `(B, 1)` |
| `cat` | new `ids` | `(B, T+1)` |

**Temperature and top-k, with numbers.** Logits `[2, 1, 0, -1]` for four tokens (this is the stub used in the tests):

| Setting | P(token 0) | P(token 1) | P(token 2) | P(token 3) |
|---|---|---|---|---|
| `T = 0.1` | 1.000 | 0.000 | 0.000 | 0.000 |
| `T = 0.5` | 0.865 | 0.117 | 0.016 | 0.002 |
| `T = 1` | 0.644 | 0.237 | 0.087 | 0.032 |
| `T = 2` | 0.455 | 0.276 | 0.167 | 0.102 |
| `T = 10` | 0.289 | 0.261 | 0.236 | 0.214 |
| `T = 1`, `top_k = 2` | 0.731 | 0.269 | 0 | 0 |

`test_sampling_frequencies_match_softmax_probabilities` draws 4,000 samples and checks they match the `T = 1` row within 0.03.

**Questions you should be able to answer.**
1. Why do we use only `logits[:, -1, :]` when the model returns logits for all `T` positions?
2. What does temperature do to the probabilities, and what does `top_k` add that temperature alone cannot do?
3. Each step re-runs the model on the whole text. What does a KV cache save, and why does the cost per generated token grow with the length of the text here?

**Break it on purpose.** Change `logits[:, -1, :]` to `logits[:, 0, :]`. The code runs, but every step predicts from the first position, so the output is the same token repeated, and `test_greedy_matches_reference_generate` fails. Or delete `ids[:, -context_length:]` and give a prompt longer than 1024 tokens: the position-embedding check raises `ValueError`.

**Real output** (GPT-2 small, our code, CPU, about 5.5 s for 30 tokens with no KV cache):

```
greedy, "Every effort moves you":
  Every effort moves you forward.

  The first step is to understand the importance of your work.

  The second step is to understand the importance of your work.

greedy, "The capital of France is":
  The capital of France is the capital of the French Republic, and the capital of the
  French Republic is the capital of the French Republic. ...

T=0.8, top_k=40, seed=123, "Every effort moves you":
  Every effort moves you toward finding an ideal life. You don't have to worry about how
  much money you can make, what your favorite movie is, or what type of music you want
  to hear, but you must make
```

Greedy decoding is fluent but repeats itself (the second sentence copies the first) and the France answer is a loop. This is a known weakness of always taking the top token, and it is why sampling with temperature and top-k exists. The model is small (124M), so factual answers are unreliable. With a fixed seed, the sampled text is reproducible.

## 14. CPU profile of the forward pass (`bench/profile_cpu.py`)

**What it does.** Runs one forward pass of the plain-PyTorch GPT-2 124M (random weights, batch 1, float32) under `torch.profiler`, and sorts every low-level op into a category (attention projections, the two T x T attention matmuls, softmax, LayerNorm, GELU, feed-forward matmuls, output head, ...). It reports milliseconds per forward pass and share of the total, for T = 64, 256 and 1024. Results are in `bench/results/` (`cpu_profile.csv` by category, `cpu_profile_ops.csv` by aten op, `cpu_profile_meta.json` for machine and profiler overhead). Run it with `python bench/profile_cpu.py`.

**IMPORTANT: a CPU profile does not predict GPU behaviour.** This is where a CPU spends time on our unfused code. A GPU has far more arithmetic throughput relative to memory bandwidth, so matmuls (cuBLAS, tensor cores) get relatively cheaper and memory-bound ops (LayerNorm, softmax, masking, GELU, copies) get relatively more expensive. GPU kernel launches are asynchronous, so CPU wall-clock hides launch costs. The ranking can change completely. We repeat the profile on a GPU (Kaggle/Colab) before trusting any "this op is the bottleneck" claim for the CUDA work.

**Why it is designed this way.**
- Each model component is wrapped in a named profiler scope with forward hooks; each op goes to the innermost scope that contains it. Plain op names alone would not tell "softmax in attention" from any other op.
- Only self time is counted, so nothing is counted twice (an `aten::linear` contains an `addmm`).
- 3 independent profiles per length, median reported, min/max kept in the CSV to show the noise.
- Test `tests/test_profile_cpu.py` checks the categories, that ops land in the right category, that hooks are removed, and that our analytic matmul FLOP count equals PyTorch's `FlopCounterMode` exactly.

**What the numbers say (this CPU, 12 threads, one machine, noisy).**

| T | forward (unprofiled) | Linear layers (projections, feed-forward, head) | attention matmuls + softmax + other | LayerNorm | GELU |
|---|---|---|---|---|---|
| 64 | 76 ms | about 69% | about 10% | 11% | 6% |
| 256 | 222 ms | about 76% | about 9% | 9% | 5% |
| 1024 | 1319 ms | about 59% | about 25% | 5% | 7% |

- On CPU, the Linear layers (feed-forward, output head, q/k/v/out projections) dominate, at 350 to 400 GFLOP/s achieved. They are not our kernel targets: cuBLAS is already close to optimal.
- Attention's share grows with T (T x T work): at T = 1024 the two attention matmuls (11%), softmax (4%) and mask/scale/copies (10%) together are about 25%. This supports the attention kernel (step 8). Fusing mask, scale and softmax removes the "other" part entirely.
- LayerNorm is 5 to 11%. It is memory-bound and made of many small ops (mean, var, sub, sqrt, div, mul, add), which is exactly what a fused kernel (step 7) removes. Whether it matters more on a GPU is unknown until we measure there.
- The profile run itself barely changes timing (overhead ratio 0.9 to 1.01). At T = 1024 the profiled run was faster than the unprofiled one, which is just noise from only 3 iterations per repeat.

**Shapes** (batch 1, T tokens, D = 768, 12 heads, V = 50257). Not new tensors, but the sizes that drive the cost: Linear weights `(D, D)` and `(4D, D)`; attention scores `(1, 12, T, T)` (12.6M floats = 50 MB at T = 1024); logits `(1, T, V)`.

**Questions you should be able to answer.**
1. Why is a CPU profile not enough to choose which ops to write CUDA kernels for? Name two reasons.
2. Why does the share of attention grow with sequence length while the feed-forward share does not?
3. Why do we count only self time per op, and what would go wrong if we summed total time?

**Break it on purpose.** In `categorize`, check `aten::matmul` before `aten::linear` for attention ops. A Linear contains a matmul internally, so the projection time moves into "attention_matmuls" and the 4 q/k/v/out projections are mislabelled. Then `test_ops_land_in_the_right_category` or the category shares show it. Or delete `h.remove()` in `profile_forward`: `test_hooks_are_removed_after_profiling` fails.
## 15. Fused LayerNorm kernel v0 (`kernels/layernorm_v0.cu`)

**What it does.** Computes the same LayerNorm as `model/layers.py` (`y = scale * (x - mean) / sqrt(var + eps) + shift`, biased variance) for a `(rows, D)` float32 matrix on the GPU, in ONE kernel launch instead of about 8 separate PyTorch ops. Forward pass only. `kernels/build.py` compiles it with `torch.utils.cpp_extension.load` and `layernorm_v0(x, scale, shift)` flattens `(B, T, D)` to `(B*T, D)`, calls it, and restores the shape.

**Why it is designed this way.**
- LayerNorm does very little arithmetic per byte it moves, so on a GPU it is limited by memory traffic, not compute. The unfused version reads and writes the whole tensor once per op. A fused kernel reads `x` and writes `y` once (the second read of the row hits the cache or is cheap). Fusion is the whole point.
- **One block per row.** Every token's statistics depend only on its own D numbers (that is what LayerNorm is), so rows are independent and a block never needs another block's data. The grid size is `rows`.
- **256 threads share a row.** Thread `t` handles elements `t, t+256, t+512, ...` (a strided loop). Neighbouring threads read neighbouring addresses, which the memory system combines (coalescing). D = 768 is 3 elements per thread. Sizes that are not a multiple of 256 work because the loop condition is `i < D`.
- **Reductions (the naive part).** Each thread sums its own elements into a partial sum, writes it to `__shared__` memory, then thread 0 adds the 256 partials in a serial loop while 255 threads wait. It is correct and easy to read, and slow on purpose: v1 replaces it with warp shuffles.
- `__syncthreads()` is a barrier for the block. It is needed after writing partials (thread 0 must not read before everyone wrote) and after thread 0 publishes the mean or rstd (everyone must not read before it is written). Missing one gives a race that only fails sometimes.
- **Two-pass variance** (`mean`, then `sum((x-mean)^2)`) instead of `E[x^2] - E[x]^2`. The second formula subtracts two big nearly equal numbers when the mean is large and loses precision.
- Compiled for the T4 only (`TORCH_CUDA_ARCH_LIST=7.5`) to keep the build short. The extension validates dtype, shape, device and contiguity with `TORCH_CHECK` so misuse raises a Python error instead of reading garbage memory.

**Shapes.** `x: (B, T, D)` -> flattened `(rows = B*T, D)`; `scale, shift: (D,)`; output same shape as `x`. Launch: grid `(rows,)`, block `(256,)`, shared memory 256 floats + 2.

**Results on a Tesla T4** (Kaggle, `bench/results/layernorm_bench_t4_v0.csv`, D = 768, float32). Build OK, max abs diff 1.19e-06 vs `F.layer_norm`, all 15 tests pass.

| rows | cuda_v0 (ms) | F.layer_norm (ms) | our unfused LayerNorm (ms) | v0 vs unfused | v0 vs F.layer_norm |
|---|---|---|---|---|---|
| 128 | 0.0162 | 0.0150 | 0.0936 | 5.8x faster | 1.08x slower |
| 1024 | 0.0621 | 0.0406 | 0.1687 | 2.7x faster | 1.53x slower |
| 8192 | 0.2907 | 0.2252 | 1.0787 | 3.7x faster | 1.29x slower |
| 32768 | 1.1521 | 0.9322 | 4.1761 | 3.6x faster | 1.24x slower |

At large sizes v0 is about 3.6x faster than our unfused LayerNorm, which is what fusing buys. But it LOSES to PyTorch's `F.layer_norm` at every size (1.1 to 1.5x slower). Effective bandwidth (read x + write y): v0 about 175 GB/s, `F.layer_norm` about 216 to 224 GB/s, T4 peak about 320 GB/s. Timings are medians of 7 repeats on one GPU of one Kaggle session.

**Why v0 is slower: a hypothesis, NOT yet measured.** The likely cause is thread 0's serial final reduction: twice per row, 255 of 256 threads idle at a barrier while thread 0 does 255 dependent additions through shared memory. That is latency the other kernels do not pay. Other candidates I have not ruled out: three passes over the row from global memory, and 256-thread blocks being less well matched to D = 768 than PyTorch's launch shape. Only v1 can tell: v1 changes the reductions and nothing else, so if it closes the gap, the serial loop was the cause; if not, the hypothesis was wrong. **Update after v1 (entry 16):** v1 recovered about 12% of v0's time but did not reach `F.layer_norm`, so the serial reduction was part of the cost, not all of it.
**Questions you should be able to answer.**
1. Why is LayerNorm memory-bound, and how does fusing it into one kernel make it faster?
2. What would go wrong if you removed the second `__syncthreads()` (the one after thread 0 writes `s_mean`)?
3. Why is thread 0 summing 256 partials in a loop slow, and what does a warp shuffle reduction change?

**Break it on purpose.** Delete the first `__syncthreads()` (after `partial[tid] = sum`). Thread 0 can read partials that other threads have not written yet. The result is occasionally wrong (random, hard to reproduce), and `test_matches_F_layer_norm` may pass or fail from run to run. Rerun the test 20 times. This is why GPU races are dangerous.
## 16. Warp shuffles and LayerNorm v1 (`kernels/layernorm_v1.cu`)

**What it does.** Same LayerNorm as v0 (same launch: one block of 256 threads per row, same three passes, same two-pass variance). The only change is how the 256 per-thread partial sums are added up. v0 had thread 0 add all 256 in a serial loop. v1 uses **warp shuffles**.

**What a warp is.** The GPU runs threads in groups of 32 called warps. The 32 threads of a warp execute the same instruction at the same time (lock-step). A block of 256 threads is 8 warps. Thread `t` is in warp `t / 32` and is "lane" `t % 32` of it.

**What a shuffle is.** `__shfl_down_sync(mask, val, offset)` gives lane `i` the value `val` held by lane `i + offset` of the same warp. It moves data register-to-register inside the warp: no shared memory, no `__syncthreads()`. The `_sync` and the mask (`0xffffffff` = all 32 lanes) say which lanes must reach the call; every one of them must, or the result is undefined.

**The reduction, step by step** (`warp_reduce_sum`). Start with 32 values, one per lane. Add the value from lane `i+16` into lane `i`; then from `i+8`; then 4, 2, 1. After 5 steps lane 0 holds the sum of all 32. That is `log2(32) = 5` parallel steps, instead of 31 serial additions, and all 32 lanes are busy.

```
offset 16:  lane0 += lane16, lane1 += lane17, ... lane15 += lane31   (16 additions at once)
offset  8:  lane0 += lane8,  ... lane7 += lane15
offset  4 / 2 / 1: same idea, always halving
result: lane 0 = sum of all 32
```

**Combining the 8 warps** (`block_reduce_sum`), because a shuffle cannot cross warps:
1. every warp reduces its own 32 values with shuffles (in registers);
2. lane 0 of each warp writes the warp sum to `warp_sums[warp]` in shared memory (8 floats);
3. `__syncthreads()`, so all 8 are written;
4. warp 0 reads them (lanes 8 to 31 use 0) and does one more shuffle reduction. Thread 0 gets the block total.

So the serial part of v0 is gone: the only shared memory traffic is 8 floats, and the only barrier is the one that was already needed.

**Why it is designed this way.** I changed only the reduction on purpose. Everything else (block size, three passes over global memory, indexing) is identical to v0, so any speed difference between v0 and v1 can be blamed on the reduction. If v1 is not faster, the hypothesis in entry 15 (serial reduction is the cause) is wrong.

**Shapes.** Same as v0: `(rows, D)` in, `(rows, D)` out; grid `(rows,)`, block `(256,)`; shared memory is now 8 + 2 floats instead of 256 + 2.

**Results on a Tesla T4** (Kaggle, torch 2.11.0+cu130, nvcc 13.0; `bench/results/layernorm_bench_t4_v0_v1.csv`, D = 768, float32). `tests/test_layernorm_v1_kernel.py`: 20 passed in 2.25 s (adds D = 31, 32, 33, 1024 around the warp size, and a check that v1 agrees with v0).

| rows | v0 (ms) | v1 (ms) | F.layer_norm (ms) | unfused (ms) | v1 GB/s | F.layer_norm GB/s |
|---|---|---|---|---|---|---|
| 8192 | 0.2998 | 0.2653 | 0.2372 | 1.0784 | 189.7 | 212.2 |
| 32768 | 1.1782 | 1.0472 | 0.9624 | 4.1707 | 192.2 | 209.2 |

- **v1 vs v0:** v1 is about 12 to 13% faster than v0 at 8192 and 32768 rows (time ratio 1.13 and 1.12 in this run; about 190 to 196 GB/s vs about 168 to 175 GB/s across Kaggle runs). So replacing the serial reduction helps, which supports (but does not prove) the hypothesis in entry 15 that the serial reduction was a real cost.
- **v1 vs `F.layer_norm`, four independent Kaggle runs:** v1 was 1.16x and 1.10x slower at 8192 and 32768 rows in run 1 (CSV not kept), 1.12x and 1.09x in run 2 (`layernorm_bench_t4_v0_v1.csv`), 1.19x and 1.17x in run 3 (`layernorm_bench_t4_v0_v1_rerun.csv`), and 1.17x and 1.19x in run 4 (`layernorm_bench_t4_v0_v1_rerun2.csv`): **about 9 to 19% slower** (range 1.09x to 1.19x). `F.layer_norm` itself varied by about 14% between runs at 32768 rows (0.932, 0.962, 0.904, 0.841 ms), so precise gaps should not be quoted; that variation is a good part of the spread. The v1 gain over v0 was steady at about 12 to 13% (1.13x at both sizes in run 4). **The remaining gap is unexplained.** Candidates, none measured: v1 reads the row from global memory several times (three passes), v1 does no `float4` vectorized loads, and the block shape (256 threads) may not suit D = 768. Fixing the reduction alone was not enough to match PyTorch.
- **v1 vs our unfused LayerNorm:** about 4x faster (4.06x and 3.98x in this run).
- **Not reliable: the 1024-row numbers.** `F.layer_norm` at 1024 rows measured 0.041, 0.048 and 0.033 ms in three different runs, and v1's median (0.0528) is far from its own minimum (0.0400) in this run. Do not quote any 1024-row comparison. The 128-row numbers are all within about 1 ms of launch overhead and show no meaningful difference.
- One GPU model, one Kaggle session per run, 7 repeats each; run-to-run variation is the reason for quoting ranges. The remaining gap is still unexplained.

**Questions you should be able to answer.**
1. What is a warp, and why can `__shfl_down_sync` skip shared memory and `__syncthreads()` inside one?
2. Why do 8 warps still need a shared-memory step? Why is there a barrier before warp 0 reads `warp_sums`?
3. In `warp_reduce_sum`, why is only lane 0's result valid? What do lanes 16 to 31 hold after the first step?

**Break it on purpose.** In `block_reduce_sum`, wrap the `warp_reduce_sum(val)` call in `if (threadIdx.x < 100)`. Warp 3 is then only partly active but still calls the full-mask shuffle: undefined behaviour (wrong sums, or a hang). Or remove the `__syncthreads()` after `warp_sums[warp] = val`: warp 0 may read stale partials, so the result is wrong only sometimes. Run the test several times.
## 17. CUDA attention v0, the naive forward pass (`kernels/attention_v0.cu`)

**What it does.** Computes the core of attention, `softmax(Q K^T / sqrt(Dh) + causal mask) V`, for `q, k, v` of shape `(B, H, T, 64)`, float32, forward only, no dropout. It replaces only the middle of `model/attention.py` (scores, mask, softmax, weights @ V), not the q/k/v/output projections. The PyTorch version in `model/attention.py` is untouched and stays the baseline. Other head sizes and `T > 8192` are rejected with a clear error.

**Why it is designed this way.**
- **One block per (batch, head, query row)**: grid = `B*H*T` blocks of 256 threads. Each query row's softmax is independent of every other row's, so a block needs no cooperation with other blocks. `blockIdx.x` is the row index in memory order, so `row % T` is the query position `i`.
- **The causal mask is "do not compute"**, not "compute and set to -inf": the loops only run over keys `j <= i`.
- **The T x T score matrix never goes to global memory.** One row of scores (`i+1` floats) lives in shared memory while the block works on it. The unfused PyTorch code writes and reads the whole `(B, H, T, T)` matrix several times (scores, scaled, masked, softmax output). Avoiding that is the point of fusion; the benchmark records peak memory to check it rather than assume it.
- **Numerically stable softmax:** find the row max (block reduction), then use `exp(score - max)`. Without it, scores above about 88.7 make `exp` overflow float32 to `inf`, and `inf/inf` is NaN. Division by the sum is delayed to the end: one multiply per output element, not one divide per score.
- **Three phases**, separated by `__syncthreads()`:
  1. thread `t` computes the scores of keys `t, t+256, ...` (each a 64-term dot product with `q`) and the row max;
  2. each thread turns its own scores into `exp(score - max)` and sums them (block reduction);
  3. the 256 threads split the output: thread `t` owns output dim `t % 64` and key group `t / 64` (4 groups). Each accumulates `weight * V[j][d]` over its keys, the 4 partials per dim are added through shared memory, and the result is multiplied by `1/sum`.
- Block reductions reuse the **warp-shuffle pattern from LayerNorm v1** (entry 16), templated on the operation (`SumOp`, `MaxOp`), because attention needs both a max and a sum.

**Shared-memory layout** (dynamic, one allocation per block, floats):

```
| q_s [64] | out_part [4*64] | warp_sums [8] | s_stat [2] | scores [T] |
   query      phase-3 partials   reduction       row max,     one row of
   row                           scratch         1/sum        scores, then
                                                              exp weights
fixed part = 64 + 256 + 8 + 2 = 330 floats (FIXED_SMEM_FLOATS in the code)
```

Total bytes = `(330 + T) * 4`. At T = 1024 that is 5,416 bytes. The default limit per block is 48 KB on NVIDIA GPUs (more needs an opt-in). `MAX_T = 8192` is the explicit cap: `(330 + 8192) * 4 = 34,088` bytes, inside the limit, and the host code raises "sequence length ... too large" beyond it. GPT-2's context is 1024.

**Shapes** (batch B, heads H, tokens T, head dim Dh = 64):

| Tensor | Shape |
|---|---|
| `q`, `k`, `v` in | `(B, H, T, 64)`, contiguous |
| grid | `(B*H*T,)` blocks, 256 threads each |
| scores for one block | `(i+1,)` in shared memory |
| `out` | `(B, H, T, 64)` |

**Why this version is probably slow (hypotheses, not measured; v1 and v2 address each point).**
- **K and V are re-read from global memory for every query row.** Rows `i` and `i+1` of the same head read almost the same keys and values, but blocks share nothing. Arithmetic on the requests: at T = 1024, one head's row `i` requests `(i+1) * 64 * 2` floats of K and V, which summed over `i` is about 67M floats = 268 MB per head, 12.9 GB over the 48 heads of B=4, H=12, against 25 MB if each K and V element were read once. Much of that is served by the GPU's L2 cache, so this is the volume of requests, not measured DRAM traffic.
- **Only one block works on each row**, and rows are very uneven: row 1023 does 1024x the work of row 0. Early rows use few of the 256 threads.
- **Phase 1 is uncoalesced:** each thread reads a full 64-float key row, so neighbouring threads read addresses 256 bytes apart. (Phase 3 is coalesced.)
- No tiling and no tensor cores. v1 will tile K and V so a block handles several query rows per K/V load; v2 will use an online softmax so scores are never held as a full row (removing the `T <= 8192` limit).

**Results on a Tesla T4** (Kaggle, torch 2.11.0+cu130; B = 4, H = 12, Dh = 64, float32, causal; `bench/results/attention_bench_t4_v0.csv`). `tests/test_attention_v0_kernel.py`: 13 passed.

| T | v0 (ms) | unfused PyTorch (ms) | SDPA default (ms) | v0 / unfused | v0 / SDPA |
|---|---|---|---|---|---|
| 256 | 3.52 | 0.671 | 0.220 | 5.2x slower | 16x slower |
| 512 | 13.81 | 2.609 | 0.682 | 5.3x slower | 20x slower |
| 1024 | 54.93 | 10.57 | 2.411 | 5.2x slower | 23x slower |

- **v0 is slower than everything**, about 5x slower than our own unfused PyTorch attention and 16x to 23x slower than SDPA at T = 256 to 1024. It is a baseline, and it is a slow one.
- **Time grows about 4x per doubling of T** at large T (3.92x from 256 to 512, 3.98x from 512 to 1024), as expected from quadratic work.
- **Peak extra memory at T = 1024:** v0 12 MB, SDPA 12 MB, unfused 397 MB (about 33x more than v0). The 12 MB is just the output tensor (4 x 12 x 1024 x 64 x 4 bytes). So fusion does avoid materializing the `(B, H, T, T)` score matrix in global memory even though v0 is slow.
- **Do not quote the T = 128 row for `cuda_v0`:** median 2.32 ms, min 0.94 ms, max 2.50 ms in this run, a median of 1.34 ms in a second run (`attention_bench_t4_v0_v1.csv`), and a median of 2.50 ms (min 1.00 ms) in a third (`attention_bench_t4_v0_v1_v2.csv`). That spread means the measurement is unstable, so no ratio at T = 128 is reported. (The T = 256 to 1024 v0 times reproduced within about 1.5% between the two runs.)
- **Which "SDPA" this is.** On the T4 (sm75) PyTorch's FlashAttention backend is **unavailable** (it needs sm80 or newer), and so is the cuDNN attention backend. The default `F.scaled_dot_product_attention` ran PyTorch's **CUTLASS memory-efficient attention kernel** (`fmha_cutlassF_f32_aligned_64x64_rf_sm75`, backend `EFFICIENT_ATTENTION`); forcing that backend gives the same timing. Every "SDPA" number here is that kernel. It is not FlashAttention, and I will not call it that.
- **The causes of v0's slowness listed below are hypotheses.** I have not profiled v0. Re-reading K and V from global memory for every query row, one query row per block, and uncoalesced K reads all fit the numbers, but nothing here has isolated them. Attention v1 changes the first one on purpose, so measuring v1 tests that hypothesis.

**Questions you should be able to answer.**
1. Why does subtracting the row max not change the softmax result, and what exactly breaks without it (give a score value)?
2. Why is each block's work independent, and why does that let the causal mask be implemented by looping only to `j <= i`?
3. Why is this kernel slow even though it never writes the score matrix to global memory? Name two reasons.

**Break it on purpose.** (a) In phase 2, replace `expf(scores[j] - row_max)` with `expf(scores[j])`: ordinary inputs still pass, but `test_large_magnitude_scores_are_stable` fails with NaN. (b) Change the loop bound `j <= i` to `j < T` in phase 1 and 2: the mask is gone, and `test_causal_future_keys_and_values_do_not_matter` and the comparison with SDPA both fail.

## 18. CUDA attention v1, tiled (`kernels/attention_v1.cu`)

**What it does.** Same function as v0 (entry 17): causal attention core `softmax(Q K^T / sqrt(64) + mask) V` for float32 `(B, H, T, 64)` tensors, forward only, same Python call `attention_v1(q, k, v)`. The difference is how K and V are read. **It is not compiled or run yet, so there are no timings and no speed claim.**

**How tiling works.** v0 gave each query row its own block, and every block streamed the keys and values it needed from global memory. Neighbouring rows read almost the same K and V, but nothing was shared. v1 gives a block **Br = 8 consecutive query rows** and walks through K (then V) in **tiles of Bc = 32 keys**:
1. all 256 threads cooperatively copy one tile of 32 K rows from global to shared memory (coalesced reads);
2. all 8 query rows of the block compute their scores against that same tile from shared memory;
3. next tile.
Each global load of a tile now serves 8 rows instead of 1. Tiles that lie entirely above the causal diagonal of the block's last row are never loaded or computed (the `n_tiles` bound). Inside a diagonal tile the mask is still "do not compute keys `j > i`".

**Thread mapping.** 256 threads = 8 warps; **warp `r` owns query row `i0 + r`**, lane `c` handles key `j0 + c` of the tile (scores) and output dims `c` and `c + 32` (weighted sum over V). Because a warp owns a whole row, the row max and the row sum are warp-shuffle reductions (`__shfl_xor_sync`, which leaves the result in every lane): no block-wide barrier and no shared scratch for them. Lane `c` later reads back exactly the scores it wrote itself, so phase 2 needs no synchronization at all.

**Softmax stays exact (not online).** The block keeps its 8 full score rows in shared memory, subtracts the row max, exponentiates, sums, and normalizes at the end (multiply by `1/sum`). Online softmax (never holding a full row, rescaling as the max changes) is v2. The price of exactness is the shared-memory cost of `8 * T` floats, which limits T.

**Shared-memory layout and byte count** (dynamic, one allocation per block):

```
| q_s [8*64]  | tile [32*65]            | scores [8*T]            |
|  2,048 B    |  8,320 B                |  32 * T bytes           |
   query rows    K tile (stride 65) or     the 8 score rows, row r
                 V tile (stride 64)        starts at r*T
```

Total = 10,368 + 32 T bytes. T = 128: 14,464 B. **T = 1024: 43,136 B.** The default limit per block is 49,152 B (48 KB), so T <= 1212; the code caps at **MAX_T = 1200** (48,768 B, about 384 B of margin) and raises a clear "too large" error above it. T = 1024 (GPT-2's context) is supported.

The K tile has a row stride of **65 floats, not 64**. Lane `c` reads K row `c` at address `c*65 + d`; with stride 64 all 32 lanes would hit the same shared-memory bank at the same `d` (a 32-way bank conflict, so 32x slower reads), with 65 the banks are `(c + d) % 32`, all different. The query row is read at one address by the whole warp (a broadcast, free). V tiles use stride 64 in the same buffer and are read as `tile[jj*64 + lane]`, consecutive addresses across lanes, also conflict-free.

**Why Br = 8 and Bc = 32** (against the 48 KB budget):
- **Bc = 32** = one key per lane, so the K tile is exactly one warp wide. A tile costs `32*65*4 = 8,320 B`. Bc = 64 would cost 16,640 B, which leaves room for only `(49,152 - 2,048 - 16,640) / 32 = 952` score columns: **T = 1024 would not fit**.
- **Br = 8** = one warp per row = 256 threads per block, and 8x reuse of every K/V tile. The scores cost `Br * T * 4` bytes: Br = 16 would need `16 * 1024 * 4 = 65,536 B` for scores alone, which exceeds 48 KB at T = 1024. Br = 8 is the largest power of two that fits T = 1024. Br = 4 would fit longer T (about 2,400) but halves the reuse and leaves only 4 warps per block.
- So (8, 32) is the largest reuse that still supports T = 1024 within 48 KB. It is a choice made on paper; I have not tried other values.

**Shapes.**

| Tensor | Shape |
|---|---|
| `q`, `k`, `v` in | `(B, H, T, 64)`, contiguous |
| grid | `(ceil(T/8), B*H)` blocks, 256 threads each |
| block's query rows | `(8, 64)` in shared memory |
| tile | `(32, 65)` for K, `(32, 64)` for V |
| scores | `(8, T)` in shared memory |
| `out` | `(B, H, T, 64)` |

**Analytical global-memory reads (K and V floats *requested* from global memory), T = 1024, one head.** These are counts of requests derived from the code, not measured DRAM traffic; the L2 cache absorbs some of them in both versions.
- **v0:** row `i` requests `(i+1) * 64 * 2` floats. Summed over all rows: `128 * (1 + 2 + ... + 1024) = 128 * 524,800 = 67,174,400` floats, an average of 65,600 per output row (last row `i = 1023`: 131,072; first row: 128).
- **v1:** the block with rows `8b .. 8b+7` loads `floor((8b+7)/32) + 1` tiles of 4,096 floats (32 K rows + 32 V rows). Summed over the 128 blocks: `2,112 tiles * 4,096 = 8,650,752` floats, an average of 8,448 per output row (last row: 32 tiles * 4,096 / 8 = 16,384).
- Ratio over the whole head: `67,174,400 / 8,650,752 = 7.8x` fewer requests (close to Br = 8; the loss is the partly empty tiles on the diagonal).
- **It is worse for the first rows:** row 0 needs 1 key but its block loads a whole 32-key tile, `4,096 / 8 = 512` floats against v0's 128. Tile granularity wastes work near the start.
- Both versions also read Q (64 floats per row) and write the output (64 floats per row). For comparison, reading every K and V element exactly once per head would be `1024 * 128 = 131,072` floats, so v1 still requests about 66x that, and v0 about 512x. Multiply by `B*H = 48` for the benchmark.

**What could still limit v1's performance** (all hypotheses, none measured):
- **Occupancy:** 43 KB of shared memory per block at T = 1024 means one block (8 warps) per SM on a T4, which is few warps to hide memory latency.
- **No overlap of loading and computing:** each tile is loaded, then a barrier, then computed, then another barrier; nothing is prefetched (no double buffering).
- **Dot product speed:** each FMA reads two values from shared memory (`q` and `k`) and nothing is kept in registers across keys (no register blocking).
- **Load imbalance:** the last blocks of a sequence do up to 32x the tile work of the first ones; the first blocks finish early.
- **Wasted work at the diagonal:** the last tile of each block is partly masked, and lanes with `j > i` idle during phase 1.
- **No tensor cores**, and `expf` plus the 2-pass structure over the scores in shared memory.
- **The T <= 1200 limit:** removing it needs the online softmax of v2, which stops holding full rows.
- Even a fully optimised version has to be compared with PyTorch's CUTLASS memory-efficient kernel (entry 17), which is the SDPA we can actually compare against on this GPU. It is not FlashAttention.

**Results on a Tesla T4** (Kaggle, torch 2.11.0+cu130; B = 4, H = 12, Dh = 64, float32, causal; `bench/results/attention_bench_t4_v0_v1.csv`). `tests/test_attention_v1_kernel.py`: 21 passed, including `test_accepts_longest_allowed_sequence` (T = 1200). The 48,768-byte shared-memory launch at the limit worked on the T4 without any opt-in.

| T | v0 (ms) | **v1 (ms)** | unfused PyTorch (ms) | SDPA, CUTLASS mem-efficient (ms) | v0 / v1 | unfused / v1 | v1 / SDPA |
|---|---|---|---|---|---|---|---|
| 128 | 1.34 (unreliable) | 0.190 | 0.210 | 0.0754 | not quoted | 1.11x | 2.5x slower |
| 256 | 3.552 | 0.616 | 0.685 | 0.230 | 5.8x | 1.11x | 2.7x slower |
| 512 | 13.93 | 2.293 | 2.647 | 0.713 | 6.1x | 1.16x | 3.2x slower |
| 1024 | 55.54 | 10.31 | 10.71 | 2.544 | 5.4x | 1.04x | 4.05x slower |

- **v1 is 5.4x to 6.1x faster than v0** at T = 256 to 1024. That is the effect of reusing each K/V tile for 8 query rows (analytical estimate of the reduction in requests: 7.8x; the measured time ratio is a different quantity and I did not isolate it).
- **v1 is only 1.04x to 1.16x faster than our unfused PyTorch attention**, essentially parity at T = 1024 (10.31 vs 10.71 ms), but uses **12 MB of peak extra memory against 397 MB** (unfused). So v1 is a memory win and roughly a speed tie.
- **v1 is still 2.5x (T = 128), 2.7x (256), 3.2x (512) and 4.05x (1024) slower than PyTorch's CUTLASS memory-efficient SDPA kernel**, and the gap grows with T. That SDPA is `fmha_cutlassF_f32_aligned_64x64_rf_sm75`; **FlashAttention is not available on sm75** and is not the baseline.
- **The causes of the remaining gap are not measured.** Hypotheses: several passes over the score rows in shared memory (scores written, re-read for exp, re-read again for the weighted sum); one warp per query row with no register blocking (2 shared-memory reads per FMA in the dot product); no online softmax, so a whole row of scores must be stored; low occupancy from 43 KB of shared memory per block at T = 1024. I have profiled none of these.
- v1 supports only **T <= 1200**, because whole score rows live in shared memory.
- Timing noise: v1 at T = 256 had a median of 0.616 ms but a minimum of 0.485 ms, so treat that row as approximate.

**Questions you should be able to answer.**
1. Why does processing 8 query rows per block reduce global-memory reads by about 8x, and why is the real ratio (7.8x) slightly lower?
2. What is a bank conflict, and why does a row stride of 65 instead of 64 remove it for the K tile?
3. Why is the maximum T 1200 here but 8192 in v0? What would change that limit?

**Break it on purpose.** (a) Set `K_STRIDE` to `HEAD_DIM` (64): results stay correct, but every K-tile read becomes a 32-way bank conflict, so phase 1 should get slower (measure it on Kaggle; this is a prediction, not a result). (b) Remove the `__syncthreads()` between loading a tile and using it: warps compute on a half-loaded tile, so the output is wrong, but only sometimes. (c) Remove the `j <= limit` check in phase 1: causality breaks and `test_causal_future_keys_and_values_do_not_matter` fails.

## 19. CUDA attention v2: online softmax and register blocking (`kernels/attention_v2.cu`)

**What it does.** Same function as v0 and v1 (entries 17, 18): causal attention core for float32 `(B, H, T, 64)` tensors, forward only, `attention_v2(q, k, v)`. The new things: (1) the softmax is computed **online**, so no score row is ever stored for the whole sequence and the `T <= 1200` limit of v1 disappears; (2) each thread computes a small **patch** of results in registers instead of one number. It built on the first Kaggle attempt and passes all 26 tests; measured results are in "Results on a Tesla T4" below. Before the GPU run, the algorithm and index arithmetic had been checked with a literal CPU transliteration of the kernel (max error against float64 about 4e-7, including the rescale cases).

**Online softmax, derived step by step.** For one query row with scores `s_j`, the exact softmax output is `sum_j exp(s_j - m) v_j / sum_j exp(s_j - m)` with `m = max_j s_j`. We do not know `m` until we have seen every key, but we want to process keys tile by tile. So keep three running quantities for the keys seen so far: `m` (max), `l` (sum of `exp(s - m)`), `O` (sum of `exp(s - m) * v`). When a new tile arrives with tile max `m_t`:

```
m_new = max(m_old, m_t)
alpha = exp(m_old - m_new)                  # <= 1; rescales the OLD sums to the new max
p_j   = exp(s_j - m_new)                    # for the new tile's keys
l     = alpha * l + sum_j p_j
O     = alpha * O + sum_j p_j * v_j
```
and at the end `out = O / l`.

**Why the rescaling is exact (induction).** Claim: after each tile, `l = sum exp(s_j - m)` and `O = sum exp(s_j - m) v_j`, where `m` is the max over all keys seen so far and the sums run over those keys. True after the first tile by definition. If true before a tile, then for an old key `exp(s_j - m_new) = exp(s_j - m_old) * exp(m_old - m_new) = exp(s_j - m_old) * alpha`, so multiplying the old `l` and `O` by `alpha` re-expresses them relative to `m_new`; the new keys are added directly relative to `m_new`. So the claim holds after the tile. After the last tile `m` is the true row max and `l`, `O` are the exact numerators and denominators. (The only differences from the three-pass softmax are floating-point rounding.)

**Worked example** (one query row, 4 keys, 2 tiles of 2; scalar values for readability). Scores `[0, 1 | 3, 2]`, values `[10, 20 | 30, 40]`.
- Exact answer: `m = 3`, weights `exp(s - 3) = [0.049787, 0.135335, 1, 0.367879]`, `l = 1.553002`, numerator `= 0.049787*10 + 0.135335*20 + 1*30 + 0.367879*40 = 47.91975`, output `47.91975 / 1.553002 = 30.85621`.
- Online, tile 1 (`s = [0, 1]`): `m = 1`, `p = [e^-1, 1] = [0.367879, 1]`, `l = 1.367879`, `O = 0.367879*10 + 1*20 = 23.67879`.
- Online, tile 2 (`s = [3, 2]`): `m_new = max(1, 3) = 3`, `alpha = exp(1 - 3) = 0.135335`, `p = [1, e^-1] = [1, 0.367879]`. `l = 0.135335*1.367879 + (1 + 0.367879) = 0.185122 + 1.367879 = 1.553002`. `O = 0.135335*23.67879 + 1*30 + 0.367879*40 = 3.20458 + 30 + 14.71516 = 47.91975`.
- Output `47.91975 / 1.553002 = 30.85621`: identical to the exact answer, and it never needed to know the final max in advance. The old contribution was shrunk by `alpha` exactly when the max grew.

**Edge cases in the code.** A row that has seen nothing has `m = -inf`, `l = O = 0`; computing `exp(-inf - -inf)` would give NaN, so in that case `alpha` is set to 0 (any value works, since `l` and `O` are 0). A masked score is `-inf` and its probability is set to exactly 0 without evaluating `exp`. A row with no unmasked key in a tile keeps its `m` and gets `alpha = 1`. Rows beyond `T` (padding in the last block) just keep `m = -inf` and are never written.

**Thread and register layout.** 256 threads as 16 x 16 (`ty`, `tx`), block = **64 query rows**, tile = **32 keys**.
- **Scores** (64 x 32 per tile): thread `(ty, tx)` computes a **4 x 2 patch**: rows `ty*4 .. ty*4+3`, keys `tx*2, tx*2+1`. 8 accumulators.
- **Output** (64 x 64): thread `(ty, tx)` owns a **4 x 4 patch**: rows `ty*4 .. +3`, dims `tx*4 .. +3`, read from V as one `float4`. 16 accumulators that persist across all tiles.
- **Register blocking = arithmetic intensity.** One step of the dot product loads 4 q values and 2 k values (6 shared-memory loads) for 8 FMAs: 1.33 FMA per load. v1 did 1 FMA per 2 loads (0.5). The P x V step loads 4 probabilities and one `float4` (5 load instructions) for 16 FMAs.
- **Row statistics.** The 16 threads with the same `ty` hold different columns of the same 4 rows, and a half-warp is exactly 16 consecutive lanes, so the tile row max is a 4-step `__shfl_xor_sync` reduction (offsets 8, 4, 2, 1) within a half-warp; all 16 lanes get the answer and keep an identical `m`. The row sum `l` is not reduced per tile: each thread keeps a partial sum over its own columns, rescaled by the same `alpha`, and the 16 partial sums are added once at the end.
- **Registers (measured by `ptxas -v` on the Kaggle build): 191 per thread, 0 bytes of spill stores and loads, 41,600 bytes of shared memory.** My paper estimate of 60 to 80 registers was far too low. The likely reason is that `#pragma unroll` on the 64-step dot-product loop lets the compiler hoist many shared-memory loads ahead of the FMAs, but I did not inspect the SASS to confirm. 256 threads x 191 = 48,896 of the SM's 65,536 registers, so registers alone allow one resident block per SM (a second would need about 97,800).

**Shared-memory layout** (static, fixed size, independent of T):

| Buffer | Floats | Bytes | Why this shape |
|---|---|---|---|
| `q_s` 64 x 65 | 4,160 | 16,640 | row stride 65: the two row groups of a warp read different banks |
| `k_s` 32 x 65 | 2,080 | 8,320 | stride 65: lanes read `(2*tx*65 + d) % 32`, all different |
| `v_s` 32 x 64 | 2,048 | 8,192 | read as `float4` (16 B aligned): conflict-free, half-warp reads 256 contiguous bytes |
| `p_s` 64 x 33 | 2,112 | 8,448 | probabilities of the current tile; stride 33 |
| **total** | **10,400** | **41,600** | under the 48 KB static limit |

**Why Br = 64, Bc = 32, 256 threads** (against the T4's 48 KB per block and its register file): `q_s` dominates (16.6 KB), so Br = 128 would need about 66 KB in total and does not fit. Bc = 64 would need about 66 KB too (K, V and P tiles all double). So 64 x 32 is the largest tile pair that fits in 48 KB with these buffers. 16 x 16 threads give each thread a 4 x 2 score patch and 4 x 4 output patch; fewer threads per row group would mean more registers per thread. Bc = 16 would shrink shared memory but double the number of rescalings and barriers per key. **These choices are made on paper; I have not tried other values, and they are untuned.**

**Why v2 has no T limit.** Nothing a block holds depends on T: one 64 x 32 tile of probabilities (`p_s`), a few running scalars per row in registers, and the output accumulators. v1 held `8 * T` scores per block, which hit the 48 KB wall at `T = 1200`. Remaining limits: head size must be exactly 64; float32 only; `B * H <= 65535` (grid y dimension); `T < 2^31 / 64` (int arithmetic); and in practice GPU memory for q, k, v, out and run time, which grows as `T^2`.

**Other details.** Blocks are launched heaviest first (`row_block = gridDim.x - 1 - blockIdx.x`) because late query rows loop over more tiles; this is a guess about scheduling, not a measured improvement. Tiles entirely above the causal diagonal of the block's last row are skipped; inside the diagonal tiles the mask is applied per element.

**Shapes.**

| Tensor | Shape |
|---|---|
| `q`, `k`, `v` in | `(B, H, T, 64)`, contiguous |
| grid | `(ceil(T/64), B*H)` blocks, 256 threads |
| per block, per tile | scores 64 x 32 (registers), probabilities `p_s` 64 x 33 (shared) |
| `out` | `(B, H, T, 64)` |

**What could still limit v2's performance** (hypotheses; nothing here is measured):
- **Occupancy (hypothesis, not measured):** by arithmetic, 191 registers x 256 threads and 41.6 KB of shared memory per block both point to one resident block (8 warps) per SM, which is little to hide memory latency; Nsight Compute would confirm the achieved occupancy.
- **No overlap of loads and compute:** each tile is loaded, then a barrier, scored, a second barrier, multiplied, so memory latency is exposed (no double buffering, no `cp.async`; Turing has no `cp.async` hardware path anyway).
- **Two barriers per tile and a shuffle reduction per row per tile** (4 rows x 4 steps), plus 8 `expf` calls per thread per tile.
- **Probabilities go through shared memory** (written by the score owner, read by the output owner), including a 2-way bank conflict on the `p_s` writes.
- **Accurate `expf` (not `__expf`)** was chosen to keep 1e-4 accuracy; the fast intrinsic would be quicker.
- **Diagonal tiles are half masked**, and blocks near the end of a sequence do far more work than blocks near the start.
- **No tensor cores** (the T4 has them for fp16, not fp32) and everything in float32, so the CUDA cores' FP32 rate is the ceiling. For scale only: the causal attention work at B = 4, H = 12, T = 1024 is about 6.44 GFLOP, so the measured v1 (10.31 ms) ran at about 0.63 TFLOP/s and PyTorch's CUTLASS kernel (2.54 ms) at about 2.5 TFLOP/s; the T4's nominal FP32 peak is about 8 TFLOP/s (spec sheet figure, not measured here).

**Results on a Tesla T4** (Kaggle, torch 2.11.0+cu130, nvcc 13.0; B = 4, H = 12, Dh = 64, float32, causal; `bench/results/attention_bench_t4_v0_v1_v2.csv`). `tests/test_attention_v2_kernel.py`: **26 passed** at tolerance 1e-4 (including T = 2048 and 4096 against SDPA, v2 vs v1 up to T = 1200, and both forced-rescale cases). Median ms per call:

| T | v0 | v1 | **v2** | unfused PyTorch | SDPA (CUTLASS mem-efficient) | v1 / v2 | unfused / v2 | v2 / SDPA |
|---|---|---|---|---|---|---|---|---|
| 128 | 2.50 (unreliable) | 0.1585 | 0.0875 | 0.2001 | 0.0768 | 1.8x | 2.3x | 1.14x slower |
| 256 | 3.537 | 0.5668 | 0.2456 | 0.675 | 0.2187 | 2.3x | 2.7x | 1.12x slower |
| 512 | 13.89 | 2.213 | 0.7686 | 2.601 | 0.675 | 2.9x | 3.4x | 1.14x slower |
| 1024 | 55.09 | 9.893 | 2.740 | 10.50 | 2.384 | 3.6x | 3.8x | 1.15x slower |
| 2048 | 219.4 | n/a (T limit) | 10.42 | 41.36 | 9.156 | n/a | 4.0x | 1.14x slower |
| 4096 | 948.7 | n/a (T limit) | 42.82 | 180.0 | 37.06 | n/a | 4.2x | 1.16x slower |

- **v2 vs v1:** v2 is 1.8x, 2.3x, 2.9x and 3.6x faster at T = 128, 256, 512, 1024. v1 cannot run above T = 1200; v2 runs at every T tested.
- **v2 vs v0:** about 20x to 22x faster at T = 1024 to 4096 (55.1 to 2.74 ms, 219 to 10.4 ms, 949 to 42.8 ms).
- **v2 vs our unfused PyTorch attention:** 2.3x to 4.2x faster (T = 1024: 10.50 vs 2.74 ms; T = 4096: 180.0 vs 42.8 ms).
- **v2 vs PyTorch's CUTLASS memory-efficient SDPA: 1.12x to 1.16x SLOWER at every T** (T = 1024: 2.74 vs 2.38 ms; T = 4096: 42.8 vs 37.1 ms). The ratio is flat across T, which suggests a constant-factor gap rather than a scaling problem, **but the cause is not measured.** This SDPA is `fmha_cutlassF_f32_aligned_64x64_rf_sm75`, a float32 kernel on CUDA cores, the same arithmetic class as v2; it is not FlashAttention (unavailable on sm75). No fp16 or tensor-core path was tested, so nothing here says how v2 compares with those.
- **Scaling:** v2 time grows about 3.8x (1024 to 2048) and 4.1x (2048 to 4096) per doubling of T, consistent with quadratic work.
- **Memory (peak extra):** T = 4096: v2 48 MB vs 6,208 MB for the unfused version (129x less); T = 2048: 24 MB vs 1,564 MB (65x less). The 48 MB is the output tensor only.
- **Not reliable:** v0 at T = 128 (median 2.50 ms, min 1.00 ms). v1 at T = 256 and 512 has medians 17% and 9% above their minima, so those rows are approximate.
- **Why v2 got faster than v1 is not isolated.** Candidates (hypotheses): register blocking (higher FMA per shared-memory load), no passes over stored score rows, bigger tiles, heaviest-blocks-first order. I did not run an ablation.
**Questions you should be able to answer.**
1. In the worked example, why is `alpha = exp(m_old - m_new)` applied to both `l` and `O`, and what would the output be if you applied it to only one?
2. Why does v2 have no maximum T from shared memory while v1 does? What is the largest per-block buffer that still depends on the sequence?
3. Why does giving each thread a 4 x 2 patch of scores increase the FMAs per shared-memory load, and what does it cost in registers?

**Break it on purpose.** (a) Delete the line `for e... o[r][e] *= alpha[r]` (the output rescale) but keep the rescale of `l`: the result is correct whenever the row max never changes after the first tile, and wrong exactly in the `test_rescale_when_a_later_tile_has_much_larger_scores` case. (b) Replace `alpha = ... expf(m[r] - m_new)` by `1.0f`: same symptom. (c) Remove the `m[r] == -INFINITY` guard: padding rows and the first tile produce NaN in `alpha` and the NaNs reach the output.
## 20. Wiring the kernels into the model (`model/fast.py`, `bench/bench_model.py`, `bench/profile_gpu.py`)

**What it does.** `use_cuda_kernels(model, layernorm=True, attention=True)` converts an existing `GPTModel` in place so that its 25 LayerNorms use the LayerNorm v1 kernel and its 12 attention layers use the attention v2 kernel for the core (`softmax(Q K^T / sqrt(64) + causal mask) V`). The Linear layers (q/k/v/output projections, feed-forward, output head), GELU, embeddings and residual adds stay plain PyTorch. `use_baseline(model)` converts back. Each part can be switched separately (`attention=False` gives the LayerNorm-only ablation). **The baseline classes in `model/` are untouched and remain the default. Nothing in this entry has run on a GPU yet; there are no measured numbers.**

**How conversion works.** `CudaLayerNorm` and `CudaMultiHeadAttention` are *subclasses* of the baseline classes that add no attributes. Conversion changes each matching module's `__class__` in place. The module keeps the same Parameter objects, the same child modules and the same attribute names (`scale`, `shift`; `W_query`, `W_key`, `W_value`, `out_proj`), so:
- `state_dict()` is identical before and after (same keys, same order, same tensors; tested), and the same GPT-2 weights load into a converted model unchanged;
- anything the kernel path does not support falls back to `super().forward(...)`, i.e. the baseline code, with no error. The kernel is used only for float32 CUDA tensors (LayerNorm: any shape; attention: input `(B, T, d_in)`, `head_dim == 64`, `B * heads <= 65535`, `return_weights=False`). CPU tensors, float16/float64, other head sizes and `return_weights=True` run the baseline.

**The attention path, step by step** (shapes for batch B, tokens T, d = 768, H = 12, hd = 64): `x (B,T,768)` -> three `nn.Linear` calls -> split heads and `.contiguous()` to `q, k, v (B,H,T,64)` -> kernel -> `ctx (B,H,T,64)` -> `transpose(1,2).reshape(B,T,768)` -> `out_proj`. The `.contiguous()` copies of q, k, v are an extra cost the isolated kernel benchmark did not include; they will show up in the model benchmark.

**Limits.**
- **Inference only.** The kernels have no backward pass and no dropout. On the kernel path, a clear `RuntimeError` is raised if autograd would need gradients (grad mode on and the input or any parameter has `requires_grad=True`) or if the module is in training mode with dropout > 0. Note that parameters require grad by default, so a converted model on the GPU needs `torch.no_grad()` or `torch.inference_mode()`; `generate()` already uses `no_grad`. On fallback paths autograd and dropout work as before.
- float32 only, head size 64 only, forward only. No fp16 or tensor-core path was written or tested.
- Conversion is by class swap, so a model should not be converted while another thread is running it.

**Shapes.** Same as the baseline model: ids `(B, T)` -> logits `(B, T, 50257)`.

**Why the profile changes (CPU profile replaced).** `bench/profile_cpu.py` (entry 14) ranked operations by CPU time. A GPU has far more arithmetic throughput relative to memory bandwidth and runs different libraries, so that ranking cannot be used to choose kernels for a GPU. **`bench/profile_gpu.py` replaces it for kernel prioritization**: it profiles the baseline model on the GPU (B = 4, T = 1024) and reports the share of CUDA kernel time by operation type (linear/matmul, attention core, LayerNorm, GELU, other), plus the Amdahl bound below.

**Amdahl's law, stated before any result.** If a fraction `f` of the run time is made `s` times faster and the rest is unchanged, the end-to-end speedup is `1 / ((1 - f) + f / s)`. Even with `s = infinity` it cannot exceed `1 / (1 - f)`. Here `f` = (LayerNorm share) + (attention-core share). The Linear layers are untouched, so their share caps the gain. The measured end-to-end speedup must therefore be below `1 / (1 - f)` computed from the measured profile; if it is not, something in the measurement is wrong.

**A prior estimate, made BEFORE the GPU profile exists** (so it can be checked, and I should not be surprised either way). Inputs: (a) measured in isolation on the T4 at exactly the model's shape (B = 4, H = 12, T = 1024), the unfused attention core takes 10.50 ms per layer, so 126 ms for 12 layers; (b) the unfused LayerNorm: about 0.15 ms at 1024 rows and 1.08 ms at 8192 rows, so I interpolated about 0.55 ms at 4096 rows, 14 ms for 25; (c) the Linear layers need about 1,012 GFLOP at B = 4, T = 1024, and I **assumed** the T4 sustains 3 to 5 TFLOP/s in fp32 (not measured) giving 200 to 340 ms; (d) GELU and everything else: a rough guess of about 60 ms. That gives a baseline forward of about 400 to 535 ms, an attention-core share of about 24 to 32%, a LayerNorm share of about 3%, an Amdahl upper bound of about **1.35x to 1.54x**, and, using the measured per-kernel speedups (attention v2 3.83x, LayerNorm 4.0x versus the unfused versions), a predicted end-to-end speedup of about **1.24x to 1.35x** (before subtracting the cost of the extra `.contiguous()` copies). The GEMM rate and the guess for GELU/other are the weak points; the real profile will replace them. The honest expectation is that the end-to-end gain is modest: the model is mostly Linear layers, which our kernels do not touch.

**What the benchmarks will and will not show.**
- `bench/bench_model.py` will show: forward latency, peak extra memory and tokens/s at batch 1 and 4, T = 128, 512, 1024 for baseline, LayerNorm-only, attention-only and both (so the ablation shows how much each kernel contributes, and whether it matches the Amdahl prediction), the largest logit difference vs the baseline at each shape, and greedy generation speed for 64 new tokens with the existing `generate()`.
- It will NOT show: training speed (forward-only kernels), accuracy on real text (the tests check generation with real weights), a KV-cache decode (this `generate()` re-runs the full window each step, so each step is a full forward pass), fp16 or tensor-core speed, or any other GPU than the one in the Kaggle session. Short-prompt generation runs small forwards where kernel-launch overhead may dominate, which is why a 512-token prompt is also measured.
- Latencies come from one Kaggle session; earlier runs of the same benchmarks varied by up to about 14% between sessions (LayerNorm), so differences of a few percent are not meaningful.

**Status.** `tests/test_model_fast_kernel.py`: 10 CPU-capable tests pass locally (conversion swaps the right modules and reverses, state_dict keys and tensors and Parameter identities unchanged, CPU fallback is bit-identical, autograd and dropout keep working on the fallback, `return_weights` fallback, the error checks); 29 GPU tests are written (converted logits vs baseline at T = 1, 64, 1000, 1024, batch 1 and 4, for each of layernorm-only / attention-only / both, tolerance 1e-3 with the reasoning in the file; a test that both kernels are really called; the autograd and training errors; fallbacks for head_dim 16, float64 and `return_weights`; greedy generation of 30 tokens with the real GPT-2 weights must equal the baseline's tokens). The Kaggle runner downloads and SHA-256-verifies the weights first and stops with a FAILED line if it cannot. **None of the GPU tests or benchmarks has run yet.**

**Questions you should be able to answer.**
1. Why does swapping `__class__` keep `state_dict()` identical, and why would building new modules and copying weights be riskier?
2. If LayerNorm and attention together are 30% of GPU time, what is the largest end-to-end speedup possible from speeding them up, and what is it if attention gets 4x and LayerNorm 4x?
3. Why must a converted model be run under `torch.no_grad()` on the GPU, and why is the CPU path allowed to keep autograd?

**Break it on purpose.** (a) In `CudaMultiHeadAttention.forward`, remove `.contiguous()` after `_split_heads`: the extension rejects non-contiguous tensors with a clear error. (b) Make `_kernel_applies` always return `False` in `CudaLayerNorm`: every test still passes (the fallback is exact) but `test_the_kernels_really_run_on_cuda_inputs` fails, which is the point of that test: a silent fallback would make the benchmark measure nothing. (c) Call a converted model on the GPU without `torch.no_grad()`: the forward-only error appears immediately.
## 21. Step 9 results on the T4 and cross-checks (open questions included)

All numbers are from `bench/results/model_bench_t4.csv`, `profile_gpu_t4.csv` (+ `.meta.json`) and the rerun CSVs of the kernel benchmarks, one Kaggle session on a Tesla T4 (torch 2.11.0+cu130, fp32). I recomputed every ratio below from the CSVs.

**Correctness.** The largest absolute logit difference against the baseline is 3.05e-4 over all configurations (test tolerance 1e-3). Greedy generation produced identical tokens in both runs (prompt 4 and prompt 512, random weights). 134 GPU kernel tests passed (13 + 21 + 26 + 15 + 20 + 39).

**End-to-end forward pass, B = 4, T = 1024** (median): baseline 448.6 ms, LayerNorm-only 437.3 ms (1.026x), attention-only 358.7 ms (1.251x), both 350.9 ms (**1.278x**). The prior estimate (entry 20) was 1.24x to 1.35x with an Amdahl bound of 1.35x to 1.54x. The measurement fell **inside the range but below the profile-based prediction of 1.357x** (upper bound from that profile 1.551x). At other shapes the gain with both kernels is smaller: 1.035x at B = 4, T = 128; 1.155x at B = 4, T = 512; 1.093x, 1.128x and 1.249x at B = 1, T = 128, 512, 1024. Peak extra memory is the same for all four configurations (798 MB at B = 4, T = 1024) because the baseline's score matrices are freed layer by layer, so the full-model peak is dominated by the logits and activations; this benchmark does not show a memory benefit.

**Cross-check against the microbenchmarks.**
- Attention: 12 layers x (unfused 10.49 ms - v2 2.73 ms) = 93.1 ms expected saving; measured (baseline - attention_only) 89.9 ms, 3.4% less.
- LayerNorm: 25 x (unfused - v1) at 4096 rows, linearly interpolated between the 1024-row (0.1015 ms) and 8192-row (0.8262 ms) differences = 0.412 ms each, 10.3 ms expected; measured 11.3 ms, 9.3% more. (An earlier estimate of about 14 ms in conversation came from my entry-20 prior, 25 x 0.55 ms; the interpolation on the actual benchmark rows gives 10.3 ms.) The interpolation is rough, and the 1024-row benchmark rows are noisy.
- Sum of the two measured savings 101.1 ms vs measured saving with both kernels 97.6 ms; they are close, not identical, which is expected from noise and from the shared `.contiguous()` copies.

**Where we lose (computed).** Attention v2 vs the default `F.scaled_dot_product_attention` (PyTorch's CUTLASS memory-efficient fp32 kernel; FlashAttention is not available on sm75, so it is NOT the baseline): 2.733 vs 2.384 ms at T = 1024 (1.146x slower) and 42.70 vs 36.95 ms at T = 4096 (1.156x slower); 1.12x to 1.16x slower at every T from 128 to 4096. LayerNorm v1 reaches 202.9 GB/s vs 238.9 GB/s for `F.layer_norm` at 32768 rows (15.1% lower bandwidth, 1.178x the time) and 199.8 vs 234.6 at 8192 rows (14.8% lower, 1.174x the time). The causes are not measured.

**Noisy rows (keep the caveats).** LayerNorm at 1024 rows (`F.layer_norm` measured 0.041, 0.048, 0.033, 0.040, 0.047, 0.036 ms across runs) and attention v0 at T = 128 (median 2.07 ms, min 1.51 ms, max 2.50 ms in this run) are unreliable.

**Open questions (nothing here is resolved).**
1. **The GPU profile does not reconcile with wall time.** `profile_gpu_t4.meta.json` reports 516.5 ms attributed and 928.9 ms of "all kernel" time per forward, both larger than the measured 448.6 ms baseline wall time, and its top-kernels list contains `scope:attention`, `scope:feed_forward`, `scope:output_head`, `scope:gelu`, `scope:layernorm` entries, which look like profiler ranges (our named scopes) counted as kernels. So the shares (LayerNorm 3.4%, attention core 32.1%) are approximate, and the 1.357x Amdahl prediction and 1.551x bound inherit that error. I do not know the cause. Cheap fixes to try later, NOT done in this commit: exclude events whose name starts with `scope:` and any non-kernel ranges (`record_function`) from the kernel totals, and print the attributed total next to the measured wall time inside `profile_gpu.py`, failing if it exceeds wall time by more than a few percent.
2. **Generation speedup of 1.46x at prompt 4 vs 1.09x for a single forward at B = 1, T = 128.** UNTESTED HYPOTHESIS: at tiny T the run is dominated by CPU kernel-launch overhead, and our fused kernels replace many small PyTorch ops by a few launches. Possible tests (not run): count CUDA kernel launches per forward for baseline vs both, or compare with CUDA graphs. Also, `generate()` has no KV cache and re-runs the whole window every step, so this is NOT a realistic inference-speedup claim. At prompt 512 the generation gain is 1.14x.
3. Why v2 is 12 to 16% slower than the CUTLASS kernel, and why v1 LayerNorm is about 9 to 19% slower than `F.layer_norm`: unmeasured. Occupancy of v2 (191 registers) is a hypothesis; Nsight Compute has not been run.
4. Whether results transfer to other GPUs: unknown; only a T4 was tested.

**Questions you should be able to answer.**
1. The kernels' isolated speedups are 3.8x (attention) and 4.2x (LayerNorm), yet the model only got 1.28x. Show the arithmetic with the profile shares.
2. Why is the profile shares' reliability limited by the fact that attributed time exceeds wall time?
3. Why is the 1.46x generation gain not evidence that the kernels make real inference 1.46x faster?

**Break it on purpose.** In `profile_gpu.py`, skip events named `scope:*` and compare the attributed total against 448.6 ms: if the total drops below wall time, double counting of ranges was (part of) the problem.