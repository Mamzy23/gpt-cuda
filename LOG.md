
## Session 1 (2026-12-04)
**Done**
- Rewrote CLAUDE.md for the build-first workflow; added LEARN.md.
- Kept the hand-built regex tokenizer as `model/simple_tokenizer.py` (learning reference).
- Added `model/tokenizer.py` (GPT-2 BPE via tiktoken) and `model/dataloader.py` (sliding-window dataset + DataLoader), each with pytest tests and a LEARN.md entry.
- `pytest`: 16 passed (CPU).

**Broken / open**
- Nothing broken. The tokenizer is tested against known GPT-2 ids and raw tiktoken, not against the reference's own BPE implementation (reference/ch02/02_bonus_bytepair-encoder), since that one may need downloads.
- Student has not yet answered the LEARN.md questions for entries 1 and 2.

**Next goal:** step 2, token + positional embeddings (`model/embeddings.py`) with a shape test.

## Session 2 (2026-12-04)
**Done**
- Step 2: `model/embeddings.py` (`GPTEmbeddings`: token + learned position embeddings + dropout), `tests/test_embeddings.py` (7 tests), LEARN.md entry 3 with real shapes.
- `pytest`: 23 passed (CPU).

**Broken / open**
- Nothing broken. The reference comparison reuses the reference's `tok_emb`/`pos_emb` modules with copied weights and repeats its forward lines, because the reference computes embeddings inline in `GPTModel.forward` and has no separate module. So it checks our wiring, not independent math. The manual table-lookup test is the independent check.
- Student has not yet answered the LEARN.md questions for entries 1-3.

**Next goal:** step 3, self-attention with causal mask and multi-head attention (`model/attention.py`).