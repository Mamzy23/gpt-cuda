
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
