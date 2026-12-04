"""Sliding-window dataset for next-token prediction.

Language-model training turns one long stream of token ids into many
(input, target) pairs. Take a window of `max_length` ids as the input; the
target is the SAME window shifted one position to the right:

    ids:     [ 10  20  30  40  50  60 ]
    input:   [ 10  20  30  40 ]          (max_length = 4)
    target:  [     20  30  40  50 ]

So at every position t the model must predict target[t] = input[t+1],
i.e. "given everything up to here, what comes next?".
"""

import torch
from torch.utils.data import DataLoader, Dataset

from model.tokenizer import Tokenizer


class GPTDataset(Dataset):
    def __init__(self, token_ids: list[int], max_length: int, stride: int) -> None:
        if max_length < 1 or stride < 1:
            raise ValueError("max_length and stride must be >= 1")
        # A window needs max_length inputs + 1 extra token for the last target.
        if len(token_ids) < max_length + 1:
            raise ValueError(
                f"need at least max_length + 1 = {max_length + 1} tokens, got {len(token_ids)}"
            )
        # One int64 tensor for the whole corpus. Windows are views into it,
        # so overlapping windows (stride < max_length) cost no extra memory.
        # int64 because nn.Embedding and cross_entropy expect Long indices.
        self.ids = torch.tensor(token_ids, dtype=torch.long)
        self.max_length = max_length
        self.stride = stride
        # Last legal window start s satisfies s + max_length + 1 <= len(ids).
        self._num_windows = (len(token_ids) - max_length - 1) // stride + 1

    def __len__(self) -> int:
        return self._num_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= idx < self._num_windows:
            raise IndexError(idx)
        start = idx * self.stride
        x = self.ids[start : start + self.max_length]
        y = self.ids[start + 1 : start + self.max_length + 1]
        return x, y


def create_dataloader(
    text: str,
    batch_size: int,
    max_length: int,
    stride: int,
    shuffle: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Tokenize `text` with GPT-2 BPE and batch it into (B, max_length) pairs."""
    token_ids = Tokenizer().encode(text)
    dataset = GPTDataset(token_ids, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
