from pathlib import Path

import pytest
import torch

from model.dataloader import GPTDataset, create_dataloader
from model.tokenizer import Tokenizer

VERDICT = Path(__file__).parents[1] / "reference/ch02/01_main-chapter-code/the-verdict.txt"


def test_target_is_input_shifted_by_one():
    ds = GPTDataset(list(range(10)), max_length=4, stride=4)
    x, y = ds[0]
    assert x.tolist() == [0, 1, 2, 3]
    assert y.tolist() == [1, 2, 3, 4]


def test_window_count_and_content_match_brute_force():
    ids = list(range(23))
    for max_length, stride in [(4, 1), (4, 2), (4, 4), (5, 3), (22, 1)]:
        ds = GPTDataset(ids, max_length, stride)
        # Independent expectation: every start s with s + max_length + 1 <= len.
        starts = [s for s in range(0, len(ids), stride) if s + max_length + 1 <= len(ids)]
        assert len(ds) == len(starts)
        for i, s in enumerate(starts):
            x, y = ds[i]
            assert x.tolist() == ids[s : s + max_length]
            assert y.tolist() == ids[s + 1 : s + max_length + 1]


def test_stride_equal_to_max_length_gives_disjoint_inputs():
    ds = GPTDataset(list(range(21)), max_length=4, stride=4)
    seen = [t for i in range(len(ds)) for t in ds[i][0].tolist()]
    assert len(seen) == len(set(seen))


def test_dtype_is_long():
    x, y = GPTDataset(list(range(10)), 4, 1)[0]
    assert x.dtype == torch.long and y.dtype == torch.long


def test_too_short_raises():
    with pytest.raises(ValueError):
        GPTDataset([1, 2, 3, 4], max_length=4, stride=1)  # needs 5 tokens
    GPTDataset([1, 2, 3, 4, 5], max_length=4, stride=1)  # exactly enough: ok


def test_index_out_of_range():
    ds = GPTDataset(list(range(10)), 4, 4)
    with pytest.raises(IndexError):
        ds[len(ds)]


@pytest.mark.skipif(not VERDICT.exists(), reason="reference text not available")
def test_dataloader_batch_shapes_on_real_text():
    text = VERDICT.read_text(encoding="utf-8")
    dl = create_dataloader(text, batch_size=8, max_length=4, stride=4, shuffle=False)
    x, y = next(iter(dl))
    assert x.shape == (8, 4) and y.shape == (8, 4)
    # First batch row 0 must be the first 4 BPE ids of the text.
    ids = Tokenizer().encode(text)
    assert x[0].tolist() == ids[:4]
    assert y[0].tolist() == ids[1:5]
    # No shuffle + stride == max_length: row 1 starts right where row 0 ended.
    assert x[1].tolist() == ids[4:8]
