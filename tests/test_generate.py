import torch

from model.generate import generate
from tests.test_gpt import SMALL, load_reference, make_pair


class FixedLogits(torch.nn.Module):
    """Stub 'model' that always predicts the same distribution, so sampling
    statistics can be checked against exact probabilities."""

    def __init__(self, logits):
        super().__init__()
        self.cfg = {"context_length": 8}
        self.logits = torch.tensor(logits)

    def forward(self, ids):
        B, T = ids.shape
        return self.logits.expand(B, T, -1)


def test_greedy_shape_and_determinism():
    ours, _ = make_pair()
    prompt = torch.randint(0, 300, (2, 5))
    a = generate(ours, prompt, max_new_tokens=7)
    b = generate(ours, prompt, max_new_tokens=7)
    assert a.shape == (2, 12)
    assert torch.equal(a, b)
    assert torch.equal(a[:, :5], prompt)  # prompt is kept unchanged


def test_greedy_matches_reference_generate():
    ours, ref = make_pair(seed=3)
    prompt = torch.randint(0, 300, (2, 5))
    expected = load_reference().generate_text_simple(
        ref, prompt, max_new_tokens=10, context_size=SMALL["context_length"]
    )
    assert torch.equal(generate(ours, prompt, max_new_tokens=10), expected)


def test_prompt_longer_than_context_is_cropped_not_crashing():
    ours, ref = make_pair(seed=4)
    prompt = torch.randint(0, 300, (1, 40))  # context_length is 32
    expected = load_reference().generate_text_simple(
        ref, prompt, max_new_tokens=5, context_size=SMALL["context_length"]
    )
    assert torch.equal(generate(ours, prompt, max_new_tokens=5), expected)


def test_top_k_1_is_greedy_even_with_temperature():
    ours, _ = make_pair(seed=5)
    prompt = torch.randint(0, 300, (2, 4))
    g = torch.Generator().manual_seed(0)
    sampled = generate(ours, prompt, 6, temperature=2.0, top_k=1, generator=g)
    assert torch.equal(sampled, generate(ours, prompt, 6))


def test_sampling_is_reproducible_with_a_seed_and_varies_across_seeds():
    # Flat logits: every token equally likely, so different seeds must differ.
    stub = FixedLogits([0.0] * 50)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    run = lambda s: generate(stub, prompt, 20, temperature=1.0,
                             generator=torch.Generator().manual_seed(s))
    assert torch.equal(run(1), run(1))
    assert not torch.equal(run(1), run(2))

def test_sampling_frequencies_match_softmax_probabilities():
    stub = FixedLogits([2.0, 1.0, 0.0, -1.0])
    prompt = torch.zeros(4000, 1, dtype=torch.long)  # 4000 independent draws in one batch
    out = generate(stub, prompt, 1, temperature=1.0, generator=torch.Generator().manual_seed(0))
    freq = torch.bincount(out[:, 1], minlength=4) / 4000
    expected = torch.softmax(torch.tensor([2.0, 1.0, 0.0, -1.0]), 0)
    torch.testing.assert_close(freq, expected, atol=0.03, rtol=0)


def test_low_temperature_sharpens_and_high_temperature_flattens():
    stub = FixedLogits([2.0, 1.0, 0.0, -1.0])
    prompt = torch.zeros(2000, 1, dtype=torch.long)
    g = lambda: torch.Generator().manual_seed(0)
    cold = generate(stub, prompt, 1, temperature=0.1, generator=g())[:, 1]
    hot = generate(stub, prompt, 1, temperature=10.0, generator=g())[:, 1]
    assert (cold == 0).float().mean() > 0.99  # almost always the argmax
    assert (hot == 0).float().mean() < 0.35  # close to uniform (0.25)


def test_top_k_never_samples_outside_the_k_best():
    stub = FixedLogits([2.0, 1.0, 0.0, -1.0])
    prompt = torch.zeros(2000, 1, dtype=torch.long)
    out = generate(stub, prompt, 1, temperature=5.0, top_k=2,
                   generator=torch.Generator().manual_seed(0))[:, 1]
    assert set(out.tolist()) == {0, 1}  # both allowed tokens appear, nothing else


def test_eos_stops_generation_early():
    stub = FixedLogits([0.0, 5.0, 0.0, 0.0])  # greedy always picks token 1
    out = generate(stub, torch.zeros(1, 1, dtype=torch.long), 10, eos_id=1)
    assert out.tolist() == [[0, 1]]  # stopped right after the first new token


def test_finished_rows_are_padded_with_eos_while_others_continue():
    class TwoRows(FixedLogits):
        # row 0 predicts token 1 (= eos), row 1 never does
        def forward(self, ids):
            lg = torch.zeros(ids.shape[0], ids.shape[1], 4)
            lg[0, :, 1] = 5.0
            lg[1, :, 2] = 5.0
            return lg

    out = generate(TwoRows([0.0]), torch.zeros(2, 1, dtype=torch.long), 3, eos_id=1)
    assert out.tolist() == [[0, 1, 1, 1], [0, 2, 2, 2]]
