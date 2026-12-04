import ast
import hashlib
from pathlib import Path

import numpy as np
import pytest
import requests
import torch
from safetensors.torch import save_file

import model.load_weights as lw
from model.gpt import GPT_CONFIG_124M, GPTModel
from model.load_weights import DEFAULT_PATH, GPT2_SHA256, load_gpt2_weights, sha256_of
from tests.test_gpt import SMALL, load_reference

ROOT = Path(__file__).parents[1]
REF_GENERATE = ROOT / "reference/ch05/01_main-chapter-code/gpt_generate.py"
VERDICT = ROOT / "reference/ch02/01_main-chapter-code/the-verdict.txt"
HAVE_WEIGHTS = DEFAULT_PATH.exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="run download_gpt2() first")


# ------------------------------------------------------------------ download (offline)


class FakeResponse:
    """Just enough of requests.Response. Honors Range; can die after `fail_after` bytes."""

    def __init__(self, payload, headers, fail_after=None):
        start = 0
        self.status_code = 200
        if "Range" in headers:
            start = int(headers["Range"].split("=")[1].rstrip("-"))
            self.status_code = 206
        self.body = payload[start:]
        self.fail_after = fail_after

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        step = 100
        for i in range(0, len(self.body), step):
            if self.fail_after is not None and i >= self.fail_after:
                raise requests.ConnectionError("connection dropped")
            yield self.body[i : i + step]


@pytest.fixture
def fake_server(monkeypatch):
    payload = bytes(range(256)) * 10  # 2560 bytes
    monkeypatch.setattr(lw, "GPT2_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(lw, "GPT2_SIZE", len(payload))
    calls = []

    def fake_get(url, headers=None, stream=False, timeout=None):
        calls.append(dict(headers or {}))
        drop = fake_get.drop_first_call_after if len(calls) == 1 else None
        return FakeResponse(payload, headers or {}, fail_after=drop)

    fake_get.drop_first_call_after = None
    monkeypatch.setattr(lw.requests, "get", fake_get)
    return payload, calls, fake_get


def test_sha256_of_known_value(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert sha256_of(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_download_fresh(tmp_path, fake_server):
    payload, calls, _ = fake_server
    dest = tmp_path / "w" / "m.safetensors"
    assert lw.download_gpt2(dest, verbose=False) == dest
    assert dest.read_bytes() == payload
    assert not dest.with_name("m.safetensors.part").exists()


def test_download_resumes_from_partial_file(tmp_path, fake_server):
    payload, calls, _ = fake_server
    dest = tmp_path / "m.safetensors"
    dest.with_name("m.safetensors.part").write_bytes(payload[:1000])
    lw.download_gpt2(dest, verbose=False)
    assert calls == [{"Range": "bytes=1000-"}]  # asked only for the missing part
    assert dest.read_bytes() == payload


def test_download_recovers_from_dropped_connection(tmp_path, fake_server):
    payload, calls, fake_get = fake_server
    fake_get.drop_first_call_after = 800
    dest = tmp_path / "m.safetensors"
    lw.download_gpt2(dest, verbose=False)
    assert dest.read_bytes() == payload
    assert len(calls) == 2 and "Range" in calls[1]


def test_download_rejects_corrupted_data_and_keeps_nothing(tmp_path, fake_server, monkeypatch):
    monkeypatch.setattr(lw, "GPT2_SHA256", "0" * 64)  # server data no longer matches the pin
    dest = tmp_path / "m.safetensors"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        lw.download_gpt2(dest, verbose=False)
    assert not dest.exists()
    assert not dest.with_name("m.safetensors.part").exists()


def test_download_skips_when_valid_file_exists(tmp_path, fake_server):
    payload, calls, _ = fake_server
    dest = tmp_path / "m.safetensors"
    dest.write_bytes(payload)
    lw.download_gpt2(dest, verbose=False)
    assert calls == []


# ------------------------------------------------------------------ loader (synthetic checkpoint)


def fake_checkpoint(cfg, seed=0):
    """Random tensors with the exact names/shapes of OpenAI's (HF-format) GPT-2 file."""
    g = torch.Generator().manual_seed(seed)
    D, V, C = cfg["emb_dim"], cfg["vocab_size"], cfg["context_length"]
    r = lambda *s: torch.randn(*s, generator=g) * 0.02
    ck = {"wte.weight": r(V, D), "wpe.weight": r(C, D),
          "ln_f.weight": 1 + r(D), "ln_f.bias": r(D)}
    for i in range(cfg["n_layers"]):
        h = f"h.{i}."
        ck.update({
            h + "ln_1.weight": 1 + r(D), h + "ln_1.bias": r(D),
            h + "attn.c_attn.weight": r(D, 3 * D), h + "attn.c_attn.bias": r(3 * D),
            h + "attn.c_proj.weight": r(D, D), h + "attn.c_proj.bias": r(D),
            h + "attn.bias": torch.tril(torch.ones(1, 1, C, C)),  # mask buffer, ignored
            h + "ln_2.weight": 1 + r(D), h + "ln_2.bias": r(D),
            h + "mlp.c_fc.weight": r(D, 4 * D), h + "mlp.c_fc.bias": r(4 * D),
            h + "mlp.c_proj.weight": r(4 * D, D), h + "mlp.c_proj.bias": r(D),
        })
    return ck


def reference_params(ck, n_layers):
    """The same tensors in the nested numpy layout the reference loader expects."""
    n = lambda k: ck[k].numpy()
    blocks = []
    for i in range(n_layers):
        h = f"h.{i}."
        blocks.append({
            "attn": {"c_attn": {"w": n(h + "attn.c_attn.weight"), "b": n(h + "attn.c_attn.bias")},
                     "c_proj": {"w": n(h + "attn.c_proj.weight"), "b": n(h + "attn.c_proj.bias")}},
            "mlp": {"c_fc": {"w": n(h + "mlp.c_fc.weight"), "b": n(h + "mlp.c_fc.bias")},
                    "c_proj": {"w": n(h + "mlp.c_proj.weight"), "b": n(h + "mlp.c_proj.bias")}},
            "ln_1": {"g": n(h + "ln_1.weight"), "b": n(h + "ln_1.bias")},
            "ln_2": {"g": n(h + "ln_2.weight"), "b": n(h + "ln_2.bias")},
        })
    return {"wte": n("wte.weight"), "wpe": n("wpe.weight"),
            "g": n("ln_f.weight"), "b": n("ln_f.bias"), "blocks": blocks}


def reference_loader():
    """The reference's own `load_weights_into_gpt`. gpt_generate.py cannot be imported
    (it needs tensorflow), so pull just the two pure numpy/torch functions out of it."""
    tree = ast.parse(REF_GENERATE.read_text(encoding="utf-8"))
    funcs = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in ("assign", "load_weights_into_gpt")]
    ns = {"np": np, "torch": torch}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(REF_GENERATE), "exec"), ns)
    return ns["load_weights_into_gpt"]


def save(tmp_path, ck):
    p = tmp_path / "m.safetensors"
    save_file(ck, str(p))
    return p


def test_loader_matches_reference_loader_on_synthetic_checkpoint(tmp_path):
    ck = fake_checkpoint(SMALL)
    ours = GPTModel(SMALL).eval()
    load_gpt2_weights(ours, save(tmp_path, ck))

    ref = load_reference().GPTModel(SMALL).eval()
    reference_loader()(ref, reference_params(ck, SMALL["n_layers"]))

    ids = torch.randint(0, SMALL["vocab_size"], (2, 12))
    with torch.no_grad():
        torch.testing.assert_close(ours(ids), ref(ids), atol=1e-4, rtol=1e-4)


def test_loader_splits_and_transposes_qkv_correctly(tmp_path):
    ck = fake_checkpoint(SMALL, seed=1)
    m = GPTModel(SMALL)
    load_gpt2_weights(m, save(tmp_path, ck))
    D = SMALL["emb_dim"]
    w = ck["h.1.attn.c_attn.weight"]  # (D, 3D): columns [0:D] q, [D:2D] k, [2D:3D] v
    att = m.trf_blocks[1].att
    assert torch.equal(att.W_query.weight, w[:, :D].T)
    assert torch.equal(att.W_key.weight, w[:, D : 2 * D].T)
    assert torch.equal(att.W_value.weight, w[:, 2 * D :].T)
    assert torch.equal(att.W_key.bias, ck["h.1.attn.c_attn.bias"][D : 2 * D])


def test_loader_keeps_weight_tying(tmp_path):
    m = GPTModel(SMALL)
    load_gpt2_weights(m, save(tmp_path, fake_checkpoint(SMALL)))
    assert m.out_head.weight is m.emb.tok_emb.weight
    assert m.out_head.weight.shape == (SMALL["vocab_size"], SMALL["emb_dim"])


def test_loader_rejects_wrong_shape(tmp_path):
    p = save(tmp_path, fake_checkpoint(SMALL))
    other = {**SMALL, "emb_dim": 32}
    with pytest.raises(ValueError, match="shape"):
        load_gpt2_weights(GPTModel(other), p)


def test_loader_rejects_model_with_fewer_layers_than_checkpoint(tmp_path):
    p = save(tmp_path, fake_checkpoint(SMALL))  # 3 layers
    with pytest.raises(ValueError, match="not used"):
        load_gpt2_weights(GPTModel({**SMALL, "n_layers": 2}), p)


def test_loader_rejects_model_with_more_layers_than_checkpoint(tmp_path):
    p = save(tmp_path, fake_checkpoint(SMALL))
    with pytest.raises(KeyError):
        load_gpt2_weights(GPTModel({**SMALL, "n_layers": 4}), p)


# ------------------------------------------------------------------ real OpenAI weights


@pytest.fixture(scope="module")
def real_models():
    cfg = {**GPT_CONFIG_124M, "drop_rate": 0.0}
    ours = GPTModel(cfg).eval()
    load_gpt2_weights(ours, DEFAULT_PATH)
    ref = load_reference().GPTModel(cfg).eval()
    ck = {k: v for k, v in __import__("safetensors.torch", fromlist=["x"]).load_file(str(DEFAULT_PATH)).items()}
    reference_loader()(ref, reference_params(ck, cfg["n_layers"]))
    return ours, ref


@needs_weights
def test_downloaded_file_matches_pinned_checksum():
    assert sha256_of(DEFAULT_PATH) == GPT2_SHA256


@needs_weights
def test_real_weights_logits_match_reference_loader(real_models):
    ours, ref = real_models
    from model.tokenizer import Tokenizer
    ids = torch.tensor([Tokenizer().encode("Every effort moves you forward, and the")])
    with torch.no_grad():
        a, b = ours(ids), ref(ids)
    torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-4)
    assert torch.equal(a.argmax(-1), b.argmax(-1))


@needs_weights
def test_real_weights_greedy_text_matches_reference(real_models):
    from model.generate import generate
    from model.tokenizer import Tokenizer
    ours, ref = real_models
    ids = torch.tensor([Tokenizer().encode("Every effort moves you")])
    expected = load_reference().generate_text_simple(ref, ids, max_new_tokens=20, context_size=1024)
    got = generate(ours, ids, max_new_tokens=20)
    assert torch.equal(got, expected)


@needs_weights
def test_real_weights_predict_real_text_far_better_than_chance(real_models):
    """Language-model sanity: cross-entropy on real English must be far below ln(50257)=10.8
    (what a model that knows nothing would score)."""
    import torch.nn.functional as F
    from model.tokenizer import Tokenizer
    ours, _ = real_models
    text = VERDICT.read_text(encoding="utf-8")[:2000]
    ids = torch.tensor([Tokenizer().encode(text)[:257]])
    with torch.no_grad():
        logits = ours(ids[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).item()
    print(f"cross-entropy on the-verdict[:256 tokens] = {loss:.3f} (chance = 10.825)")
    assert loss < 5.0
