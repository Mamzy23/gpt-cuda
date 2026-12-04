"""Download and load the OpenAI GPT-2 (124M) weights into our GPTModel.

Source: the `openai-community/gpt2` repo on Hugging Face, which hosts OpenAI's
released GPT-2 small checkpoint. We pin an exact repo commit AND the file's SHA-256,
so a changed or corrupted download is rejected instead of silently used.
"""

import hashlib
from pathlib import Path

import requests
import torch
from safetensors.torch import load_file

# Pinned: repo commit and the SHA-256 of model.safetensors at that commit
# (from the Hub API, `?blobs=true`, lfs.sha256).
GPT2_REPO_COMMIT = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2_URL = (
    f"https://huggingface.co/openai-community/gpt2/resolve/{GPT2_REPO_COMMIT}/model.safetensors"
)
GPT2_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
GPT2_SIZE = 548_105_171
# Anchored to the repo root (not the current directory). Git-ignored.
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "weights" / "gpt2" / "model.safetensors"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_gpt2(path: Path = DEFAULT_PATH, max_retries: int = 50, verbose: bool = True) -> Path:
    """Fetch the weights to `path` (skipped if already there and the hash matches).

    - Data goes to `<path>.part` and is renamed only after the SHA-256 matches, so a
      half-finished or corrupted file can never be mistaken for the real one.
    - Resumable: if the connection drops, we keep the bytes already on disk and ask the
      server for the rest with an HTTP `Range` request (also works across runs).
    """
    path = Path(path)
    if path.exists() and sha256_of(path) == GPT2_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")

    failures = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > GPT2_SIZE:  # cannot be a prefix of the real file
            part.unlink()
            have = 0
        if have == GPT2_SIZE:
            break
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(GPT2_URL, headers=headers, stream=True, timeout=30) as r:
                r.raise_for_status()
                if have and r.status_code != 206:
                    # Server ignored Range and is sending the whole file: start over.
                    part.unlink()
                    continue
                with open(part, "ab") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        f.flush()
                        if verbose:
                            print(f"\r{f.tell() / 1e6:7.1f} / {GPT2_SIZE / 1e6:.1f} MB", end="", flush=True)
        except (requests.RequestException, OSError) as e:
            failures += 1
            if failures > max_retries:
                raise
            if verbose:
                print(f"\nconnection problem ({type(e).__name__}); resuming ({failures}/{max_retries})")

    if verbose:
        print()
    got = sha256_of(part)
    if got != GPT2_SHA256:
        part.unlink()  # corrupted: do not keep it
        raise RuntimeError(f"checksum mismatch: expected {GPT2_SHA256}, got {got}")
    part.replace(path)
    return path

def load_gpt2_weights(model: torch.nn.Module, path: Path = DEFAULT_PATH) -> None:
    """Copy the OpenAI checkpoint into `model` (a GPTModel with the 124M config).

    Two things differ between the checkpoint and our model:
      1. Layout. OpenAI stores each layer as `Conv1D`, whose weight is (in, out); an
         nn.Linear weight is (out, in), so every matrix is transposed.
      2. Fusion. OpenAI stores q, k, v as ONE matrix `c_attn` of shape (D, 3D); we keep
         three separate Linear layers, so we split it in three along the output axis.
    Values are copied INTO the existing parameters (copy_), so the weight tying between
    the token embedding and the output head is preserved.
    """
    ckpt = load_file(str(path))  # name -> float32 tensor
    unused = set(ckpt)

    def take(name: str, *shape: int) -> torch.Tensor:
        if name not in ckpt:
            raise KeyError(f"checkpoint has no tensor {name!r}")
        t = ckpt[name]
        if tuple(t.shape) != shape:
            raise ValueError(f"{name}: checkpoint shape {tuple(t.shape)}, model expects {shape}")
        unused.discard(name)
        return t

    def put(param: torch.nn.Parameter, tensor: torch.Tensor) -> None:
        with torch.no_grad():
            param.copy_(tensor)

    cfg = model.cfg
    D, V, ctx = cfg["emb_dim"], cfg["vocab_size"], cfg["context_length"]

    put(model.emb.tok_emb.weight, take("wte.weight", V, D))  # also the output head (tied)
    put(model.emb.pos_emb.weight, take("wpe.weight", ctx, D))

    for i, block in enumerate(model.trf_blocks):
        h = f"h.{i}."
        # Fused qkv (D, 3D) -> three (D, D), each transposed to Linear's (out, in).
        qkv_w = take(h + "attn.c_attn.weight", D, 3 * D)
        qkv_b = take(h + "attn.c_attn.bias", 3 * D)
        for lin, w, b in zip(
            (block.att.W_query, block.att.W_key, block.att.W_value),
            qkv_w.chunk(3, dim=1),
            qkv_b.chunk(3, dim=0),
        ):
            put(lin.weight, w.T)
            put(lin.bias, b)
        put(block.att.out_proj.weight, take(h + "attn.c_proj.weight", D, D).T)
        put(block.att.out_proj.bias, take(h + "attn.c_proj.bias", D))
        put(block.ff.layers[0].weight, take(h + "mlp.c_fc.weight", D, 4 * D).T)
        put(block.ff.layers[0].bias, take(h + "mlp.c_fc.bias", 4 * D))
        put(block.ff.layers[2].weight, take(h + "mlp.c_proj.weight", 4 * D, D).T)
        put(block.ff.layers[2].bias, take(h + "mlp.c_proj.bias", D))
        # LayerNorm: OpenAI calls the gain "weight"; we call it "scale" (and bias -> shift).
        put(block.norm1.scale, take(h + "ln_1.weight", D))
        put(block.norm1.shift, take(h + "ln_1.bias", D))
        put(block.norm2.scale, take(h + "ln_2.weight", D))
        put(block.norm2.shift, take(h + "ln_2.bias", D))
        unused.discard(h + "attn.bias")  # a stored causal-mask buffer; we build our own

    put(model.final_norm.scale, take("ln_f.weight", D))
    put(model.final_norm.shift, take("ln_f.bias", D))

    # Anything left over means the model has FEWER layers than the checkpoint: refuse
    # rather than silently load half a network.
    if unused:
        raise ValueError(f"{len(unused)} checkpoint tensors were not used, e.g. {sorted(unused)[:3]}")
