"""Qwen2.5-3B loaded from the workspace GGUF, with LoRA adapters.

Weights are read from the Q4_K_M GGUF of record and dequantized with
gguf-py. Three consumers share this loader:

* the frozen trunk (embedding + layers below the split), run under
  no_grad to cache hidden states for training;
* the trainable stack (layers from the split up, final norm, tied
  lm_head) with LoRA on the q/v/o projections;
* the merge step, which folds a trained adapter back into the weights
  and writes a standalone GGUF the standard llama.cpp tools can run.
"""

from __future__ import annotations

import json
from pathlib import Path

import gguf
import numpy as np
import torch
from gguf.quants import dequantize

GGUF_PATH = (
    Path.home()
    / "workspace"
    / "survey-to-book"
    / "models"
    / "qwen2.5-3b-instruct-q4_k_m.gguf"
)


def gguf_config(path: Path = GGUF_PATH) -> dict:
    reader = gguf.GGUFReader(str(path))
    f = reader.fields
    def val(name, default=None):
        try:
            return f[name].contents()
        except KeyError:
            return default
    return {
        "hidden": int(val("qwen2.embedding_length")),
        "layers": int(val("qwen2.block_count")),
        "ffn": int(val("qwen2.feed_forward_length")),
        "heads": int(val("qwen2.attention.head_count")),
        "kv_heads": int(val("qwen2.attention.head_count_kv")),
        "rms_eps": float(val("qwen2.attention.layer_norm_rms_epsilon")),
        "rope_theta": float(val("qwen2.rope.freq_base")),
        "vocab": int(val("tokenizer.ggml.tokens").__len__()),
        "add_bos": bool(val("tokenizer.ggml.add_bos_token", False)),
        "bos_id": int(val("tokenizer.ggml.bos_token_id", 151643)),
        "eos_id": int(val("tokenizer.ggml.eos_token_id", 151645)),
    }


class WeightStore:
    """Lazy dequantizing access to GGUF tensors as torch tensors."""

    def __init__(self, path: Path = GGUF_PATH):
        self.reader = gguf.GGUFReader(str(path))
        self.tensors = {t.name: t for t in self.reader.tensors}
        self._cache: dict[str, torch.Tensor] = {}

    def get(self, name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if name in self._cache:
            return self._cache[name]
        t = self.tensors[name]
        data = t.data
        if data.ndim == 2 and data.shape[0] > 1:
            # Dequantize row-blockwise into a preallocated tensor: a
            # single-shot dequantize of a large tensor (the 311M
            # element embedding above all) materializes gigabytes of
            # fp32 intermediates and got this process killed at the
            # cell memory ceiling more than once.
            rows = data.shape[0]
            block = 8192
            first = dequantize(data[:1], t.tensor_type)
            out = torch.empty((rows, first.shape[1]), dtype=dtype)
            for s in range(0, rows, block):
                part = dequantize(data[s : s + block], t.tensor_type)
                out[s : s + part.shape[0]] = torch.from_numpy(
                    np.ascontiguousarray(part)
                ).to(dtype)
            return out
        arr = dequantize(data, t.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(dtype)

    def get_cached(self, name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if name not in self._cache:
            self._cache[name] = self.get(name, dtype)
        return self._cache[name]

    def names(self) -> list[str]:
        return sorted(self.tensors.keys())


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * w


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: (batch, heads, seq, head_dim)
    head_dim = x.shape[-1]
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = positions.float()[:, None] * freqs  # (seq, head_dim/2)
    cos = angles.cos()[None, None]  # (1,1,seq,half)
    sin = angles.sin()[None, None]
    x1 = x[..., 0::2].float()
    x2 = x[..., 1::2].float()
    out = torch.empty_like(x)
    out[..., 0::2] = (x1 * cos - x2 * sin).to(x.dtype)
    out[..., 1::2] = (x1 * sin + x2 * cos).to(x.dtype)
    return out


class QwenWeights:
    """Per-layer weight accessor over a WeightStore."""

    def __init__(self, store: WeightStore, cfg: dict):
        self.store = store
        self.cfg = cfg

    def embed(self) -> torch.Tensor:
        return self.store.get_cached("token_embd.weight")

    def layer(self, i: int) -> dict[str, torch.Tensor]:
        p = f"blk.{i}."
        return {
            "attn_norm": self.store.get(p + "attn_norm.weight"),
            "q": self.store.get(p + "attn_q.weight"),
            "q_bias": self.store.get(p + "attn_q.bias"),
            "k": self.store.get(p + "attn_k.weight"),
            "k_bias": self.store.get(p + "attn_k.bias"),
            "v": self.store.get(p + "attn_v.weight"),
            "v_bias": self.store.get(p + "attn_v.bias"),
            "o": self.store.get(p + "attn_output.weight"),
            "ffn_norm": self.store.get(p + "ffn_norm.weight"),
            "gate": self.store.get(p + "ffn_gate.weight"),
            "up": self.store.get(p + "ffn_up.weight"),
            "down": self.store.get(p + "ffn_down.weight"),
        }

    def final_norm(self) -> torch.Tensor:
        return self.store.get_cached("output_norm.weight")


def attention(q, k, v, cfg: dict) -> torch.Tensor:
    # q: (b, heads, s, d); k,v: (b, kv_heads, s, d). GQA expand.
    heads, kv_heads = cfg["heads"], cfg["kv_heads"]
    rep = heads // kv_heads
    kk = k.repeat_interleave(rep, dim=1)
    vv = v.repeat_interleave(rep, dim=1)
    s = q.shape[2]
    mask = torch.full((s, s), float("-inf"), dtype=torch.float32).triu(1)
    att = torch.softmax(
        torch.matmul(q.float(), kk.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5) + mask,
        dim=-1,
    )
    return torch.matmul(att, vv.float()).to(q.dtype)


def layer_forward(
    h: torch.Tensor,
    w: dict[str, torch.Tensor],
    cfg: dict,
    positions: torch.Tensor,
    lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
) -> torch.Tensor:
    """One decoder layer. h: (b, s, hidden). lora maps 'q'/'v'/'o' to
    (A, B, scale): the projection becomes xW^T + scale * (x A^T) B^T."""
    hidden = cfg["hidden"]
    heads, kv_heads = cfg["heads"], cfg["kv_heads"]
    head_dim = hidden // heads
    b, s, _ = h.shape

    def proj(x, weight, bias, key):
        y = torch.nn.functional.linear(x, weight, bias)
        if lora and key in lora:
            A, B, scale = lora[key]
            y = y + scale * torch.nn.functional.linear(
                torch.nn.functional.linear(x, A), B
            )
        return y

    x = rms_norm(h, w["attn_norm"], cfg["rms_eps"])
    q = proj(x, w["q"], w["q_bias"], "q").view(b, s, heads, head_dim).transpose(1, 2)
    k = proj(x, w["k"], w["k_bias"], "k").view(b, s, kv_heads, head_dim).transpose(1, 2)
    v = proj(x, w["v"], w["v_bias"], "v").view(b, s, kv_heads, head_dim).transpose(1, 2)
    q = apply_rope(q, positions, cfg["rope_theta"])
    k = apply_rope(k, positions, cfg["rope_theta"])
    att = attention(q, k, v, cfg).transpose(1, 2).reshape(b, s, hidden)
    h = h + proj(att, w["o"], None, "o")

    x = rms_norm(h, w["ffn_norm"], cfg["rms_eps"])
    mlp = torch.nn.functional.silu(
        torch.nn.functional.linear(x, w["gate"])
    ) * torch.nn.functional.linear(x, w["up"])
    h = h + torch.nn.functional.linear(mlp, w["down"])
    return h
