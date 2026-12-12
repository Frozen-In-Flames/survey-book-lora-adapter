"""Phase-one fine-tune: frozen-trunk LoRA over the GGUF base.

Phase A (trunk cache): the embedding and layers [0, SPLIT) run once
per selected sequence, layer-streamed across the whole selection so
each layer's weights are dequantized exactly once. Hidden states are
cached to disk as fp16.

Phase B (stack training): layers [SPLIT, 36), the final norm, and the
tied lm_head stay resident in bf16. LoRA adapters (rank 8) on the q, v,
and o projections of the stack layers are the only trainable tensors;
their master copies are fp32. Loss is cross-entropy computed in
position chunks so the 151936-way logits never materialize in full.

Selection policy for phase one (recorded in the run record): the
character record, the gender/cast failsafe gates, the memoir and
devotional pack renders, the first chunks of DEFECTS.md, and three SFT
page pairs per published book. Everything else in dataset v1 is
deferred to later phases, not excluded: the dataset is the corpus; a
phase is a budget.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch

from fif_llm import model as M

SPLIT = 30
LORA_RANK = 8
LORA_ALPHA = 16.0

# Phase-one selection, by sequence-index source matching.
SELECTION = {
    "character": lambda s: s == "survey frozen-in-flames-character.json",
    "gates": lambda s: s in {
        "failsafe gendergate.py",
        "failsafe castgate.py",
        "failsafe spousegate.py",
        "failsafe kinshipgate.py",
        "failsafe metagate.py",
    },
    "packs": lambda s: s in {"pack memoir v1.1.0", "pack devotional v1.1.0"},
    "defects_head": lambda s: s == "failsafe DEFECTS.md",  # capped below
    "sft": lambda s: s.endswith(("page q001", "page q002", "page q003")),
}
DEFECTS_TOKEN_CAP = 4096


def select_phase2(index: list[dict]) -> list[int]:
    """Six-book checkpoint expansion (Dec 12, 2026): all genre packs,
    all failsafes (DEFECTS capped 8192 tokens), all survey files, and
    SFT pages q001-q006 of each eligible book."""
    chosen=[]; defects=0
    for i,e in enumerate(index):
        src=e["source"]
        if src.startswith(("pack ","survey ","failsafe ")) and src!="failsafe DEFECTS.md":
            chosen.append(i)
        elif src=="failsafe DEFECTS.md":
            if defects+e["tokens"]<=8192:
                chosen.append(i); defects+=e["tokens"]
        elif e["kind"]=="sft":
            m=re.search(r"page q0(\d\d)$",src)
            if m and int(m.group(1))<=6: chosen.append(i)
    return chosen

def select(index: list[dict]) -> list[int]:
    chosen: list[int] = []
    defects_tokens = 0
    for i, entry in enumerate(index):
        src = entry["source"]
        if SELECTION["character"](src) or SELECTION["gates"](src) or SELECTION["packs"](src):
            chosen.append(i)
        elif SELECTION["defects_head"](src):
            if defects_tokens + entry["tokens"] <= DEFECTS_TOKEN_CAP:
                chosen.append(i)
                defects_tokens += entry["tokens"]
        elif entry["kind"] == "sft" and SELECTION["sft"](src):
            chosen.append(i)
    return chosen


def trunk_cache(
    data: np.lib.npyio.NpzFile,
    lengths: np.ndarray,
    chosen: list[int],
    qw: M.QwenWeights,
    cfg: dict,
    cache_path: Path,
) -> dict:
    store = qw.store
    embed = qw.embed()
    seqs: dict[int, torch.Tensor] = {}
    for i in chosen:
        ids = torch.tensor(data["input_ids"][i, : lengths[i]], dtype=torch.long)
        seqs[i] = torch.nn.functional.embedding(ids.unsqueeze(0), embed)[0]
    del embed
    t0 = time.time()
    tokens = int(sum(int(lengths[i]) for i in chosen))
    for layer_i in range(SPLIT):
        w = qw.layer(layer_i)
        with torch.no_grad():
            for i in chosen:
                h = seqs[i]
                pos = torch.arange(h.shape[0])
                seqs[i] = M.layer_forward(h.unsqueeze(0), w, cfg, pos)[0]
        del w
        if layer_i in (0, 1, 2, 11, 23):
            dt = time.time() - t0
            rate = (layer_i + 1) * tokens / max(dt, 1e-9)
            print(
                f"trunk layer {layer_i + 1}/{SPLIT} done in {dt:.0f}s "
                f"({rate:,.0f} tok/s through trunk so far)",
                flush=True,
            )
    out = {
        str(i): seqs[i].to(torch.float16).numpy() for i in chosen
    }
    np.savez_compressed(cache_path, **out)
    return {"tokens": tokens, "seconds": time.time() - t0}


def _quantize_int8(t: torch.Tensor):
    """Per-row int8 quantization of a bf16 weight: returns (int8 array,
    fp32 row scales). Dequantization is w = q * scale per row."""
    f = t.float()
    scale = f.abs().amax(dim=1, keepdim=True) / 127.0
    scale = torch.clamp(scale, min=1e-12)
    q = torch.round(f / scale).to(torch.int8)
    return q, scale.squeeze(1)


def _dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dtype) -> torch.Tensor:
    return (q.float() * scale.unsqueeze(1)).to(dtype)


class Stack:
    def __init__(self, qw: M.QwenWeights, cfg: dict, init_adapter: Path | None):
        self.cfg = cfg
        # Stack weights are held as per-row int8 with fp32 scales and
        # materialized to bf16 one layer at a time during the forward:
        # the first two runs of this trainer were killed at the cell
        # memory ceiling with the full bf16 stack resident alongside
        # the book engine's llama-server. int8 storage halves the
        # resident stack; the values are the same dequantized base
        # weights, quantized per row (max error one half step of the
        # row scale).
        self.weights_q: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        self.weights_1d: dict[int, dict[str, torch.Tensor]] = {}
        for i in range(SPLIT, cfg["layers"]):
            layer = qw.layer(i)
            self.weights_q[i] = {
                k: _quantize_int8(v) for k, v in layer.items() if v.dim() == 2
            }
            self.weights_1d[i] = {
                k: v for k, v in layer.items() if v.dim() != 2
            }
            del layer
        self.final_norm = qw.final_norm()
        self.embed = qw.embed()
        self.lora: dict[str, dict[str, list[torch.Tensor]]] = {}
        scale = LORA_ALPHA / LORA_RANK
        self.scale = scale
        saved = None
        if init_adapter is not None:
            saved = torch.load(init_adapter, weights_only=True)
        for i in range(SPLIT, cfg["layers"]):
            self.lora[str(i)] = {}
            for key, (din, dout) in {
                "q": (cfg["hidden"], cfg["hidden"]),
                "v": (cfg["hidden"], cfg["hidden"] // cfg["heads"] * cfg["kv_heads"]),
                "o": (cfg["hidden"], cfg["hidden"]),
            }.items():
                if saved is not None:
                    A = saved[f"{i}.{key}.A"].clone()
                    B = saved[f"{i}.{key}.B"].clone()
                else:
                    A = (torch.randn(LORA_RANK, din) * 0.01).float()
                    B = torch.zeros(dout, LORA_RANK).float()
                A.requires_grad_(True)
                B.requires_grad_(True)
                self.lora[str(i)][key] = [A, B]

    def params(self) -> list[torch.Tensor]:
        return [p for layer in self.lora.values() for pair in layer.values() for p in pair]

    def lora_for(self, layer_i: int, dtype) -> dict:
        out = {}
        for key, (A, B) in self.lora[str(layer_i)].items():
            out[key] = (A.to(dtype), B.to(dtype), self.scale)
        return out

    def materialize(self, layer_i: int, dtype) -> dict[str, torch.Tensor]:
        w = {
            k: _dequantize_int8(q, s, dtype)
            for k, (q, s) in self.weights_q[layer_i].items()
        }
        w.update(self.weights_1d[layer_i])
        return w

    def forward_chunks(self, h: torch.Tensor, labels: torch.Tensor):
        """Yield (chunk_loss_sum, chunk_count) per position chunk.

        The stack runs under gradient checkpointing (the first run of
        this trainer was killed at the memory ceiling during step 1:
        weights plus uncheckpointed activations plus full-sequence
        logits exceeded the cell limit). The caller backwards each
        chunk separately so logits memory stays at one chunk.
        """
        cfg = self.cfg
        x = h
        pos = torch.arange(x.shape[1])
        for i in range(SPLIT, cfg["layers"]):
            # Materialize inside the checkpointed function so bf16
            # layer weights exist only transiently, never all at once.
            x = torch.utils.checkpoint.checkpoint(
                lambda inp, i=i: M.layer_forward(
                    inp,
                    self.materialize(i, inp.dtype),
                    cfg,
                    pos,
                    lora=self.lora_for(i, inp.dtype),
                ),
                x,
                use_reentrant=False,
            )
        x = M.rms_norm(x, self.final_norm, cfg["rms_eps"])
        chunk = 64
        hidden = x[0]  # (s, hidden)
        tgt = labels[1:]
        src = hidden[:-1]
        for start in range(0, src.shape[0], chunk):
            sl = slice(start, start + chunk)
            logits = torch.nn.functional.linear(src[sl], self.embed).float()
            loss = torch.nn.functional.cross_entropy(
                logits, tgt[sl], ignore_index=-100, reduction="sum"
            )
            yield loss, int((tgt[sl] != -100).sum())

    def save_adapter(self, path: Path) -> None:
        state = {}
        for i, layer in self.lora.items():
            for key, (A, B) in layer.items():
                state[f"{i}.{key}.A"] = A.detach()
                state[f"{i}.{key}.B"] = B.detach()
        torch.save(state, path)
        sidecar = {
            "base_model": "qwen2.5-3b-instruct-q4_k_m.gguf (dequantized bf16)",
            "split_layer": SPLIT,
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "trained_projections": ["q", "v", "o"],
            "trained_layers": list(range(SPLIT, 36)),
        }
        path.with_suffix(".json").write_text(json.dumps(sidecar, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset/v1")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--out-adapter", default="adapters/v1.pt")
    ap.add_argument("--ckpt", default="adapters/v1.ckpt.pt")
    ap.add_argument("--record", default="adapters/v1.train-record.json")
    ap.add_argument("--selection", default="phase1", choices=["phase1","phase2"])
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(20261206)
    ds = Path(args.dataset)
    data = np.load(ds / "sequences.npz")
    index = json.loads((ds / "sequences.index.json").read_text())
    lengths = data["lengths"]
    labels_all = data["labels"]
    chosen = select_phase2(index) if args.selection=="phase2" else select(index)
    chosen_tokens = int(sum(int(lengths[i]) for i in chosen))
    print(f"selected {len(chosen)} sequences, {chosen_tokens} tokens", flush=True)

    cfg = M.gguf_config()
    store = M.WeightStore()
    qw = M.QwenWeights(store, cfg)

    cache_path = ds / (f"trunk-cache-{SPLIT}-phase2.npz" if args.selection=="phase2" else f"trunk-cache-{SPLIT}.npz")
    t_start = time.time()
    if cache_path.exists():
        print("trunk cache exists, reusing", flush=True)
        trunk_info = {"tokens": chosen_tokens, "seconds": 0, "cached": True}
    else:
        trunk_info = trunk_cache(data, lengths, chosen, qw, cfg, cache_path)
    cache = np.load(cache_path)

    stack = Stack(qw, cfg, Path(args.init_adapter) if args.init_adapter else None)
    opt = torch.optim.AdamW(stack.params(), lr=args.lr)
    steps_total = args.epochs * len(chosen)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps_total
    )
    losses: list[float] = []
    step = 0
    t_train = time.time()
    order = list(chosen)
    for epoch in range(args.epochs):
        rng = np.random.default_rng(1000 + epoch)
        rng.shuffle(order)
        for i in order:
            h = torch.from_numpy(cache[str(i)]).to(torch.bfloat16).unsqueeze(0)
            labels = torch.tensor(labels_all[i, : lengths[i]], dtype=torch.long)
            labels = torch.tensor(labels_all[i, : lengths[i]], dtype=torch.long)
            total_count = int((labels[1:] != -100).sum())
            opt.zero_grad()
            loss_sum = 0.0
            held = None
            for chunk_loss, _c in stack.forward_chunks(h, labels):
                if held is not None:
                    (held / max(total_count, 1)).backward(retain_graph=True)
                held = chunk_loss
                loss_sum += float(chunk_loss)
            if held is not None:
                (held / max(total_count, 1)).backward(retain_graph=False)
            loss_val = loss_sum / max(total_count, 1)
            torch.nn.utils.clip_grad_norm_(stack.params(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss_val)
            step += 1
            if step % 10 == 0:
                # Periodic checkpoint: long runs on this machine have
                # been terminated from outside more than once, and an
                # adapter that exists beats a perfect run that does
                # not. The final save at the end supersedes this.
                stack.save_adapter(Path(args.ckpt))
                print(f"checkpoint saved at step {step}", flush=True)
            if step <= 3 or step % 10 == 0:
                print(
                    f"step {step}/{steps_total} loss {loss_val:.4f} elapsed {time.time() - t_train:.0f}s "
                    f"(train tokens this step {total_count})",
                    flush=True,
                )
    train_seconds = time.time() - t_train
    out_adapter = Path(args.out_adapter)
    out_adapter.parent.mkdir(parents=True, exist_ok=True)
    stack.save_adapter(out_adapter)
    record = {
        "dataset": str(ds),
        "selected_sequences": len(chosen),
        "selected_tokens": chosen_tokens,
        "selection_policy": (
            "character record; gender/cast failsafe gates (gendergate, "
            "castgate, spousegate, kinshipgate, metagate); memoir and "
            "devotional pack renders; DEFECTS.md head (<=4096 tokens); "
            "SFT pages q001-q003 of each eligible book"
        ),
        "epochs": args.epochs,
        "optimizer_steps": step,
        "lr": args.lr,
        "init_adapter": args.init_adapter,
        "trunk": trunk_info,
        "train_seconds": train_seconds,
        "total_seconds": time.time() - t_start,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_mean_first10": float(np.mean(losses[:10])) if losses else None,
        "loss_mean_last10": float(np.mean(losses[-10:])) if losses else None,
        "adapter": str(out_adapter),
    }
    Path(args.record).write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1), flush=True)


if __name__ == "__main__":
    main()
