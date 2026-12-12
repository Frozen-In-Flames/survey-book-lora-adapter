"""Merge a trained LoRA adapter into the base weights and write a
standalone GGUF that the standard llama.cpp tools run offline.

For every trained layer and projection: W' = W + scale * B @ A, with W
dequantized from the Q4_K_M GGUF of record. All other tensors are
copied dequantized. The merged model is written as an F16 GGUF (2-D
weights F16, 1-D norms and biases F32, matching the base layout),
then quantized with the workspace's llama-quantize to Q4_K_M, the
same format as the production base, so base and fine-tuned models run
under identical conditions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import gguf
import numpy as np
import torch

from fif_llm import model as M

LLAMA_QUANTIZE = (
    Path.home()
    / "workspace"
    / "survey-to-book"
    / "tools"
    / "llama-b12651"
    / "llama-quantize"
)


def merge(adapter_path: Path, out_f16: Path) -> dict:
    sidecar = json.loads(adapter_path.with_suffix(".json").read_text())
    state = torch.load(adapter_path, weights_only=True)
    split = sidecar["split_layer"]
    scale = sidecar["lora_alpha"] / sidecar["lora_rank"]

    reader = gguf.GGUFReader(str(M.GGUF_PATH))
    store = M.WeightStore()
    cfg = M.gguf_config()
    # use_temp_file=True: with the gguf 0.19 default (False) the writer
    # retains every tensor in RAM until the final write, about 6.2 GB
    # for this F16 model, which OOM-killed the merge at the cell memory
    # ceiling (Dec 7 runs). The temp file streams tensors to disk
    # instead; run with TMPDIR on a disk-backed directory, not /tmp
    # (a 512 MB tmpfs here).
    writer = gguf.GGUFWriter(str(out_f16), arch="qwen2", use_temp_file=True)
    # Metadata set explicitly: hyperparameters from the base GGUF's own
    # config, tokenizer arrays copied from the base GGUF.
    writer.add_name("fif-llm-v1")
    writer.add_file_type(gguf.GGMLQuantizationType.F16)
    writer.add_context_length(int(reader.fields["qwen2.context_length"].contents()))
    writer.add_embedding_length(cfg["hidden"])
    writer.add_block_count(cfg["layers"])
    writer.add_feed_forward_length(cfg["ffn"])
    writer.add_head_count(cfg["heads"])
    writer.add_head_count_kv(cfg["kv_heads"])
    writer.add_layer_norm_rms_eps(cfg["rms_eps"])
    writer.add_rope_freq_base(cfg["rope_theta"])
    f = reader.fields
    def contents(name):
        return f[name].contents()
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list([str(t) if isinstance(t, str) else t.decode("utf-8", "replace")
                           for t in contents("tokenizer.ggml.tokens")])
    writer.add_token_merges([str(m) if isinstance(m, str) else m.decode("utf-8", "replace")
                             for m in contents("tokenizer.ggml.merges")])
    writer.add_token_types(list(contents("tokenizer.ggml.token_type")))
    # The pre-tokenizer type and chat template are functional metadata,
    # not decoration: without tokenizer.ggml.pre, llama.cpp falls back
    # to the 'default' pre-tokenizer and warns that generation quality
    # will be degraded (observed Dec 7 on the first merged model).
    if "tokenizer.ggml.pre" in f:
        pre = contents("tokenizer.ggml.pre")
        writer.add_tokenizer_pre(
            pre.decode("utf-8", "replace") if isinstance(pre, bytes) else str(pre)
        )
    # The base GGUF stores the template under "tokenizer.chat_template"
    # (no .ggml infix, unlike the other tokenizer fields); checking
    # only the .ggml spelling silently skipped the copy on the Dec 7
    # re-merge, which a field dump of the product caught.
    tmpl_key = next(
        (k for k in ("tokenizer.chat_template", "tokenizer.ggml.chat_template") if k in f),
        None,
    )
    if tmpl_key is not None:
        tmpl = contents(tmpl_key)
        writer.add_chat_template(
            tmpl.decode("utf-8", "replace") if isinstance(tmpl, bytes) else str(tmpl)
        )
    writer.add_bos_token_id(cfg["bos_id"])
    writer.add_eos_token_id(cfg["eos_id"])
    writer.add_pad_token_id(cfg["bos_id"])
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    merged = []
    proj_of = {
        "attn_q.weight": "q",
        "attn_v.weight": "v",
        "attn_output.weight": "o",
    }
    for t in reader.tensors:
        name = t.name
        # 2-D weights are fetched as float16, not float32: the fp32
        # copy of the 311M-element embedding (1.24 GB) on top of the
        # f16 copy OOM-killed this merge at the cell memory ceiling
        # with the book engine's llama-server resident (Dec 7 run).
        # 1-D tensors (norms, biases) are fetched as float32 to match
        # the base layout exactly; see the add_tensor note below.
        arr = store.get(
            name, torch.float32 if len(t.shape) == 1 else torch.float16
        ).numpy()
        if name.startswith("blk."):
            layer_i = int(name.split(".")[1])
            suffix = ".".join(name.split(".")[2:])
            key = proj_of.get(suffix)
            if layer_i >= split and key is not None:
                A = state[f"{layer_i}.{key}.A"].float().numpy()
                B = state[f"{layer_i}.{key}.B"].float().numpy()
                arr = arr + scale * (B @ A).astype(arr.dtype)
                merged.append(name)
        # 1-D tensors must stay F32, as in the base GGUF: llama.cpp's
        # CPU RMSNorm multiplies f32 activations by the norm weight,
        # and an f16 norm weight aborts inference ("binary_op:
        # unsupported types: dst: f32, src0: f32, src1: f16"; observed
        # Dec 7: the first merged model loaded, then crashed on the
        # first decode and every tuned eval output came back empty).
        # llama-quantize preserves 1-D tensor types, so the dtype has
        # to be right here, before quantization.
        writer.add_tensor(
            name, arr.astype(np.float32 if arr.ndim == 1 else np.float16)
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {"merged_tensors": merged, "f16": str(out_f16)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="adapters/v1.pt")
    ap.add_argument("--out", default="models/fif-llm-v1-q4_k_m.gguf")
    args = ap.parse_args()
    adapter = Path(args.adapter)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    f16 = out.with_suffix(".f16.gguf")
    info = merge(adapter, f16)
    print(f"merged {len(info['merged_tensors'])} tensors into {f16}")
    subprocess.run(
        [str(LLAMA_QUANTIZE), str(f16), str(out), "Q4_K_M"],
        check=True,
    )
    print(f"quantized -> {out}")


if __name__ == "__main__":
    main()
