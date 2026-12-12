"""Render dataset examples to token sequences for training.

SFT examples become ChatML with loss on the assistant turn only.
Plain documents become plain sequences (loss on all tokens), chunked
at MAX_LEN. Output: sequences.npz with input_ids and labels arrays
plus an index of per-sequence provenance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fif_llm.tokenizer_tools import Encoder

MAX_LEN = 1024


def render_sft(row: dict) -> str:
    return (
        f"<|im_start|>system\n{row['system']}<|im_end|>\n"
        f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n{row['completion']}<|im_end|>"
    )


def tokenize_dataset(dataset_dir: Path, tok_dir: Path, out_path: Path) -> dict:
    enc = Encoder(tok_dir)
    seqs: list[dict] = []

    sft_rows = [json.loads(l) for l in open(dataset_dir / "sft.jsonl")]
    for row in sft_rows:
        text = render_sft(row)
        ids = enc.encode(text)
        # Loss mask: everything up to and including 'assistant\n'.
        marker = "<|im_start|>assistant\n"
        head = text[: text.index(marker) + len(marker)]
        n_head = len(enc.encode(head))
        labels = [-100] * n_head + ids[n_head:]
        if len(ids) > MAX_LEN:
            ids, labels = ids[:MAX_LEN], labels[:MAX_LEN]
        seqs.append(
            {"ids": ids, "labels": labels, "kind": "sft", "source": row["source"]}
        )

    plain_rows = [json.loads(l) for l in open(dataset_dir / "plain.jsonl")]
    for row in plain_rows:
        ids = enc.encode(row["text"])
        for start in range(0, len(ids), MAX_LEN):
            chunk = ids[start : start + MAX_LEN]
            if len(chunk) < 32:
                continue
            seqs.append(
                {
                    "ids": chunk,
                    "labels": list(chunk),
                    "kind": "plain",
                    "source": row["source"],
                }
            )

    maxlen = max(len(s["ids"]) for s in seqs)
    input_ids = np.full((len(seqs), maxlen), 151643, dtype=np.int32)
    labels = np.full((len(seqs), maxlen), -100, dtype=np.int32)
    lengths = np.zeros(len(seqs), dtype=np.int32)
    index = []
    for i, s in enumerate(seqs):
        n = len(s["ids"])
        input_ids[i, :n] = s["ids"]
        labels[i, :n] = s["labels"]
        lengths[i] = n
        index.append({"kind": s["kind"], "source": s["source"], "tokens": n})
    np.savez_compressed(
        out_path, input_ids=input_ids, labels=labels, lengths=lengths
    )
    with open(out_path.with_suffix(".index.json"), "w") as f:
        json.dump(index, f, indent=1)
    total = int(lengths.sum())
    return {"sequences": len(seqs), "total_tokens": total, "max_len": maxlen}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tokenizer", default="tokenizer")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    stats = tokenize_dataset(Path(args.dataset), Path(args.tokenizer), Path(args.out))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
