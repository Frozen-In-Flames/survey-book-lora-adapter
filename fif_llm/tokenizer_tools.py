"""Tokenizer extracted from the base model's GGUF metadata.

The vocab and merges come out of the Q4_K_M GGUF itself, so the
tokenizer is exactly the base model's own. Special tokens (ChatML) are
handled explicitly: text is split on the literal special-token strings
and their ids are inserted directly, so nothing depends on tokenizer
library special-token configuration.

`verify_against_llama_tokenize` compares this tokenizer with the
llama.cpp b12651 `llama-tokenize` binary on sample strings.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import gguf
from transformers import Qwen2TokenizerFast

GGUF_PATH = (
    Path.home()
    / "workspace"
    / "survey-to-book"
    / "models"
    / "qwen2.5-3b-instruct-q4_k_m.gguf"
)
LLAMA_TOKENIZE = (
    Path.home()
    / "workspace"
    / "survey-to-book"
    / "tools"
    / "llama-b12651"
    / "llama-tokenize"
)

SPECIALS = {
    "<|endoftext|>": 151643,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
}


def extract_vocab(gguf_path: Path = GGUF_PATH, out_dir: Path | None = None):
    reader = gguf.GGUFReader(str(gguf_path))
    fields = reader.fields
    def _s(x):
        return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x)

    tokens = [_s(t) for t in fields["tokenizer.ggml.tokens"].contents()]
    merges = [_s(m) for m in fields["tokenizer.ggml.merges"].contents()]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "vocab.json", "w") as f:
            json.dump(vocab, f, ensure_ascii=False)
        with open(out_dir / "merges.txt", "w") as f:
            f.write("#version: 0.2\n")
            for m in merges:
                f.write(m + "\n")
    return vocab, merges


def load_tokenizer(tok_dir: Path) -> Qwen2TokenizerFast:
    return Qwen2TokenizerFast(
        vocab_file=str(tok_dir / "vocab.json"),
        merges_file=str(tok_dir / "merges.txt"),
    )


class Encoder:
    """Encode text with explicit special-token handling."""

    def __init__(self, tok_dir: Path):
        self.tok = load_tokenizer(tok_dir)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        # Split on any special-token literal, keeping the delimiters.
        parts: list[str] = [text]
        for special in SPECIALS:
            new_parts: list[str] = []
            for p in parts:
                if p in SPECIALS:
                    new_parts.append(p)
                    continue
                segs = p.split(special)
                for i, s in enumerate(segs):
                    if s:
                        new_parts.append(s)
                    if i < len(segs) - 1:
                        new_parts.append(special)
            parts = new_parts
        for p in parts:
            if p in SPECIALS:
                ids.append(SPECIALS[p])
            elif p:
                ids.extend(self.tok(p, add_special_tokens=False)["input_ids"])
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


def verify_against_llama_tokenize(enc: Encoder, samples: list[str]) -> list[dict]:
    results = []
    for s in samples:
        mine = enc.encode(s)
        out = subprocess.run(
            [str(LLAMA_TOKENIZE), "-m", str(GGUF_PATH), "-p", s, "--ids"],
            capture_output=True,
            text=True,
            check=True,
        )
        theirs = json.loads(out.stdout.strip().splitlines()[-1])
        results.append({"sample": s[:40], "match": mine == theirs, "mine": len(mine), "theirs": len(theirs)})
    return results
