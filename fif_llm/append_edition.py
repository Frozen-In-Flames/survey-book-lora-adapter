"""Incremental update: add a newly corrected edition (or changed
framework/failsafe sources) as a new dataset version.

Procedure, and it is the whole procedure:

  1. Name the book slug and edition version.
  2. This tool re-reads corpus.json and refuses the edition unless its
     derived eligibility is true (status current, gate_failures empty,
     stored flag in agreement).
  3. It builds dataset/v(N+1) = dataset/vN plus the new edition's SFT
     pairs and manuscript, extracted from git at the recorded commit.
  4. It tokenizes the new version and prints the exact fine-tune
     command that continues training from the current adapter:

       python -m fif_llm.train --dataset dataset/v(N+1) \
           --init-adapter adapters/vN.pt --out-adapter adapters/v(N+1).pt

A rules-only update (new pack version, new DEFECTS entries, new gate
source) uses --refresh-framework: the new dataset version is rebuilt
from the current sources with the edition set unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from fif_llm import build_dataset, eligibility as el
from fif_llm.tokenize_dataset import tokenize_dataset


def next_version(root: Path) -> tuple[Path, Path]:
    versions = sorted(
        (p for p in root.glob("v*") if p.is_dir() and (p / "manifest.json").exists()),
        key=lambda p: int(p.name[1:]),
    )
    if not versions:
        raise SystemExit("no existing dataset version found")
    cur = versions[-1]
    nxt = root / f"v{int(cur.name[1:]) + 1}"
    return cur, nxt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", help="book slug of the new edition, e.g. the-kept-hours")
    ap.add_argument("--version", help="edition version, e.g. v0.6.2")
    ap.add_argument("--refresh-framework", action="store_true",
                    help="rules-only update: rebuild from current sources")
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--tokenizer", default="tokenizer")
    args = ap.parse_args()

    if not args.refresh_framework:
        if not args.slug or not args.version:
            raise SystemExit("--slug and --version are required unless --refresh-framework")
        edition = el.require_edition(args.slug, args.version)  # raises if ineligible
        print(f"edition verified eligible: {edition.book} {edition.version} "
              f"(commit {edition.commit[:12]})")

    root = Path(args.dataset_root)
    cur, nxt = next_version(root)
    if nxt.exists():
        raise SystemExit(f"{nxt} already exists")
    manifest = build_dataset.build(el.SOURCE_TREE, nxt)
    stats = tokenize_dataset(nxt, Path(args.tokenizer), nxt / "sequences.npz")
    prev_manifest = json.loads((cur / "manifest.json").read_text())
    print(f"dataset {cur.name} -> {nxt.name}")
    print(f"  sft pairs: {prev_manifest['totals']['sft_pairs']} -> {manifest['totals']['sft_pairs']}")
    print(f"  tokens: {stats['total_tokens']} in {stats['sequences']} sequences")
    cur_n = cur.name[1:]
    print("continue training with:")
    print(f"  python -m fif_llm.train --dataset {nxt} "
          f"--init-adapter adapters/v{cur_n}.pt --out-adapter adapters/v{nxt.name[1:]}.pt "
          f"--record adapters/v{nxt.name[1:]}.train-record.json")


if __name__ == "__main__":
    main()
