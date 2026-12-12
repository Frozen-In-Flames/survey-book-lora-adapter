"""Build a versioned training dataset from the eligible corpus only.

Extraction is from git at the exact commit recorded in corpus.json, so
the working tree (which may hold an in-progress build) can never leak
into the corpus. Output: dataset/vN/ with sft.jsonl, plain.jsonl,
excluded.json, and manifest.json (hashes and eligibility basis for
every source, included or not).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fif_llm import eligibility as el

SYSTEM_PROMPT = (
    "You are the Frozen In Flames book-writing model. You write books "
    "for a respondent from that respondent's own survey answers, "
    "following the genre framework exactly. You never contradict the "
    "established facts, and you never invent named people, places, or "
    "dates that are not in the supplied material."
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_show(tree: Path, commit: str, relpath: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(tree), "show", f"{commit}:{relpath}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout


def parse_manuscript(manuscript: str) -> list[dict]:
    """Parse a manuscript into ordered pages with their chapter titles.

    Pages appear as '### Page N' under '## <Chapter>' headers, in pack
    question order. Verified against every eligible edition: page
    counts per chapter equal question counts per chapter (excluding
    q000, the identity question, which produces no page).
    """
    pages: list[dict] = []
    chapter = ""
    current: dict | None = None
    buf: list[str] = []
    for line in manuscript.splitlines():
        if line.startswith("## ") and not line.startswith("## Page"):
            chapter = line[3:].strip()
        elif line.startswith("### Page "):
            if current is not None:
                current["text"] = "\n".join(buf).strip()
                pages.append(current)
            try:
                num = int(line.split()[2])
            except (IndexError, ValueError):
                num = len(pages) + 1
            current = {"number": num, "chapter": chapter}
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        current["text"] = "\n".join(buf).strip()
        pages.append(current)
    return pages


def build(tree: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    editions = el.load_editions(tree)
    cats = el.category_files(tree)
    packs = {}
    for p in cats["packs"]:
        doc = json.loads(p.read_text())
        packs[doc["genre"].replace("-", " ")] = doc

    sft: list[dict] = []
    plain: list[dict] = []
    sources: list[dict] = []
    excluded: list[dict] = []

    # ---- Category 1: eligible editions (SFT pairs + plain text) ----
    for e in editions:
        basis = (
            "corpus.json training_eligible=true; status=current; "
            "gate_failures empty"
        )
        if not e.eligible:
            excluded.append(
                {
                    "book": e.book,
                    "version": e.version,
                    "slug": e.slug,
                    "reason": e.exclusion_reason,
                }
            )
            continue
        manuscript = git_show(tree, e.commit, f"{e.directory}/manuscript.md")
        # Demo answers file per genre, found from the book directory.
        answers_path = tree / "demo" / f"{_answers_stem(e.directory)}-demo-answers.json"
        answers_doc = json.loads(answers_path.read_text())
        answers = answers_doc.get("answers", {})
        pack = packs[e.genre]
        questions = [q for q in pack["questions"] if q["id"] != "q000"]
        chapters = {c["id"]: c for c in pack["chapters"]}
        pages = parse_manuscript(manuscript)
        pairs = 0
        skipped = 0
        if len(pages) != len(questions):
            raise ValueError(
                f"{e.slug} {e.version}: {len(pages)} pages vs "
                f"{len(questions)} questions; page mapping unsafe"
            )
        for page, q in zip(pages, questions):
            ans = answers.get(q["id"])
            q_chapter = chapters.get(q.get("chapter"), {}).get("title", "")
            if ans is None or q_chapter != page["chapter"]:
                skipped += 1
                continue
            user = (
                f"Genre: {e.genre}\n"
                f"Framework voice: {pack['framework'].get('voice', '')}\n"
                f"Chapter: {page['chapter']}\n"
                f"Survey question ({q['id']}): {q.get('prompt', '')}\n"
                f"Narrative job: {q.get('narrative_job', '')}\n"
                f"Respondent's answer: {ans}\n\n"
                "Write the page for this answer."
            )
            sft.append(
                {
                    "kind": "sft",
                    "source": f"{e.slug} {e.version} page {q['id']}",
                    "system": SYSTEM_PROMPT,
                    "prompt": user,
                    "completion": page["text"],
                }
            )
            pairs += 1
        plain.append(
            {
                "kind": "plain",
                "source": f"{e.slug} {e.version} manuscript",
                "text": manuscript,
            }
        )
        sources.append(
            {
                "category": "edition",
                "book": e.book,
                "version": e.version,
                "genre": e.genre,
                "commit": e.commit,
                "eligibility_basis": basis,
                "manuscript_sha256": sha256_text(manuscript),
                "manuscript_chars": len(manuscript),
                "corpus_words": e.words,
                "sft_pairs": pairs,
                "sft_skipped_no_answer_or_question": skipped,
            }
        )

    # ---- Category 2: genre frameworks / methods (packs) ----
    for p in cats["packs"]:
        pack = json.loads(p.read_text())
        text = render_pack(pack)
        plain.append({"kind": "plain", "source": f"pack {pack['genre']} v{pack['version']}", "text": text})
        sources.append(
            {
                "category": "pack",
                "file": str(p.relative_to(tree)),
                "genre": pack["genre"],
                "version": pack["version"],
                "eligibility_basis": "genre framework/method source (packs/)",
                "sha256": sha256_text(text),
                "chars": len(text),
            }
        )

    # ---- Category 3: survey frameworks (demo answers + character) ----
    for p in cats["surveys"]:
        doc = json.loads(p.read_text())
        text = json.dumps(doc, indent=1, ensure_ascii=False)
        plain.append({"kind": "plain", "source": f"survey {p.name}", "text": text})
        sources.append(
            {
                "category": "survey",
                "file": str(p.relative_to(tree)),
                "eligibility_basis": "survey framework source (demo answers / character record)",
                "sha256": sha256_text(text),
                "chars": len(text),
            }
        )

    # ---- Category 4: failsafes ----
    for p in cats["failsafes"]:
        text = p.read_text()
        header = f"# Failsafe source: {p.relative_to(tree)}\n\n"
        plain.append({"kind": "plain", "source": f"failsafe {p.name}", "text": header + text})
        sources.append(
            {
                "category": "failsafe",
                "file": str(p.relative_to(tree)),
                "eligibility_basis": "failsafe source (defect record / gate / guard / checker)",
                "sha256": sha256_text(text),
                "chars": len(text),
            }
        )

    with open(out_dir / "sft.jsonl", "w") as f:
        for row in sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "plain.jsonl", "w") as f:
        for row in plain:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "excluded.json", "w") as f:
        json.dump(excluded, f, indent=1)

    manifest = {
        "dataset_version": out_dir.name,
        "base_model": "models/qwen2.5-3b-instruct-q4_k_m.gguf (in survey-to-book)",
        "sources": sources,
        "excluded": excluded,
        "totals": {
            "sft_pairs": len(sft),
            "plain_docs": len(plain),
            "plain_chars": sum(len(r["text"]) for r in plain),
            "sft_completion_chars": sum(len(r["completion"]) for r in sft),
            "sft_prompt_chars": sum(len(r["prompt"]) for r in sft),
        },
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def _answers_stem(directory: str) -> str:
    # books/memoir-first-book -> memoir ; family-history-first-book -> family-history
    name = directory.split("/")[-1]
    return name[: -len("-first-book")]


def render_pack(pack: dict) -> str:
    fw = pack.get("framework", {})
    lines = [
        f"Genre framework: {pack['genre']} (pack version {pack['version']})",
        "",
        "Framework:",
    ]
    for k, v in fw.items():
        lines.append(f"- {k}: {json.dumps(v, ensure_ascii=False)}")
    lines.append("")
    lines.append("Chapters:")
    for c in pack.get("chapters", []):
        lines.append(f"- {c.get('id')}: {c.get('title')} ({c.get('act', '')})")
    lines.append("")
    lines.append("Survey questions and narrative jobs:")
    for q in pack.get("questions", []):
        lines.append(f"- {q.get('id')} [{q.get('chapter')}]: {q.get('prompt')}")
        if q.get("narrative_job"):
            lines.append(f"  Narrative job: {q['narrative_job']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(el.SOURCE_TREE))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = build(Path(args.tree), Path(args.out))
    print(json.dumps(manifest["totals"], indent=1))
    print(f"excluded editions: {len(manifest['excluded'])}")


if __name__ == "__main__":
    main()
