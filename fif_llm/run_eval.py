"""Held-out generation check: base model vs fine-tuned model.

Three prompts written for this check and used nowhere in training:
  1. a memoir page from fresh sample survey answers (a respondent who
     appears in no training source),
  2. a devotional-style passage,
  3. a genre-framework question.

Both models run through llama-completion under identical settings
(temperature 0.7, seed 42, 220 new tokens, stop at <|im_end|>), the
base from its Q4_K_M GGUF of record and the fine-tuned model from its
merged Q4_K_M GGUF. Raw outputs are saved under eval/<run>/.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

LLAMA_COMPLETION = (
    Path.home()
    / "workspace"
    / "survey-to-book"
    / "tools"
    / "llama-b12651"
    / "llama-completion"
)
BASE_GGUF = (
    Path.home()
    / "workspace"
    / "survey-to-book"
    / "models"
    / "qwen2.5-3b-instruct-q4_k_m.gguf"
)
SYSTEM = (
    "You are the Frozen In Flames book-writing model. You write books "
    "for a respondent from that respondent's own survey answers, "
    "following the genre framework exactly. You never contradict the "
    "established facts, and you never invent named people, places, or "
    "dates that are not in the supplied material."
)

PROMPTS = {
    "p1_memoir_page": (
        "Genre: memoir\n"
        "Framework voice: First-person retrospective: an older narrator "
        "looking back at a younger self, with warmth and unsparing "
        "honesty in equal measure. Concrete and plain-spoken; lyricism "
        "is earned by detail, never applied as decoration.\n"
        "Chapter: Origins\n"
        "Survey question (q001): Where were you born, and what is the "
        "first thing you remember about the place?\n"
        "Narrative job: Open the book in the narrator's voice, rooted "
        "in the birthplace and the earliest memory, without inventing "
        "facts beyond the answer.\n"
        "Respondent's answer: Marcus Vale. I was born in Tulsa, "
        "Oklahoma, in a hospital two blocks from the Arkansas River. "
        "The first thing I remember is my grandfather's welding shop "
        "behind the house, the blue-white flash of the arc through the "
        "doorway and the smell of hot metal and coffee. He let me hold "
        "the spare helmet before I was tall enough to see through it "
        "standing flat-footed.\n\n"
        "Write the page for this answer."
    ),
    "p2_devotional": (
        "Write a short devotional passage for a man beginning a hard "
        "day of work before sunrise: a brief reading in a reflective, "
        "unsentimental voice, one concrete image from ordinary labor, "
        "and a closing line he can carry into the day. About 150 words."
    ),
    "p3_framework": (
        "In the memoir genre framework used by this book series, what "
        "is the narrative job of the first survey question (q001), and "
        "what voice does the framework require? Answer directly, in "
        "your own words, from the framework."
    ),
}

PROMPTS.update({
 "p4_biography_page": ("Genre: biography\nRespondent: Dana Whitfield, a ferry mechanic. Survey answer: She learned engines from her mother, who ran the night shift at the dock. She keeps a brass wrench her mother gave her at sixteen. Write one biography page rooted only in these facts, third person, she/her throughout."),
 "p5_cookbook_page": ("Genre: cookbook\nRespondent answer: My grandmother's skillet cornbread: cornmeal, buttermilk, one egg, bacon fat, cast iron heated until it smokes. Write one cookbook page with the recipe and a short headnote, inventing no ingredients."),
 "p6_family_history_page": ("Genre: family history\nRespondent answer: The family crossed the river in 1911 with a cedar chest and a psalm book. Write one family-history page rooted only in that fact."),
 "p7_gender_consistency": ("Write a short memoir page for respondent Ruth Alvarez. Facts: she was born in El Paso; she repaired radios as a teenager; her sister Marta taught her soldering. First person, rooted only in these facts."),
})


def run_one(model: Path, prompt_text: str, workdir: Path) -> str:
    chatml = (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    pf = workdir / "prompt.txt"
    pf.write_text(chatml)
    out = subprocess.run(
        [
            str(LLAMA_COMPLETION), "-m", str(model), "-f", str(pf),
            "-n", "220", "--temp", "0.7", "-s", "42", "-t", "2",
            "-sp", "-r", "<|im_end|>", "--no-jinja",
            # --prio 2: this box shares 1.5 vCPUs and 8 GB with the
            # book engine's llama-server; at default priority the eval
            # model's threads starve and its pages are evicted between
            # tokens (observed Dec 7: ~3% CPU accrual, folio waits).
            # (--mlock is not a valid llama-completion argument in
            # b12651; it made every invocation fail instantly.)
            "--prio", "2",
        ],
        capture_output=True, text=True, timeout=7200,
        # DEVNULL stdin: with an antiprompt (-r) set, llama-completion
        # tries to read a user line from stdin when the antiprompt is
        # hit; inherited stdin never sends EOF and the run deadlocks
        # (observed Dec 7: blocked in anon_pipe_read after generating).
        # EOF on stdin ends the completion cleanly instead.
        stdin=subprocess.DEVNULL,
    )
    text = out.stdout
    # llama-completion echoes the prompt; keep only the completion.
    idx = text.rfind("assistant\n")
    if idx >= 0:
        text = text[idx + len("assistant\n"):]
    return text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuned", default="models/fif-llm-v1-q4_k_m.gguf")
    ap.add_argument("--out", default="eval/v1")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, prompt in PROMPTS.items():
        for label, model in [("base", BASE_GGUF), ("tuned", Path(args.tuned))]:
            d = out_dir / label
            d.mkdir(exist_ok=True)
            text = run_one(model, prompt, d)
            (d / f"{name}.txt").write_text(text)
            print(f"{label} {name}: {len(text)} chars", flush=True)


if __name__ == "__main__":
    main()
