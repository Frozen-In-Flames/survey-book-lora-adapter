"""Corpus eligibility, enforced.

The training corpus for the Frozen In Flames LLM is defined by
~/workspace/survey-to-book/corpus.json plus the framework, survey, and
failsafe sources in that tree. An edition of a book is training text
exactly when:

  * its status is "current", and
  * its gate_failures list is empty, and
  * its stored training_eligible flag agrees with both of the above.

Any disagreement is treated as ineligible: ambiguity always excludes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SOURCE_TREE = Path.home() / "workspace" / "survey-to-book"


class IneligibleError(Exception):
    """Raised when a source is asked for as training text but is not
    eligible under the corpus rule."""


@dataclass
class Edition:
    book: str
    slug: str
    genre: str
    version: str
    status: str
    directory: str
    commit: str
    words: int
    gate_failures: list
    stored_flag: bool

    @property
    def derived_eligible(self) -> bool:
        return self.status == "current" and not self.gate_failures

    @property
    def eligible(self) -> bool:
        # The stored flag must agree with the derivation; any mismatch
        # makes the edition ambiguous, and ambiguity excludes.
        return self.derived_eligible and self.stored_flag == self.derived_eligible

    @property
    def exclusion_reason(self) -> str | None:
        if self.eligible:
            return None
        if self.stored_flag != self.derived_eligible:
            return (
                "ambiguous: stored training_eligible flag "
                f"({self.stored_flag}) disagrees with the flag derived "
                f"from status/gate record ({self.derived_eligible})"
            )
        if self.status != "current":
            return f"status is {self.status!r}, not 'current'"
        if self.gate_failures:
            return "gate failures on record: " + "; ".join(self.gate_failures)
        return "not eligible"


def load_editions(tree: Path = SOURCE_TREE) -> list[Edition]:
    data = json.loads((tree / "corpus.json").read_text())
    out = []
    for e in data["editions"]:
        out.append(
            Edition(
                book=e["book"],
                slug=e["slug"],
                genre=e["genre"],
                version=e["version"],
                status=e["status"],
                directory=e["directory"],
                commit=e["commit"],
                words=e["words"],
                gate_failures=list(e.get("gate_failures") or []),
                stored_flag=bool(e["training_eligible"]),
            )
        )
    return out


def eligible_editions(tree: Path = SOURCE_TREE) -> list[Edition]:
    return [e for e in load_editions(tree) if e.eligible]


def require_edition(
    slug: str, version: str, tree: Path = SOURCE_TREE
) -> Edition:
    """Return the named edition if it is eligible; raise otherwise."""
    for e in load_editions(tree):
        if e.slug == slug and e.version == version:
            if not e.eligible:
                raise IneligibleError(
                    f"{e.book} {e.version} is not training text: "
                    f"{e.exclusion_reason}"
                )
            return e
    raise IneligibleError(f"no edition {slug} {version} in corpus.json")


# Framework, survey, and failsafe sources: eligible by category. These
# are methods and rules, not book editions, so the edition gate does not
# apply; each path must exist inside the source tree.
PACK_FILES = [
    "packs/memoir.json",
    "packs/biography.json",
    "packs/family-history.json",
    "packs/cookbook.json",
    "packs/short-story-collection.json",
    "packs/devotional.json",
]
SURVEY_FILES = [
    "demo/memoir-demo-answers.json",
    "demo/biography-demo-answers.json",
    "demo/family-history-demo-answers.json",
    "demo/cookbook-demo-answers.json",
    "demo/short-story-collection-demo-answers.json",
    "demo/devotional-demo-answers.json",
    "demo/frozen-in-flames-character.json",
]
FAILSAFE_FILES = [
    "DEFECTS.md",
    "engine/gendergate.py",
    "engine/castgate.py",
    "engine/spousegate.py",
    "engine/kinshipgate.py",
    "engine/metagate.py",
    "engine/duplication.py",
    "engine/continuity.py",
]


def category_files(tree: Path = SOURCE_TREE) -> dict[str, list[Path]]:
    cats = {"packs": PACK_FILES, "surveys": SURVEY_FILES, "failsafes": FAILSAFE_FILES}
    out: dict[str, list[Path]] = {}
    for cat, rels in cats.items():
        paths = []
        for rel in rels:
            p = tree / rel
            if not p.exists():
                raise IneligibleError(f"expected {cat} source missing: {rel}")
            paths.append(p)
        out[cat] = paths
    return out
