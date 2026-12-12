# Six-book checkpoint corpus manifest (Dec 12, 2026)

Order: Aries, Dec 12, 2026, start training on the books already
finished plus rules/guidelines/failsafes; fine-tune incrementally as
each remaining book finishes. Deadline: whole multi-modal system
(text LLM, voice TTS, video model) checkpointed and exported off
Azure before the Azure trial expires Dec 22, 2026. Never accept a
pay-as-you-go upgrade.

## Published books: six. Training-eligible: four.

Eligibility is derived from survey-to-book/corpus.json: status
current AND gate_failures empty. Gate-failing current editions are
published but are NOT training text until a corrected edition clears
the gates (standing spec: corrected editions only).

| Book | Genre | Edition | Eligible | Basis |
| --- | --- | --- | --- | --- |
| The Porch Light | memoir | v0.1.0 | yes | current, no gate failures |
| The Cold Room | biography | v0.2.1 | yes | current, no gate failures |
| The Keeping Book | family history | v0.3.1 | yes | current, no gate failures |
| The Keeping Table | cookbook | v0.4.0 | yes | current, no gate failures |
| The Day Book | short story collection | v0.5.0 | NO | subject-gender audit S7 gate failure |
| The Kept Hours | devotional | v0.6.1 | NO | refrain development V13 gate failure; v0.6.7 regenerating |

Excluded explicitly: The Cold Room v0.2.0 and The Keeping Book
v0.3.0 (superseded), The Kept Hours v0.6.0 (excluded status),
The Day Book v0.5.0 and The Kept Hours v0.6.1 (gate failures).
Their text is defect evidence only, never training text.

## Corpus contents (dataset v1)

- 400 SFT pairs (100 per eligible book, survey question to page),
  25 plain documents, 749 sequences, 633,364 tokens.
- Plain sources: 4 eligible manuscripts, 6 genre packs, 7 survey
  files (demo answers plus character record), 8 failsafe files
  (DEFECTS.md plus gendergate, castgate, spousegate, kinshipgate,
  metagate, duplication, continuity).
- dataset/v1/manifest.json sha256
  b079ac00029ba350846e87fbf3ae258d279284304fdf9a7d965936de7b2aa1d7
- dataset/v1/excluded.json sha256
  314a2d9f1fb2862bd6d4cbb18e92eaf93fef956c74a83ce7fc63b4b9efcb8247
- Manuscript hashes and commits are recorded per edition in
  dataset/v1/manifest.json; text extracted with git show at the
  recorded commits, so trained text is published text.

## Base model

Qwen2.5-3B-Instruct Q4_K_M GGUF, Apache-2.0, the same base the
survey-to-book engine runs locally. LoRA rank 8, alpha 16, q/v/o
projections, frozen trunk with cached hidden states.

## Checkpoints

1. Phase-one Azure adapter (adapters/azure-v1.pt, sha256
   aabcbd3b60ed618848cf297429d2b01fbd4cca8ea2aa5f181e62187f3676535f):
   full 46-step epoch on fif-host, split layer 24, selection 46
   sequences / 37,498 tokens, loss first 6.4047, last 4.7717,
   mean first10 6.2600, mean last10 5.2678, train seconds 33,581.
   This is the six-book checkpoint of record until phase 2 lands.
2. Phase-2 continued training launched Dec 12, 2026 on fif-host:
   selection 187 sequences / 173,062 tokens (all packs, all
   failsafes with DEFECTS capped 8,192 tokens, all surveys, SFT
   q001-q006 per eligible book), init from azure-v1.pt, lr 5e-5,
   split layer 30, checkpoint every 10 steps to
   adapters/six-book.ckpt.pt, final adapters/six-book.pt.
   At the measured Azure rate (~730 s/step at split 24; split 30
   trains fewer layers) 187 steps is a multi-day run; checkpoints
   every 10 steps mean a usable adapter exists throughout, and the
   latest checkpoint is pulled off Azure before Dec 22 regardless
   of epoch completion.

## Incremental procedure (per remaining book)

1. Book publishes; corpus.json entry added; eligibility derived.
2. `python -m fif_llm.append_edition --slug <slug> --version
   <version>` refuses ineligible editions, builds dataset v(N+1),
   prints continuation command.
3. Fine-tune from latest checkpoint on Azure (or local), evaluate,
   version checkpoint by book count, publish model card update.
4. Corrected editions of The Day Book / The Kept Hours enter the
   same way once gates clear; gate-failing text never enters.
