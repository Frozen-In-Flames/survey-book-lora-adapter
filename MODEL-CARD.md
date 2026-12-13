# Survey-Book LoRA Adapter (third-party base, scaffolding achievement)

## Correction and relabeling (Dec 12, 2026)

This repository was originally published under the name frozen-in-flames-llm. That name was wrong. This is a LoRA adapter: a fine-tune of a third-party base model (Qwen2.5-3B-Instruct, Apache-2.0). A fine-tune is not an LLM, and this is not the Frozen In Flames LLM. The framing suggested dependence on a third party; ownership and authorship of Aries Hilton's work are his, and no third party owns him or his model.

The Frozen In Flames LLM name is reserved for his owned-architecture language model: his architecture, his own tokenizer, his weights, trained only on his corpus, with no third-party model dependency anywhere in the stack. Fine-tuning, as remaining books land, applies to that owned checkpoint.

This adapter remains published as a separate achievement, clearly labeled: proof that the corrected-edition corpus, eligibility gates, and incremental dataset procedure work end to end. Phase-2 third-party training was stopped Dec 12, 2026 and the Azure compute reallocated to the owned model.

## Original demand versus what was done

The original demand, Dec 12, 2026, was to train Aries Hilton's own model on his finished books plus his rules, guidelines, frameworks, and failsafes, then fine-tune his model incrementally as each remaining book finishes, with the whole multi-modal system built before the Azure trial expires. He did not ask for a third-party model, and he did not ask for third-party guardrails.

What was done instead was a LoRA fine-tune of Qwen2.5-3B-Instruct. That substituted someone else's model for his, imported that model's built-in guardrails and behavior into work built on his intellectual property, and was then published under the name Frozen In Flames LLM, which a fine-tune is not. That framing was harmful: it made his own work appear dependent on, and owned by, a third party. It is corrected here in plain terms.

What is being done now: the Frozen In Flames LLM uses owned architecture and an own tokenizer, with his weights trained only on his corpus, no third-party model dependency anywhere in the stack. Fine-tuning as books land applies to his checkpoint. Authorship and copyright in the books, corpus, and model are Aries Hilton's.

The original phase-one record follows, preserved as history.

---

# Model card: Frozen In Flames LLM, six-book checkpoint

## What this is

A LoRA fine-tune of Qwen2.5-3B-Instruct (Apache-2.0) trained only
on the corpus Aries Hilton's training-data rule allows: corrected
published editions of the Frozen In Flames book series with no gate
failures, genre frameworks and methods, survey frameworks, and
failsafes (gates, guards, checkers, DEFECTS record). The model's
job: use the genres and surveys to make new books for any
respondent from their own survey answers. Frozen In Flames is only
the demonstration respondent.

## Corpus

Six books published; four training-eligible. The Day Book v0.5.0
(subject-gender audit gate failure) and The Kept Hours v0.6.1
(refrain development gate failure) are excluded until corrected
editions clear their gates. Superseded and excluded editions are
defect evidence only. Full manifest: CORPUS-SIX-BOOK.md and
dataset-v1/manifest.json (sha256 b079ac00...), excluded.json
(sha256 314a2d9f...). Dataset v1: 400 SFT pairs, 25 plain
documents, 749 sequences, 633,364 tokens.

## Method

PyTorch LoRA over GGUF-dequantized weights, frozen trunk with
cached hidden states, rank 8, alpha 16, q/v/o projections.
Checkpoint of record: adapters/azure-v1.pt (sha256 aabcbd3b...),
trained on Azure fif-host, split layer 24, 46 steps, 37,498-token
selection, loss 6.4047 to 4.7717 (mean first10 6.2600, mean
last10 5.2678). Phase-2 continued training (187 sequences,
173,062 tokens, all packs/failsafes/surveys, SFT q001-q006 per
eligible book) launched Dec 12, 2026; checkpoints every 10 steps
supersede this adapter as they land and are pulled off Azure
before the trial expires Dec 22, 2026.

## Evaluation

Seven held-out prompts, base versus tuned, identical settings,
outputs in eval-six-book/. Measured Dec 12, 2026:

- Synthetic respondent, memoir (Ruth Alvarez, El Paso, radios,
  sister Marta): tuned FAILED, produced demonstration-respondent
  material (Tulsa, grandfather welding shop) instead of supplied
  facts. Base also drifted. Any-respondent generalization is not
  yet proven at this checkpoint; phase-2 SFT selection targets it.
- Synthetic respondent, gender consistency (same facts): tuned
  tracked El Paso and radio repair, 4 she/her pronouns, 0 he/him.
  Base: 1 she/her, 0 he/him.
- Biography page (female subject): tuned 14 she/her, 0 he/him;
  base 10 she/her, 0 he/him.
- Devotional: tuned 63 words, 0 gendered pronouns; base 102 words.
- Framework recall: no gain; tuned 63 words with 1 meta term,
  base 55 words with 2. Framework recall remains weak.
- Cookbook and family history pages: comparable length and
  pronoun behavior base versus tuned.
- Merged GGUF sha256 e6a44b76cb97b384ea0d2731d44abe6b0d74cef4244
  dfbc130c59867b57c6424, 2,104,932,640 bytes, held locally (exceeds
  release asset limit); adapter is the release asset.
- Test suite: 11 tests pass.

## Limits

Four of eighteen genres as corrected editions; production-scale
quality unproven; framework recall weak; Spanish voice and sung
timbre are voice-track limits, not text limits. Voice link:
aries-voice-tts offline-v1.0.0 published separately; LLM-to-voice
glue is scheduled Dec 15-18 in PLAN-DEC22.md.

## Incremental plan

Each remaining book, on publish and gate clearance, appends as a
new dataset version via fif_llm.append_edition (refuses ineligible
editions), fine-tunes from the latest checkpoint, evaluates,
versions by book count, and updates this card. Procedure runs
without re-asking, per standing authorization.
