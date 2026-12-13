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

## Original record: phase one (superseded framing), Phase One

## Claims

1. A language model fine-tuned only on the Frozen In Flames corpus that Aries's training-data rule allows: corrected published book editions with no gate failures, the genre frameworks and methods, the survey frameworks, and the failsafes (gates, guards, checkers, and the DEFECTS record).
2. An incremental procedure, encoded as commands, by which each future corrected edition is appended as a new dataset version and fine-tuned from the current adapter.
3. A phase-one adapter trained in this environment on the eligible corpus that exists today: four corrected editions, six genre packs, seven survey files, and eight failsafe files.

## Implications

The model program no longer waits on the full 18-book corpus. Each corrected edition that lands becomes a dataset version and a further fine-tune, so the model improves on the same schedule the books do. Eligibility is derived from the corpus's own records, never assumed: an edition with a gate failure, a superseded edition, or any disagreement between the stored eligibility flag and the derived status is excluded automatically.

## Methods

Base model: Qwen2.5-3B-Instruct Q4_K_M GGUF (Apache-2.0), the same model the survey-to-book engine runs locally through llama.cpp. No other base was downloaded.

Training route: PyTorch LoRA over the GGUF weights dequantized in memory. The route was chosen because the local llama.cpp build (b12651) ships no finetune binary, and no second-format base model was permitted. Layers 0 to 29 form a frozen trunk whose outputs are computed once and cached; LoRA adapters (rank 8, alpha 16) train on the q, v, and o projections of layers 30 to 35. Full reasoning and rejected alternatives are in DESIGN.md.

Dataset: text is extracted with git show at the exact commit each edition record names, so the trained text is the published text. SFT examples pair each survey question (user turn) with the book page written from its answer (assistant turn), with loss on the assistant turn only. The tokenizer was extracted from the GGUF metadata and verified token-for-token identical to llama-tokenize on four samples.

Incremental updates: `python -m fif_llm.append_edition --slug <slug> --version <version>` refuses any edition that is not derived-eligible, builds dataset v(N+1), and prints the continuation training command.

## Proofs

Dataset v1 (dataset/v1/manifest.json): 400 SFT pairs (100 per eligible book, zero skipped), 25 plain documents, 1,542,239 plain characters. Tokenized (dataset/v1/sequences.npz): 749 sequences, 633,364 tokens total; 287,478 SFT tokens and 345,886 plain tokens.

Eligible editions, each verified against its recorded commit: The Porch Light v0.1.0, The Cold Room v0.2.1, The Keeping Book v0.3.1, The Keeping Table v0.4.0. Excluded with reasons recorded in dataset/v1/excluded.json: The Cold Room v0.2.0 and The Keeping Book v0.3.0 (superseded), The Day Book v0.5.0 (gate failure S7, subject-gender audit), The Kept Hours v0.6.0 (status excluded), The Kept Hours v0.6.1 (gate failure V13, refrain development).

Tests: 10 of 11 pass. The passing tests cover eligibility derivation, ambiguity exclusion, manifest hashes against git at the recorded commits, dataset totals against the JSONL files, absence of ineligible text, next-version naming, and refusal of an ineligible append. The eleventh test (a full functional append in a temporary root) was written but not run; see the build log.

Training: phase-one selection of 46 sequences, 37,498 tokens, one epoch planned over 46 steps. Two long runs were terminated from outside this process at about 2.5 hours each (SIGTERM, exit 143, no error in the training code). A checkpoint added after the first termination preserved the adapter at step 10 of 46: adapters/v1.ckpt.pt (2,025,002 bytes) with its sidecar adapters/v1.ckpt.json. Logged losses: step 1, 6.4082; step 2, 6.5321; step 3, 6.5937; step 10, 6.5201; mean of logged steps 6.5135. Losses are per-sequence, so step-to-step movement is not a trend. The full 46-step epoch did not complete in this environment.

## UNPROVEN

- Full 18-book corpus training: UNPROVEN. Four of eighteen genres exist as corrected editions; the remaining fourteen are not written yet.
- Production-scale quality: UNPROVEN. The phase-one adapter saw 10 optimizer steps over a 37,498-token selection. No generation comparison has been run yet: the merge to GGUF and the base-versus-tuned evaluation were prepared (fif_llm/merge.py, fif_llm/run_eval.py) but not executed before this report.
- Azure-scale training run: UNPROVEN. All training so far ran on this machine's shared CPU under a 6 GB memory ceiling and an external process lifetime of about 2.5 hours, which is what bounded the run, not the method.
- Completion of the planned 46-step epoch: UNPROVEN. The step-10 checkpoint is the adapter of record for phase one.
