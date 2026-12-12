# Design: Frozen In Flames LLM, Phase One

## Purpose

Build the first fine-tuned version of Aries Hilton's custom book-writing
LLM on the corpus that exists today, and make every future corrected
edition a routine incremental update rather than a new project. The
model's job, set by Aries on 2026-11-26: use the genre frameworks and
surveys to write new books for any respondent from that respondent's own
survey answers. Frozen In Flames is the demonstration respondent.

Phase one exists because Aries amended the original corpus-completion
order on 2026-12-06: build on what we have now, then fine-tune further
as new corrected editions and rules arrive.

## Training-data rule (unchanged, enforced in code)

Training text comes from exactly four source categories, all inside
`~/workspace/survey-to-book`:

1. Editions of the book series whose `training_eligible` flag is true in
   `corpus.json`. The flag is derived there: an edition is eligible
   exactly when its status is `current` and its `gate_failures` list is
   empty. This project re-derives the flag from status and gate record
   and refuses any edition where the stored flag disagrees.
2. Genre frameworks and methods: `packs/*.json` (framework, chapters,
   and the generation method each pack encodes).
3. Survey frameworks: the `questions` of each pack, plus the demo
   answer sets in `demo/*.json` and the canonical character record
   `demo/frozen-in-flames-character.json`. The demo respondent and main
   character, Frozen In Flames, is male; the character record is the
   authority and no training example may contradict it.
4. Failsafes: `DEFECTS.md` (the defect record) and the gate, guard, and
   checker sources in `engine/` (gendergate, castgate, spousegate,
   kinshipgate, metagate, duplication, continuity).

Anything outside these categories is excluded. Any source whose
eligibility is ambiguous is excluded and listed as excluded, with the
reason, in the dataset manifest.

Edition text is extracted from git at the exact commit recorded in
`corpus.json`, never from the working tree, so an in-progress build in
the tree can never leak into the corpus.

## Base model

Qwen2.5-3B-Instruct (Apache-2.0), the same base the book engine runs.
The artifact of record in the workspace is its Q4_K_M GGUF at
`~/workspace/survey-to-book/models/qwen2.5-3b-instruct-q4_k_m.gguf`.
No different base is downloaded or substituted. The fine-tune reads
weights from that GGUF: tensors are dequantized with the `gguf` Python
package (the same gguf-py family llama.cpp ships) into bf16 for
training. The tokenizer is likewise extracted from the GGUF metadata
(vocab and merges) and verified token-for-token against the
`llama-tokenize` binary from the workspace's llama.cpp b12651 build.

## Training route, and why

Options considered:

1. **llama.cpp `llama-finetune`.** Rejected: the b12651 binary build in
   the workspace ships no finetune or training binary, and building one
   from source is not the work this phase is for.
2. **Hugging Face Trainer / PEFT on downloaded HF weights.** Rejected:
   it requires downloading the base in a second format, which the task
   forbids in spirit (one base, the workspace artifact), and PEFT is
   not installed in any workspace environment.
3. **PyTorch LoRA over GGUF-dequantized weights, frozen-trunk split**
   (chosen). torch 2.4.1+cpu and transformers 4.57.6 already exist in
   the workspace's tts venv; a project venv layers `gguf` on top.
   Memory on this machine (about 8 GB, shared) cannot hold a 3B model
   in bf16 plus autograd state for all 36 layers, so the network is
   split at layer 30: the embedding and layers 0 to 29 run once per
   training sequence under `no_grad` and their output hidden states are
   cached to disk; layers 30 to 35, the final norm, and LoRA adapters
   (rank 8, on the q, v, and o projections of the trained layers) are
   what actually train. (The split began at layer 24 in the first
   design; three training runs were killed at the cell memory ceiling
   with the book engine's llama-server resident on the same machine,
   and the split moved to 30 so the trainable stack fits the memory
   the machine actually has. The stack weights are additionally held
   as per-row int8 and materialized one layer at a time.) This is a
   standard frozen-trunk fine-tune: the adapter learns the series'
   voice, method, and rules in the layers closest to the output, at a
   compute and memory cost this machine can genuinely complete. Its
   limit is stated plainly: lower layers do not adapt in phase one.
   That limit is a phase boundary, not a defect; the Azure-scale run
   is where full-depth training belongs, and it is labeled UNPROVEN in
   the README until it happens.

Generation for verification uses the same loader: base weights from the
GGUF, adapter applied in the trained layers, greedy/sampled decoding
with a KV cache, fully offline. The unadapted base is run through
llama.cpp (`llama-cli`, the production route) on the identical prompts
for comparison.

## Dataset shape

Two example kinds, both derived only from eligible sources:

- **Page-writing SFT pairs.** Each published book was generated page by
  page: `state.json` maps every page to its survey question, the pack
  gives the question prompt and narrative job, and the demo answers give
  the respondent's answer. Each pair is rendered in the base model's
  ChatML format: a user turn carrying the genre, the framework voice,
  the question, and the answer; the assistant turn is the page text
  exactly as published. Loss is computed on the assistant turn only.
  This trains the model's actual job.
- **Plain-text sequences.** The eligible manuscripts, the pack
  frameworks, the survey questions and demo answers, the character
  record, DEFECTS.md, and the failsafe sources, chunked to the training
  sequence length with loss on all tokens. This carries voice, method,
  and rules that no single page pair expresses.

## Incremental updates

`fif_llm/append_edition.py` is the whole procedure for a new corrected
edition: name the book and edition; the tool re-reads `corpus.json`,
refuses the edition unless its derived eligibility is true, extracts the
manuscript at the recorded commit, builds a new dataset version
(`dataset/vN+1/`) containing the prior version plus the new edition,
and `fif_llm/train.py --init-adapter <current>` continues the LoRA
fine-tune from the current adapter on the new version. A rules-only
update (new pack version, new DEFECTS entries, new gate source) takes
the same path with the changed framework or failsafe sources named.
Future editions are a command, not a redesign.

## Verification

- Dataset tests: an ineligible edition (superseded, excluded, or
  gate-failing) is refused by the builder and by the append tool;
  manifest hashes match the extracted files; the incremental append
  produces a strictly larger, well-formed new version.
- Generation check: three held-out prompts (a memoir-style opening from
  fresh sample survey answers written for this check and used nowhere
  in training, a devotional-style passage, a genre-framework question),
  run on the base model and on the fine-tuned model, raw outputs saved
  under `eval/` and compared in the build log without varnish.
