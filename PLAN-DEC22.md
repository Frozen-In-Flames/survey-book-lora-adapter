# Multi-modal system plan to Azure trial expiry, Dec 22, 2026

Aries, Dec 12, 2026: start LLM training on finished books plus
rules/guidelines/failsafes, fine-tune as each book finishes, and
get the whole system (text LLM, voice TTS, video model) built
before the Azure trial expires Dec 22, 2026. Never accept a
pay-as-you-go upgrade. Genuine-progress gate on Azure spend.

## Where each modality stands, Dec 12

### Text LLM
- Base Qwen2.5-3B-Instruct Q4_K_M (Apache-2.0), LoRA rank 8.
- Six books published; four training-eligible (Porch Light, Cold
  Room v0.2.1, Keeping Book v0.3.1, Keeping Table). Day Book and
  Kept Hours gate-failing, excluded until corrected editions clear.
- Phase-one Azure epoch COMPLETE Dec 7: 46 steps, loss 6.4047 to
  4.7717. Adapter pulled off Azure Dec 12, sha256 aabcbd3b...
- Phase-2 continued training launched Dec 12 on fif-host: 187
  sequences, 173,062 tokens, checkpoint every 10 steps.
- Merge of Azure adapter to GGUF running locally Dec 12.

### Voice TTS
- Already off Azure and published: aries-voice-tts offline-v1.0.0,
  ONNX sha256 5c15d20c..., novel-line WER 0.082 vs 0.25 target,
  Spanish 0.928 (needs Spanish material from Aries), sung timbre
  unproven pending his ears. Azure expiry does not touch voice.
- LLM-to-voice glue does not exist yet; buildable off Azure.

### Video model
- v0.2.0 phase-2 published Dec 7, held-out MSE 0.01473.
- Takeout export created Dec 12 (10 GB split), ready email pending;
  relay to Azure storage on arrival. Generation One is Aries's to
  direct; checkpoint export off Azure is the deadline item.

## Dated plan

- Dec 12: phase-2 training running; six-book GGUF merged and
  evaluated (held-out per-genre prompts, synthetic respondent,
  gender/continuity/refrain defect checks); corpus manifest and
  incremental procedure documented; voice/video inventories done.
- Dec 13-14: publish six-book checkpoint to GitHub (adapter, model
  card, corpus manifest, evaluation, incremental plan). Takeout
  archive Dec 7 expires Dec 14 17:33 CST; new export relay starts
  when ready email lands. Devotional v0.6.7 re-audit at 100 pages.
- Dec 15-18: LLM-to-voice glue built and measured end to end
  (text normalization, llama.cpp to piper, latency, WER vs 0.25).
  Phase-2 checkpoints pulled off Azure every 10 steps as they land.
  Video checkpoint exported off Azure and hash-verified locally.
- Dec 19-21: final Azure sweep: every checkpoint, adapter, dataset,
  and log copied off fif-host and Azure storage, hash-verified;
  combined multi-modal demo assembled (text to voice, video sample);
  publish combined system repo/release with model cards.
- Dec 22: Azure trial expires. Nothing of record exists only on
  Azure. No pay-as-you-go accepted at any point.

## Risks and recovery

1. Phase-2 epoch (187 steps) may not finish by Dec 22 at measured
   Azure step rates. Recovery: 10-step checkpoints; latest pulled
   checkpoint is the checkpoint of record; training continues
   locally or on owned routes after expiry.
2. Takeout ready email may land late; Dec 7 archive expires Dec 14.
   Recovery: 10 GB-split export is independent; relay on arrival;
   video training before Dec 22 proceeds on existing clips, Takeout
   data trains after, off Azure if needed.
3. fif-host disk 97% full (4.0 GB free). Recovery: stream-only
   relay, delete local copies after Azure upload, prune trunk
   caches after checkpoints land.
4. Devotional gate may fail again. Recovery: defect encoded at
   pack level, regenerate; LLM fine-tune trigger simply waits for
   the corrected edition, per spec.
5. Voice Spanish and sung timbre need Aries material/ears; not
   Azure-bound, not blocking the Dec 22 system checkpoint.
