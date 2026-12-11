# Quranic Arabic Speech Recognition

This research project investigates real-time automatic speech recognition (ASR) for Quranic Arabic. It will establish a pretrained Whisper baseline, evaluate whether LoRA fine-tuning improves transcription accuracy, and measure inference speed, memory use, and streaming behavior.

## Current status

- Project environment and Whisper inference were verified on an Apple M4 MacBook Air.
- The EveryAyah test-split metadata was audited.
- A reproducible 200-record test sample was selected.
- A one-record validation smoke test confirmed that audio decoding and inference work. This was a pipeline check, not a formal benchmark.
- The formal baseline evaluation and LoRA training have not yet been completed.

## Dataset

The project uses [`tarteel-ai/everyayah`](https://huggingface.co/datasets/tarteel-ai/everyayah), pinned to revision `6ea510862d64f59e555a4a8363eebc0f415621df`.

The dataset provides audio, Arabic transcript text, duration, and reciter fields. The test split contains 23,473 records and 36 reciter labels. Its metadata audit is in `logs/test_metadata_audit.txt`.

The evaluation manifest is `dataset_audit/test_sample_manifest.csv`. It contains 200 test records selected with random seed 42, with every reciter represented. It records dataset row indices, reciter labels, and durations; it does not contain audio.

The full audio dataset is not stored in this repository. The Hugging Face dataset card states that licensing for individual recordings is not documented; redistribution of audio is therefore not assumed.

## Planned evaluation

The pretrained model is `openai/whisper-small`, pinned to revision `973afd24965f72e36ca33b3055d56a652f456b4d`.

The planned evaluation will:

- Compare the pretrained model with a LoRA fine-tuned model, if baseline results support fine-tuning.
- Measure word error rate (WER) and character error rate (CER), with and without Arabic diacritics.
- Measure inference speed and memory use.
- Test streaming partial transcripts and measure first-transcript latency. The sub-second target is an objective, not a result established so far.

The same selected test records will be used for model comparisons. The test split will not be used for model training or tuning.

## Project structure

- `baseline/` — environment checks, metadata audit, sample selection, and baseline scripts
- `dataset_audit/` — dataset audit artifacts and test-sample manifest
- `logs/` — environment, dataset, and smoke-test reports
- `audio_samples/` — local audio samples; not tracked in this repository
- `huggingface_cache/` — local Hugging Face cache; not tracked in this repository
- `checkpoints/` — local model checkpoints; not tracked in this repository
- `paper/` — research-paper materials

## Environment

The initial local environment used Python 3.15.3, PyTorch 2.15.0, and Apple's MPS device. The installed package list and verification output are recorded under `logs/`.

## Research paper and artifacts

The research paper is being written in Overleaf using the IEEE conference format. This repository will be updated with the paper source or a link to the paper when ready.

The upstream dataset remains on Hugging Face. Suitable model adapters and research artifacts may be published to a Hugging Face repository after their contents and sharing permissions are reviewed.