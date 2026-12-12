import csv
import json
import unicodedata
from pathlib import Path

import torch
from datasets import Audio, load_dataset
from jiwer import cer, wer
from transformers import WhisperForConditionalGeneration, WhisperProcessor


PROJECT = Path("/Volumes/Extreme SSD/Quranic-ASR")
CACHE = PROJECT / "huggingface_cache"
MANIFEST = PROJECT / "dataset_audit" / "test_sample_manifest.csv"
OUTPUT = PROJECT / "evaluation" / "whisper_small_test_predictions.jsonl"
SUMMARY = PROJECT / "logs" / "whisper_small_test_baseline_summary.txt"

DATASET_ID = "tarteel-ai/everyayah"
DATASET_REVISION = "6ea510862d64f59e555a4a8363eebc0f415621df"

MODEL_ID = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
SAMPLE_LIMIT = 200  # Limit the number of test samples to process in one run.

def normalize_text(text, remove_diacritics):
    """Apply the scoring rules written in the report."""
    text = unicodedata.normalize("NFC", text)
    cleaned = []

    for character in text:
        category = unicodedata.category(character)

        if remove_diacritics and category.startswith("M"):
            continue
        if category.startswith("P"):
            cleaned.append(" ")
        else:
            cleaned.append(character)

    return " ".join("".join(cleaned).split())


def read_completed_rows():
    """Read saved predictions so an interrupted run can resume."""
    completed = {}

    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    completed[int(record["row_index"])] = record

    return completed


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    with MANIFEST.open(encoding="utf-8", newline="") as file:
        manifest_rows = list(csv.DictReader(file))

    if len(manifest_rows) != 200:
        raise ValueError(
            f"Expected 200 manifest rows but found {len(manifest_rows)}."
        )
    run_rows = manifest_rows[:SAMPLE_LIMIT]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    completed = read_completed_rows()
    print(f"Manifest examples: {len(manifest_rows)}")
    print(f"Already completed: {len(completed)}")
    print(f"Device: {device}")
    print("Loading the pinned Whisper Small model...")

    processor = WhisperProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(CACHE / "hub"),
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(CACHE / "hub"),
    ).to(device)
    model.eval()

    print("Preparing the streaming test dataset...")
    dataset = load_dataset(
        DATASET_ID,
        split="test",
        streaming=True,
        revision=DATASET_REVISION,
        cache_dir=str(CACHE / "datasets"),
    )
    dataset = dataset.cast_column("audio", Audio(decode=True))

    with OUTPUT.open("a", encoding="utf-8") as output_file:
        for position, sample in enumerate(run_rows, start=1):
            row_index = int(sample["row_index"])

            if row_index in completed:
                print(f"[{position}/{len(run_rows)}] Row {row_index}: already saved; skipping.")
                continue

            print(f"[{position}/{len(run_rows)}] Transcribing test row {row_index}...")

            example = next(iter(dataset.skip(row_index).take(1)))

            if example["reciter"] != sample["reciter"]:
                raise ValueError(
                    f"Reciter mismatch at row {row_index}: "
                    f"manifest={sample['reciter']}, "
                    f"dataset={example['reciter']}"
                )

            audio_samples = example["audio"].get_all_samples()
            audio_array = audio_samples.data.squeeze(0).cpu().numpy()

            inputs = processor(
                audio_array,
                sampling_rate=audio_samples.sample_rate,
                return_tensors="pt",
                truncation=False,
            )

            with torch.inference_mode():
                predicted_ids = model.generate(
                    inputs.input_features.to(device),
                    language="arabic",
                    task="transcribe",
                    return_timestamps=True,
                )

            prediction = processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            record = {
                "row_index": row_index,
                "reciter": example["reciter"],
                "duration": example["duration"],
                "reference": example["text"],
                "prediction": prediction,
            }

            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()

            completed[row_index] = record
            print(f"Saved row {row_index} ({len(completed)}/{len(run_rows)} in this run).")

            del inputs, predicted_ids, audio_samples, audio_array
            if device == "mps":
                torch.mps.empty_cache()

    selected_records = [
        completed[int(sample["row_index"])]
        for sample in run_rows
    ]

    references = [record["reference"] for record in selected_records]
    predictions = [record["prediction"] for record in selected_records]

    references_preserved = [
        normalize_text(text, remove_diacritics=False) for text in references
    ]
    predictions_preserved = [
        normalize_text(text, remove_diacritics=False) for text in predictions
    ]
    references_without = [
        normalize_text(text, remove_diacritics=True) for text in references
    ]
    predictions_without = [
        normalize_text(text, remove_diacritics=True) for text in predictions
    ]

    summary = (
        f"Purpose: Experiment 1 pretrained Whisper Small baseline\n"
        f"Dataset: {DATASET_ID}\n"
        f"Dataset revision: {DATASET_REVISION}\n"
        f"Split: test\n"
        f"Examples evaluated: {len(selected_records)}\n"
        f"Model: {MODEL_ID}\n"
        f"Model revision: {MODEL_REVISION}\n"
        f"Device: {device}\n"
        f"WER, diacritics preserved: "
        f"{wer(references_preserved, predictions_preserved):.4f}\n"
        f"CER, diacritics preserved: "
        f"{cer(references_preserved, predictions_preserved):.4f}\n"
        f"WER, diacritics removed: "
        f"{wer(references_without, predictions_without):.4f}\n"
        f"CER, diacritics removed: "
        f"{cer(references_without, predictions_without):.4f}\n"
    )

    SUMMARY.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Predictions saved to: {OUTPUT}")
    print(f"Summary saved to: {SUMMARY}")


if __name__ == "__main__":
    main()