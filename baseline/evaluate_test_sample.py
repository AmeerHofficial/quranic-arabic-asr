import csv
import unicodedata
from pathlib import Path

import torch
from datasets import Audio, load_dataset
from jiwer import cer, wer
from transformers import WhisperForConditionalGeneration, WhisperProcessor


PROJECT = Path("/Volumes/Extreme SSD/Quranic-ASR")
CACHE = PROJECT / "huggingface_cache"
MANIFEST = PROJECT / "dataset_audit" / "test_sample_manifest.csv"

DATASET_ID = "tarteel-ai/everyayah"
DATASET_REVISION = "6ea510862d64f59e555a4a8363eebc0f415621df"

MODEL_ID = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def normalize_text(text, remove_diacritics):
    """Apply the documented text rules before calculating WER and CER."""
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


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    with MANIFEST.open(encoding="utf-8", newline="") as file:
        first_sample = next(csv.DictReader(file))

    row_index = int(first_sample["row_index"])
    print(f"Checking manifest row {row_index} on {device}...")
    print("This check processes one test recording only.")

    dataset = load_dataset(
        DATASET_ID,
        split="test",
        streaming=True,
        revision=DATASET_REVISION,
        cache_dir=str(CACHE / "datasets"),
    )
    dataset = dataset.cast_column("audio", Audio(decode=True))
    example = next(iter(dataset.skip(row_index).take(1)))

    audio_samples = example["audio"].get_all_samples()
    audio_array = audio_samples.data.squeeze(0).cpu().numpy()
    sample_rate = audio_samples.sample_rate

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

    inputs = processor(
        audio_array,
        sampling_rate=sample_rate,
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
    )[0].strip()

    reference = example["text"]

    reference_preserved = normalize_text(reference, remove_diacritics=False)
    prediction_preserved = normalize_text(prediction, remove_diacritics=False)
    reference_without = normalize_text(reference, remove_diacritics=True)
    prediction_without = normalize_text(prediction, remove_diacritics=True)

    report = (
        f"Purpose: one-record scoring check; not a benchmark result\n"
        f"Dataset: {DATASET_ID}\n"
        f"Dataset revision: {DATASET_REVISION}\n"
        f"Model: {MODEL_ID}\n"
        f"Model revision: {MODEL_REVISION}\n"
        f"Split: test\n"
        f"Manifest row index: {row_index}\n"
        f"Reciter: {example['reciter']}\n"
        f"Duration: {example['duration']:.2f} seconds\n"
        f"Device: {device}\n"
        f"Reference: {reference}\n"
        f"Prediction: {prediction}\n"
        f"WER, diacritics preserved: "
        f"{wer(reference_preserved, prediction_preserved):.4f}\n"
        f"CER, diacritics preserved: "
        f"{cer(reference_preserved, prediction_preserved):.4f}\n"
        f"WER, diacritics removed: "
        f"{wer(reference_without, prediction_without):.4f}\n"
        f"CER, diacritics removed: "
        f"{cer(reference_without, prediction_without):.4f}\n"
    )

    output_path = PROJECT / "logs" / "whisper_test_single_sample_check.txt"
    output_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()