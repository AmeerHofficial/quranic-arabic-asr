from pathlib import Path

import numpy as np
import torch
from datasets import Audio, load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor


PROJECT = Path("/Volumes/Extreme SSD/Quranic-ASR")
DATASET_ID = "tarteel-ai/everyayah"
DATASET_REVISION = "6ea510862d64f59e555a4a8363eebc0f415621df"
MODEL_ID = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"

# Row 633 is the long recording identified in the 200-record test manifest.
TEST_ROW_INDEX = 633


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading test row {TEST_ROW_INDEX} and model on {device}...")

    dataset = load_dataset(
        DATASET_ID,
        split="test",
        streaming=True,
        revision=DATASET_REVISION,
        cache_dir=str(PROJECT / "huggingface_cache" / "datasets"),
    )

    # Audio is decoded only for the selected row.
    dataset = dataset.cast_column("audio", Audio(decode=True))
    row = next(iter(dataset.skip(TEST_ROW_INDEX).take(1)))

    audio_decoder = row["audio"]
    samples = audio_decoder.get_all_samples()
    audio_array = samples.data.squeeze(0).cpu().numpy()
    sample_rate = samples.sample_rate

    processor = WhisperProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    ).to(device)
    model.eval()

    inputs = processor(
        audio_array.astype(np.float32),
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
    )[0]

    report = (
        f"Dataset: {DATASET_ID}\n"
        f"Dataset revision: {DATASET_REVISION}\n"
        f"Split: test\n"
        f"Test row index: {TEST_ROW_INDEX}\n"
        f"Reciter: {row['reciter']}\n"
        f"Duration: {row['duration']:.2f} seconds\n"
        f"Sample rate: {sample_rate}\n"
        f"Reference: {row['text']}\n"
        f"Prediction: {prediction}\n"
    )

    print(report)
    output_path = PROJECT / "logs" / "longform_test_pilot.txt"
    output_path.write_text(report, encoding="utf-8")
    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()