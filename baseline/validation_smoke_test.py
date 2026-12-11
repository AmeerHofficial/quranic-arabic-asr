from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import WhisperForConditionalGeneration, WhisperProcessor

PROJECT = Path("/Volumes/Extreme SSD/Quranic-ASR")
CACHE = PROJECT / "huggingface_cache"
DATASET_ID = "tarteel-ai/everyayah"
DATASET_REVISION = "6ea510862d64f59e555a4a8363eebc0f415621df"
MODEL_ID = "openai/whisper-small"
DEVICE = "mps"

# Read one validation example using streaming.
dataset = load_dataset(
    DATASET_ID,
    split="validation",
    streaming=True,
    revision=DATASET_REVISION,
    cache_dir=str(CACHE / "datasets"),
)
example = next(iter(dataset.take(1)))
audio = example["audio"]

# Record and use the exact Whisper model revision.
model_revision = HfApi().model_info(MODEL_ID).sha

processor = WhisperProcessor.from_pretrained(
    MODEL_ID,
    revision=model_revision,
    cache_dir=str(CACHE / "hub"),
)
model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_ID,
    revision=model_revision,
    cache_dir=str(CACHE / "hub"),
).to(DEVICE)
model.eval()

inputs = processor(
    audio["array"],
    sampling_rate=audio["sampling_rate"],
    return_tensors="pt",
)
input_features = inputs.input_features.to(DEVICE)

with torch.inference_mode():
    predicted_ids = model.generate(
        input_features,
        language="arabic",
        task="transcribe",
    )

prediction = processor.batch_decode(
    predicted_ids,
    skip_special_tokens=True,
)[0].strip()

report = (
    f"Dataset: {DATASET_ID}\n"
    f"Dataset revision: {DATASET_REVISION}\n"
    f"Split: validation (one example; pipeline check only)\n"
    f"Model: {MODEL_ID}\n"
    f"Model revision: {model_revision}\n"
    f"Device: {DEVICE}\n"
    f"Reciter: {example['reciter']}\n"
    f"Duration: {example['duration']:.2f} seconds\n"
    f"Reference: {example['text']}\n"
    f"Prediction: {prediction}\n"
)

log_path = PROJECT / "logs" / "whisper_validation_smoke.txt"
log_path.write_text(report, encoding="utf-8")

print(report)
print(f"Saved report: {log_path}")