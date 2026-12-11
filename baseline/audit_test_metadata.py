from collections import Counter
from pathlib import Path

from datasets import load_dataset

PROJECT = Path("/Volumes/Extreme SSD/Quranic-ASR")
DATASET_ID = "tarteel-ai/everyayah"
DATASET_REVISION = "6ea510862d64f59e555a4a8363eebc0f415621df"

dataset = load_dataset(
    DATASET_ID,
    split="test",
    streaming=True,
    revision=DATASET_REVISION,
    cache_dir=str(PROJECT / "huggingface_cache" / "datasets"),
).select_columns(["duration", "reciter"])

rows = list(dataset)
reciter_counts = Counter(row["reciter"] for row in rows)
durations = [row["duration"] for row in rows]

report = (
    f"Dataset: {DATASET_ID}\n"
    f"Revision: {DATASET_REVISION}\n"
    f"Split: test; metadata rows inspected: {len(rows)}\n"
    f"Reciter counts: {dict(reciter_counts)}\n"
    f"Duration range: {min(durations):.2f} to {max(durations):.2f} seconds\n"
)

print(report)
(PROJECT / "logs" / "test_metadata_audit.txt").write_text(
    report,
    encoding="utf-8",
)