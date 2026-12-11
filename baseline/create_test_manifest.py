import csv
import random
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


# The project folder is the parent of the "baseline" folder.
PROJECT = Path(__file__).resolve().parents[1]

DATASET_ID = "tarteel-ai/everyayah"
DATASET_REVISION = "6ea510862d64f59e555a4a8363eebc0f415621df"
SPLIT = "test"

SAMPLE_SIZE = 200
RANDOM_SEED = 42


# Stream only the two metadata fields needed for sample selection.
dataset = load_dataset(
    DATASET_ID,
    split=SPLIT,
    streaming=True,
    revision=DATASET_REVISION,
    cache_dir=str(PROJECT / "huggingface_cache" / "datasets"),
).select_columns(["duration", "reciter"])


# Save each record's position and metadata in memory.
# The row position lets us find the same record again later.
records = []

for row_index, row in enumerate(dataset):
    records.append(
        {
            "row_index": row_index,
            "reciter": row["reciter"],
            "duration": float(row["duration"]),
        }
    )


# Group records by reciter so each reciter can be represented.
records_by_reciter = defaultdict(list)

for record in records:
    records_by_reciter[record["reciter"]].append(record)


reciters = sorted(records_by_reciter)

if SAMPLE_SIZE < len(reciters):
    raise ValueError(
        f"SAMPLE_SIZE must be at least {len(reciters)} "
        "to include every reciter."
    )

if SAMPLE_SIZE > len(records):
    raise ValueError(
        f"SAMPLE_SIZE ({SAMPLE_SIZE}) is larger than the "
        f"test split ({len(records)})."
    )


# Give every reciter one place first.
# Distribute the remaining places in proportion to the remaining
# records available for each reciter.
extra_places = SAMPLE_SIZE - len(reciters)
remaining_records = {
    reciter: len(records_by_reciter[reciter]) - 1
    for reciter in reciters
}
total_remaining = sum(remaining_records.values())

extra_quotas = {
    reciter: extra_places * remaining_records[reciter] / total_remaining
    for reciter in reciters
}

extra_allocations = {
    reciter: int(extra_quotas[reciter])
    for reciter in reciters
}

places_left = extra_places - sum(extra_allocations.values())

# Give any leftover places to the reciters with the largest fractional
# remainders, making the final sample exactly SAMPLE_SIZE records.
fractional_order = sorted(
    reciters,
    key=lambda reciter: (
        extra_quotas[reciter] - extra_allocations[reciter],
        reciter,
    ),
    reverse=True,
)

for reciter in fractional_order[:places_left]:
    extra_allocations[reciter] += 1


sample_counts = {
    reciter: 1 + extra_allocations[reciter]
    for reciter in reciters
}


# Use a fixed seed so the same selection can be recreated.
rng = random.Random(RANDOM_SEED)
selected_records = []

for reciter in reciters:
    selected_records.extend(
        rng.sample(
            records_by_reciter[reciter],
            sample_counts[reciter],
        )
    )


# Keep the manifest in the same order as the original dataset.
selected_records.sort(key=lambda record: record["row_index"])


# Save the sample manifest in the dataset audit folder.
manifest_path = PROJECT / "dataset_audit" / "test_sample_manifest.csv"
manifest_path.parent.mkdir(parents=True, exist_ok=True)

with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["row_index", "reciter", "duration"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(selected_records)


print(f"Dataset: {DATASET_ID}")
print(f"Revision: {DATASET_REVISION}")
print(f"Split: {SPLIT}")
print(f"Metadata records inspected: {len(records)}")
print(f"Sample records selected: {len(selected_records)}")
print(f"Reciter labels represented: {len(reciters)}")
print(f"Random seed: {RANDOM_SEED}")
print(f"Saved manifest: {manifest_path}")
print("Selected records per reciter:")
for reciter in reciters:
    print(f"  {reciter}: {sample_counts[reciter]}")