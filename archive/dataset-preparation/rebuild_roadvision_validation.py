"""
RoadVision - Rebuild Train/Validation Split
-------------------------------------------
READ-ONLY with respect to the existing dataset.

Creates a NEW sibling dataset:
    RoadVision/dataset_rebuilt/

It combines the current train + val pools, then creates a deterministic
~80/20 image-level multilabel-stratified split.

Images containing multiple classes count toward every class they contain.
Images with no retained annotations are treated as background.

The original dataset is NEVER modified or deleted.
"""

from pathlib import Path
from collections import Counter
import random
import shutil
import hashlib

# ============================================================
# CONFIG
# ============================================================

DATASET = Path(r"C:\Users\VICTUS\OneDrive\Documents\RoadVision\dataset")
OUTPUT = DATASET.parent / "dataset_rebuilt"

VAL_RATIO = 0.20
SEED = 42

CLASS_NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ============================================================
# SAFETY
# ============================================================

if not DATASET.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET}")

if OUTPUT.exists():
    raise FileExistsError(
        f"\nOutput already exists:\n  {OUTPUT}\n\n"
        "Delete/rename that folder manually if you want to run this again."
    )

for required in [
    DATASET / "images" / "train",
    DATASET / "images" / "val",
    DATASET / "labels" / "train",
    DATASET / "labels" / "val",
]:
    if not required.exists():
        raise FileNotFoundError(f"Required directory missing: {required}")

# ============================================================
# COLLECT ALL IMAGE/LABEL PAIRS
# ============================================================

print("=" * 80)
print("ROADVISION - REBUILD VALIDATION SPLIT")
print("=" * 80)
print()
print("Original dataset:")
print(f"  {DATASET}")
print()
print("New dataset:")
print(f"  {OUTPUT}")
print()
print("The original dataset will NOT be modified.")
print()

records = []
seen_stems = set()

for split in ("train", "val"):
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        stem = image_path.stem
        key = stem.lower()

        if key in seen_stems:
            raise RuntimeError(
                f"Duplicate image stem across source splits: {stem}"
            )

        label_path = label_dir / f"{stem}.txt"

        if not label_path.exists():
            raise RuntimeError(
                f"Missing label for image:\n  {image_path}\n"
                f"Expected:\n  {label_path}"
            )

        classes = set()
        line_count = 0

        with label_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split()

                if len(parts) != 5:
                    raise RuntimeError(
                        f"Malformed annotation:\n"
                        f"  {label_path}:{line_no}\n"
                        f"  {line}"
                    )

                try:
                    class_id = int(float(parts[0]))
                except ValueError:
                    raise RuntimeError(
                        f"Invalid class ID:\n"
                        f"  {label_path}:{line_no}"
                    )

                if class_id not in CLASS_NAMES:
                    raise RuntimeError(
                        f"Invalid class ID {class_id}:\n"
                        f"  {label_path}:{line_no}"
                    )

                classes.add(class_id)
                line_count += 1

        records.append(
            {
                "stem": stem,
                "image": image_path,
                "label": label_path,
                "classes": classes,
                "background": line_count == 0,
            }
        )

        seen_stems.add(key)

print(f"Total images collected : {len(records)}")
print()

# ============================================================
# SOURCE DISTRIBUTION
# ============================================================

print("=" * 80)
print("SOURCE DATASET DISTRIBUTION")
print("=" * 80)

source_counts = Counter()
source_images = Counter()
background_count = 0

for r in records:
    if r["background"]:
        background_count += 1
    for c in r["classes"]:
        source_counts[c] += 1
        source_images[c] += 1

print(f"Background images: {background_count}")

for c in CLASS_NAMES:
    print(
        f"Class {c} - {CLASS_NAMES[c]:18s}: "
        f"{source_counts[c]:5d} images containing class"
    )

# ============================================================
# TARGET VALIDATION SIZE
# ============================================================

total = len(records)
target_val = round(total * VAL_RATIO)
target_train = total - target_val

print()
print("=" * 80)
print("TARGET SPLIT")
print("=" * 80)
print(f"Total images       : {total}")
print(f"Validation ratio   : {VAL_RATIO:.0%}")
print(f"Target validation  : {target_val}")
print(f"Target training    : {target_train}")

# ============================================================
# MULTILABEL STRATIFIED SELECTION
# ============================================================
#
# We select validation images while trying to match approximately
# VAL_RATIO of the image-level presence of each class.
#
# This is multilabel-aware:
# an image containing classes 0 + 3 contributes to both targets.
#
# Background images get their own target.
# ============================================================

target_counts = {
    c: round(source_counts[c] * VAL_RATIO)
    for c in CLASS_NAMES
}

target_background = round(background_count * VAL_RATIO)

# Candidate lists by class/background.
candidates_by_class = {c: set() for c in CLASS_NAMES}
background_candidates = set()

for i, r in enumerate(records):
    if r["background"]:
        background_candidates.add(i)

    for c in r["classes"]:
        candidates_by_class[c].add(i)

selected = set()
current_counts = Counter()
current_background = 0

# Deterministic random tie-breaking.
rng = random.Random(SEED)

# We assign a random rank once so ties remain deterministic.
random_rank = {i: rng.random() for i in range(total)}

def class_need_score(i):
    """How useful is image i for satisfying remaining class targets?"""
    r = records[i]
    score = 0.0

    for c in r["classes"]:
        target = target_counts[c]
        current = current_counts[c]

        if current >= target:
            continue

        # Give rarer classes more weight.
        rarity_weight = 1.0 / max(source_counts[c], 1)

        deficit = target - current
        score += deficit * rarity_weight

    return score


# Iteratively select the image that best satisfies remaining
# class-level targets. Transverse crack is automatically included
# because it has its own target.
while len(selected) < target_val:
    remaining = [i for i in range(total) if i not in selected]

    # First prioritize classes whose validation targets are not met.
    unmet_classes = [
        c for c in CLASS_NAMES
        if current_counts[c] < target_counts[c]
    ]

    if unmet_classes:
        # Pick the class with the largest relative remaining deficit.
        class_to_fill = max(
            unmet_classes,
            key=lambda c: (
                (target_counts[c] - current_counts[c])
                / max(target_counts[c], 1),
                random_rank[next(iter(candidates_by_class[c] - selected))]
                if (candidates_by_class[c] - selected)
                else 0,
            ),
        )

        pool = candidates_by_class[class_to_fill] - selected

        if pool:
            best = max(
                pool,
                key=lambda i: (
                    class_need_score(i),
                    len(records[i]["classes"]),
                    random_rank[i],
                ),
            )
        else:
            # Should not happen for a valid dataset.
            best = max(
                remaining,
                key=lambda i: (class_need_score(i), random_rank[i]),
            )
    else:
        # All class targets are met. Fill remaining validation slots.
        # Prefer background until its target is met, then random fill.
        remaining_background = background_candidates - selected

        if current_background < target_background and remaining_background:
            best = max(
                remaining_background,
                key=lambda i: random_rank[i],
            )
        else:
            best = max(
                remaining,
                key=lambda i: random_rank[i],
            )

    selected.add(best)

    if records[best]["background"]:
        current_background += 1

    for c in records[best]["classes"]:
        current_counts[c] += 1

# ============================================================
# SHUFFLE / ASSIGN
# ============================================================

val_indices = sorted(selected, key=lambda i: random_rank[i])
train_indices = [i for i in range(total) if i not in selected]

assert len(val_indices) == target_val
assert len(train_indices) == target_train
assert not (set(val_indices) & set(train_indices))

# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for split in ("train", "val"):
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)

# ============================================================
# COPY FILES
# ============================================================

print()
print("=" * 80)
print("COPYING FILES")
print("=" * 80)

def copy_split(indices, split):
    for n, i in enumerate(indices, 1):
        r = records[i]

        shutil.copy2(
            r["image"],
            OUTPUT / "images" / split / r["image"].name,
        )

        shutil.copy2(
            r["label"],
            OUTPUT / "labels" / split / r["label"].name,
        )

        if n % 1000 == 0 or n == len(indices):
            print(f"  {split}: {n}/{len(indices)}")

copy_split(train_indices, "train")
copy_split(val_indices, "val")

# ============================================================
# WRITE KAGGLE-FRIENDLY DATA.YAML
# ============================================================

yaml_text = """# RoadVision dataset
# Kaggle-friendly relative paths

path: .
train: images/train
val: images/val

names:
  0: longitudinal_crack
  1: transverse_crack
  2: alligator_crack
  3: pothole
"""

(OUTPUT / "data.yaml").write_text(yaml_text, encoding="utf-8")

# ============================================================
# VERIFY OUTPUT
# ============================================================

print()
print("=" * 80)
print("VERIFYING REBUILT DATASET")
print("=" * 80)

def verify_split(split):
    image_dir = OUTPUT / "images" / split
    label_dir = OUTPUT / "labels" / split

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = [
        p for p in label_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    ]

    image_stems = {p.stem.lower() for p in images}
    label_stems = {p.stem.lower() for p in labels}

    missing = image_stems - label_stems
    orphan = label_stems - image_stems

    if missing or orphan:
        raise RuntimeError(
            f"{split}: image/label mismatch. "
            f"Missing={len(missing)}, Orphan={len(orphan)}"
        )

    counts = Counter()
    images_with_class = Counter()
    backgrounds = 0

    for label in labels:
        classes_here = set()

        with label.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue

                c = int(float(parts[0]))
                counts[c] += 1
                classes_here.add(c)

        for c in classes_here:
            images_with_class[c] += 1

        if not classes_here:
            backgrounds += 1

    return {
        "images": len(images),
        "labels": len(labels),
        "instances": sum(counts.values()),
        "class_instances": counts,
        "class_images": images_with_class,
        "backgrounds": backgrounds,
    }

train_stats = verify_split("train")
val_stats = verify_split("val")

# ============================================================
# CHECK CROSS-SPLIT DUPLICATES
# ============================================================

print()
print("Checking for exact image duplicates across rebuilt splits...")

def image_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

train_hashes = {}
for p in (OUTPUT / "images" / "train").iterdir():
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
        train_hashes[image_hash(p)] = p.name

cross_duplicates = []

for p in (OUTPUT / "images" / "val").iterdir():
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
        h = image_hash(p)
        if h in train_hashes:
            cross_duplicates.append((train_hashes[h], p.name))

if cross_duplicates:
    raise RuntimeError(
        f"Found {len(cross_duplicates)} exact duplicate image(s) "
        "across rebuilt train/validation."
    )

print("✓ No exact image duplicates across rebuilt splits.")

# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 80)
print("REBUILT DATASET SUMMARY")
print("=" * 80)

print()
print("TRAIN")
print("-" * 80)
print(f"Images      : {train_stats['images']}")
print(f"Labels      : {train_stats['labels']}")
print(f"Annotations : {train_stats['instances']}")
print(f"Background  : {train_stats['backgrounds']}")

for c in CLASS_NAMES:
    inst = train_stats["class_instances"][c]
    imgs = train_stats["class_images"][c]
    share = (inst / train_stats["instances"] * 100) if train_stats["instances"] else 0
    print(
        f"Class {c} - {CLASS_NAMES[c]:18s}: "
        f"{inst:5d} instances | {imgs:5d} images | {share:6.2f}%"
    )

print()
print("VALIDATION")
print("-" * 80)
print(f"Images      : {val_stats['images']}")
print(f"Labels      : {val_stats['labels']}")
print(f"Annotations : {val_stats['instances']}")
print(f"Background  : {val_stats['backgrounds']}")

for c in CLASS_NAMES:
    inst = val_stats["class_instances"][c]
    imgs = val_stats["class_images"][c]
    share = (inst / val_stats["instances"] * 100) if val_stats["instances"] else 0
    print(
        f"Class {c} - {CLASS_NAMES[c]:18s}: "
        f"{inst:5d} instances | {imgs:5d} images | {share:6.2f}%"
    )

print()
print("=" * 80)
print("VALIDATION IMAGE-LEVEL CLASS COVERAGE")
print("=" * 80)

for c in CLASS_NAMES:
    imgs = val_stats["class_images"][c]
    pct = imgs / val_stats["images"] * 100
    print(
        f"{CLASS_NAMES[c]:18s}: "
        f"{imgs:5d} images / {val_stats['images']} "
        f"({pct:6.2f}%)"
    )

bg_pct = val_stats["backgrounds"] / val_stats["images"] * 100
print(
    f"{'background':18s}: "
    f"{val_stats['backgrounds']:5d} images / {val_stats['images']} "
    f"({bg_pct:6.2f}%)"
)

print()
print("=" * 80)
print("RESULT")
print("=" * 80)
print()
print("✓ Rebuilt dataset created successfully.")
print("✓ Original dataset was not modified.")
print("✓ Image/label pairs were preserved.")
print("✓ Train/validation image counts are correct.")
print("✓ No exact image duplicates cross the new split.")
print()
print(f"New dataset:")
print(f"  {OUTPUT}")
print()
print("IMPORTANT:")
print("Do NOT upload the old dataset to Kaggle.")
print("Review the class distribution above first.")
print("If it looks correct, upload dataset_rebuilt instead.")
print("=" * 80)
