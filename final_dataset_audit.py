from pathlib import Path
from PIL import Image
import hashlib
from collections import Counter, defaultdict
import sys

# ============================================================
# RoadVision - FINAL DATASET AUDIT
# ============================================================
# READ-ONLY
#
# This script DOES NOT modify, delete, rename, or move files.
#
# Checks:
#   1. Directory structure
#   2. Image/label counts
#   3. Image <-> label pairing
#   4. Duplicate filenames
#   5. Corrupt/unreadable images
#   6. YOLO annotation format
#   7. Invalid class IDs
#   8. Invalid bounding boxes
#   9. Empty label files
#  10. Class distribution
#  11. Transverse-crack statistics
#  12. Exact duplicate image content
#  13. Train/validation leakage
#  14. data.yaml presence/content
#  15. Cache files
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\VICTUS\OneDrive\Documents\RoadVision\dataset_rebuilt"
)

EXPECTED_TRAIN_IMAGES = 8005
EXPECTED_VAL_IMAGES = 2001

CLASS_NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}

VALID_CLASS_IDS = set(CLASS_NAMES.keys())

VALID_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


SPLITS = {
    "train": {
        "images": ROOT / "images" / "train",
        "labels": ROOT / "labels" / "train",
    },
    "val": {
        "images": ROOT / "images" / "val",
        "labels": ROOT / "labels" / "val",
    },
}


# ============================================================
# GLOBAL STORAGE
# ============================================================

all_problems = []

split_stats = {}

image_hashes = defaultdict(list)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def image_key(path):
    """
    Image/label matching key.

    Example:
        India_000123.jpg
        India_000123.txt

    Both become:
        india_000123
    """
    return path.stem.lower()


def add_problem(message):
    all_problems.append(message)


def print_separator():
    print("=" * 80)


# ============================================================
# BASIC DIRECTORY STRUCTURE
# ============================================================

print_separator()
print("ROADVISION - FINAL DATASET AUDIT")
print_separator()

print()
print("READ-ONLY AUDIT")
print("NO FILES WILL BE MODIFIED.")
print()

print(f"Dataset root:")
print(f"  {ROOT}")
print()


required_directories = [
    ROOT,
    ROOT / "images",
    ROOT / "labels",
    ROOT / "images" / "train",
    ROOT / "images" / "val",
    ROOT / "labels" / "train",
    ROOT / "labels" / "val",
]

print("Checking directory structure...")
print()

for directory in required_directories:

    if directory.exists() and directory.is_dir():

        print(f"✓ {directory}")

    else:

        print(f"✗ MISSING: {directory}")

        add_problem(
            f"Missing required directory: {directory}"
        )

print()


# ============================================================
# DATA.YAML CHECK
# ============================================================

print_separator()
print("DATA.YAML CHECK")
print_separator()
print()

yaml_path = ROOT / "data.yaml"

if not yaml_path.exists():

    print("✗ data.yaml is missing.")

    add_problem("data.yaml is missing.")

else:

    print(f"✓ data.yaml found: {yaml_path}")

    try:

        yaml_text = yaml_path.read_text(
            encoding="utf-8"
        )

        print()
        print("data.yaml contents:")
        print("-" * 50)
        print(yaml_text)
        print("-" * 50)

        required_yaml_terms = [
            "train:",
            "val:",
            "names:",
        ]

        for term in required_yaml_terms:

            if term in yaml_text:

                print(f"✓ Found: {term}")

            else:

                print(f"⚠ Missing expected entry: {term}")

                add_problem(
                    f"data.yaml appears to be missing: {term}"
                )

    except Exception as e:

        print(f"✗ Could not read data.yaml: {e}")

        add_problem(
            f"Could not read data.yaml: {e}"
        )

print()


# ============================================================
# SPLIT AUDIT
# ============================================================

def audit_split(split_name, image_dir, label_dir):

    print_separator()
    print(f"{split_name.upper()} DATASET")
    print_separator()
    print()

    problems = []

    # --------------------------------------------------------
    # Find files
    # --------------------------------------------------------

    try:

        images = [
            p
            for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
        ]

    except Exception as e:

        print(f"✗ Could not read image directory: {e}")

        add_problem(
            f"{split_name}: could not read image directory: {e}"
        )

        return

    try:

        labels = [
            p
            for p in label_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".txt"
        ]

    except Exception as e:

        print(f"✗ Could not read label directory: {e}")

        add_problem(
            f"{split_name}: could not read label directory: {e}"
        )

        return

    # --------------------------------------------------------
    # Basic counts
    # --------------------------------------------------------

    print(f"Images found : {len(images)}")
    print(f"Labels found : {len(labels)}")
    print()

    expected_count = (
        EXPECTED_TRAIN_IMAGES
        if split_name == "train"
        else EXPECTED_VAL_IMAGES
    )

    if len(images) == expected_count:

        print(
            f"✓ Image count matches expected {expected_count}."
        )

    else:

        print(
            f"⚠ Expected {expected_count} images, "
            f"found {len(images)}."
        )

        problems.append(
            f"{split_name}: expected {expected_count} "
            f"images but found {len(images)}."
        )

    if len(images) == len(labels):

        print("✓ Image/label counts match.")

    else:

        print("✗ Image/label counts DO NOT match.")

        problems.append(
            f"{split_name}: image/label count mismatch."
        )

    print()

    # --------------------------------------------------------
    # Build filename maps
    # --------------------------------------------------------

    image_by_stem = defaultdict(list)
    label_by_stem = defaultdict(list)

    for p in images:

        image_by_stem[image_key(p)].append(p)

    for p in labels:

        label_by_stem[image_key(p)].append(p)

    # --------------------------------------------------------
    # Duplicate filenames
    # --------------------------------------------------------

    duplicate_image_names = {
        k: v
        for k, v in image_by_stem.items()
        if len(v) > 1
    }

    duplicate_label_names = {
        k: v
        for k, v in label_by_stem.items()
        if len(v) > 1
    }

    print(
        f"Duplicate image stems : "
        f"{len(duplicate_image_names)}"
    )

    print(
        f"Duplicate label stems : "
        f"{len(duplicate_label_names)}"
    )

    if duplicate_image_names:

        for stem, paths in duplicate_image_names.items():

            problems.append(
                f"{split_name}: duplicate image stem "
                f"'{stem}'"
            )

    if duplicate_label_names:

        for stem, paths in duplicate_label_names.items():

            problems.append(
                f"{split_name}: duplicate label stem "
                f"'{stem}'"
            )

    print()

    # --------------------------------------------------------
    # Missing / orphan labels
    # --------------------------------------------------------

    missing_labels = [
        p
        for p in images
        if image_key(p) not in label_by_stem
    ]

    orphan_labels = [
        p
        for p in labels
        if image_key(p) not in image_by_stem
    ]

    print(f"Missing labels : {len(missing_labels)}")
    print(f"Orphan labels  : {len(orphan_labels)}")

    if missing_labels:

        for p in missing_labels[:20]:

            problems.append(
                f"{split_name}: missing label "
                f"for {p.name}"
            )

    if orphan_labels:

        for p in orphan_labels[:20]:

            problems.append(
                f"{split_name}: orphan label "
                f"{p.name}"
            )

    print()

    # --------------------------------------------------------
    # Image integrity + hashes
    # --------------------------------------------------------

    unreadable_images = []

    print("Checking image files...")

    for p in images:

        try:

            # First verify file structure
            with Image.open(p) as im:

                im.verify()

            # Then reopen and actually load pixels
            with Image.open(p) as im:

                im.load()

                width, height = im.size

                if width <= 0 or height <= 0:

                    raise ValueError(
                        "invalid image dimensions"
                    )

            # SHA-256 hash
            file_hash = hashlib.sha256(
                p.read_bytes()
            ).hexdigest()

            image_hashes[file_hash].append(
                (split_name, p)
            )

        except Exception as e:

            unreadable_images.append(
                (p, str(e))
            )

            problems.append(
                f"{split_name}: corrupt/unreadable "
                f"image {p.name}: {e}"
            )

    print(
        f"Unreadable/corrupt images : "
        f"{len(unreadable_images)}"
    )

    print()

    # --------------------------------------------------------
    # YOLO annotation validation
    # --------------------------------------------------------

    malformed_labels = []
    invalid_class_ids = []
    invalid_coordinates = []
    empty_labels = []

    class_counts = Counter()

    class_image_counts = Counter()

    transverse_images = 0
    transverse_instances = 0

    total_annotation_lines = 0

    print("Checking YOLO annotations...")

    for label in labels:

        try:

            raw = label.read_text(
                encoding="utf-8-sig"
            )

        except Exception as e:

            malformed_labels.append(
                (
                    label,
                    f"cannot read file: {e}",
                )
            )

            problems.append(
                f"{split_name}: cannot read "
                f"{label.name}"
            )

            continue

        lines = raw.splitlines()

        # ----------------------------------------------------
        # Empty label file
        # ----------------------------------------------------

        if not any(line.strip() for line in lines):

            empty_labels.append(label)

            continue

        classes_in_this_image = set()

        transverse_here = 0

        # ----------------------------------------------------
        # Every annotation line
        # ----------------------------------------------------

        for line_no, line in enumerate(lines, 1):

            line = line.strip()

            if not line:

                continue

            total_annotation_lines += 1

            parts = line.split()

            # YOLO:
            #
            # class
            # x_center
            # y_center
            # width
            # height
            #
            # exactly 5 values
            # ------------------------------------------------

            if len(parts) != 5:

                malformed_labels.append(
                    (
                        label,
                        f"line {line_no}: "
                        f"expected 5 values, "
                        f"got {len(parts)}",
                    )
                )

                problems.append(
                    f"{split_name}: malformed "
                    f"annotation {label.name}, "
                    f"line {line_no}"
                )

                continue

            try:

                class_id = int(parts[0])

                coords = [
                    float(x)
                    for x in parts[1:]
                ]

            except ValueError:

                malformed_labels.append(
                    (
                        label,
                        f"line {line_no}: "
                        f"non-numeric value",
                    )
                )

                problems.append(
                    f"{split_name}: non-numeric "
                    f"annotation in "
                    f"{label.name}, "
                    f"line {line_no}"
                )

                continue

            # ------------------------------------------------
            # Class ID
            # ------------------------------------------------

            class_counts[class_id] += 1

            classes_in_this_image.add(class_id)

            if class_id not in VALID_CLASS_IDS:

                invalid_class_ids.append(
                    (
                        label,
                        line_no,
                        class_id,
                    )
                )

                problems.append(
                    f"{split_name}: invalid "
                    f"class ID {class_id} "
                    f"in {label.name}, "
                    f"line {line_no}"
                )

            # ------------------------------------------------
            # Bounding box coordinates
            # ------------------------------------------------

            if any(
                x < 0 or x > 1
                for x in coords
            ):

                invalid_coordinates.append(
                    (
                        label,
                        line_no,
                        coords,
                    )
                )

                problems.append(
                    f"{split_name}: invalid "
                    f"coordinates in "
                    f"{label.name}, "
                    f"line {line_no}"
                )

            # ------------------------------------------------
            # Width / height
            # ------------------------------------------------

            if coords[2] <= 0 or coords[3] <= 0:

                invalid_coordinates.append(
                    (
                        label,
                        line_no,
                        coords,
                    )
                )

                problems.append(
                    f"{split_name}: zero/negative "
                    f"bbox size in "
                    f"{label.name}, "
                    f"line {line_no}"
                )

            # ------------------------------------------------
            # Transverse crack
            # ------------------------------------------------

            if class_id == 1:

                transverse_here += 1

        # ----------------------------------------------------
        # Count images containing each class
        # ----------------------------------------------------

        for class_id in classes_in_this_image:

            class_image_counts[class_id] += 1

        if transverse_here:

            transverse_images += 1

            transverse_instances += transverse_here

    # --------------------------------------------------------
    # Annotation summary
    # --------------------------------------------------------

    print(
        f"Total annotation instances : "
        f"{total_annotation_lines}"
    )

    print(
        f"Malformed annotations       : "
        f"{len(malformed_labels)}"
    )

    print(
        f"Invalid class IDs           : "
        f"{len(invalid_class_ids)}"
    )

    print(
        f"Invalid bounding boxes      : "
        f"{len(invalid_coordinates)}"
    )

    print(
        f"Empty annotation files      : "
        f"{len(empty_labels)}"
    )

    print()

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    print("CLASS DISTRIBUTION")
    print("-" * 80)

    total_instances = sum(class_counts.values())

    for class_id in sorted(CLASS_NAMES):

        name = CLASS_NAMES[class_id]

        instances = class_counts[class_id]

        image_count = class_image_counts[class_id]

        if total_instances:

            percentage = (
                instances
                / total_instances
                * 100
            )

        else:

            percentage = 0

        print(
            f"Class {class_id} - {name:<20} "
            f"instances: {instances:<6} "
            f"images: {image_count:<6} "
            f"share: {percentage:6.2f}%"
        )

    print()

    # --------------------------------------------------------
    # Transverse crack details
    # --------------------------------------------------------

    print("TRANSVERSE CRACK CHECK")
    print("-" * 80)

    print(
        f"Images containing transverse cracks : "
        f"{transverse_images}"
    )

    print(
        f"Transverse-crack instances          : "
        f"{transverse_instances}"
    )

    if len(images):

        transverse_image_percentage = (
            transverse_images
            / len(images)
            * 100
        )

    else:

        transverse_image_percentage = 0

    print(
        f"Percentage of images containing "
        f"transverse cracks                  : "
        f"{transverse_image_percentage:.2f}%"
    )

    print()

    # --------------------------------------------------------
    # Save stats
    # --------------------------------------------------------

    split_stats[split_name] = {

        "images": len(images),

        "labels": len(labels),

        "missing_labels": len(missing_labels),

        "orphan_labels": len(orphan_labels),

        "duplicate_image_names":
            len(duplicate_image_names),

        "duplicate_label_names":
            len(duplicate_label_names),

        "unreadable_images":
            len(unreadable_images),

        "malformed_labels":
            len(malformed_labels),

        "invalid_class_ids":
            len(invalid_class_ids),

        "invalid_coordinates":
            len(invalid_coordinates),

        "empty_labels":
            len(empty_labels),

        "class_counts":
            class_counts,

        "class_image_counts":
            class_image_counts,

        "transverse_images":
            transverse_images,

        "transverse_instances":
            transverse_instances,

        "total_instances":
            total_instances,
    }

    all_problems.extend(problems)


# ============================================================
# RUN TRAIN + VAL AUDIT
# ============================================================

for split_name, paths in SPLITS.items():

    audit_split(
        split_name,
        paths["images"],
        paths["labels"],
    )


# ============================================================
# CROSS-SPLIT EXACT DUPLICATE CHECK
# ============================================================

print_separator()
print("TRAIN / VALIDATION LEAKAGE CHECK")
print_separator()
print()

cross_split_duplicates = []

for digest, entries in image_hashes.items():

    splits_present = {
        split
        for split, _ in entries
    }

    if len(splits_present) > 1:

        cross_split_duplicates.append(
            entries
        )


if cross_split_duplicates:

    print(
        "✗ EXACT IMAGE DUPLICATES FOUND "
        "BETWEEN TRAIN AND VALIDATION."
    )

    print(
        f"Duplicate groups: "
        f"{len(cross_split_duplicates)}"
    )

    for entries in cross_split_duplicates[:20]:

        print()
        print("Duplicate group:")

        for split, path in entries:

            print(
                f"  {split}: {path.name}"
            )

    add_problem(
        "Exact duplicate image content "
        "exists across train and validation."
    )

else:

    print(
        "✓ Exact image duplicates across "
        "train/validation: 0"
    )

print()


# ============================================================
# WITHIN-SPLIT EXACT DUPLICATE CHECK
# ============================================================

print_separator()
print("WITHIN-SPLIT DUPLICATE IMAGE CHECK")
print_separator()
print()

within_split_duplicate_groups = []

for digest, entries in image_hashes.items():

    for split_name in {"train", "val"}:

        same_split = [
            (split, path)
            for split, path in entries
            if split == split_name
        ]

        if len(same_split) > 1:

            within_split_duplicate_groups.append(
                same_split
            )


if within_split_duplicate_groups:

    print(
        "⚠ Exact duplicate image content "
        "exists within a split."
    )

    print(
        f"Duplicate groups: "
        f"{len(within_split_duplicate_groups)}"
    )

    for group in within_split_duplicate_groups[:20]:

        print()
        print("Duplicate group:")

        for split, path in group:

            print(
                f"  {split}: {path.name}"
            )

else:

    print(
        "✓ Exact duplicate image content "
        "within train/val: 0"
    )

print()


# ============================================================
# CACHE FILE CHECK
# ============================================================

print_separator()
print("CACHE FILE CHECK")
print_separator()
print()

cache_files = list(
    ROOT.rglob("*.cache")
)

if cache_files:

    print(
        f"Found {len(cache_files)} cache file(s):"
    )

    for cache in cache_files:

        size_mb = cache.stat().st_size / (
            1024 * 1024
        )

        print(
            f"  {cache.relative_to(ROOT)} "
            f"({size_mb:.2f} MB)"
        )

    print()
    print(
        "ℹ Cache files should NOT be uploaded "
        "to Kaggle."
    )

    print(
        "ℹ Kaggle/Ultralytics can regenerate "
        "its own cache."
    )

else:

    print("✓ No .cache files found.")

print()


# ============================================================
# UNEXPECTED FILE CHECK
# ============================================================

print_separator()
print("DATASET CONTENT CHECK")
print_separator()
print()

unexpected_files = []

allowed_root_files = {
    "data.yaml",
}

for item in ROOT.iterdir():

    if item.is_file():

        if item.name not in allowed_root_files:

            if item.suffix.lower() != ".cache":

                unexpected_files.append(item)


if unexpected_files:

    print(
        "⚠ Unexpected files found in dataset root:"
    )

    for file in unexpected_files:

        print(
            f"  {file.name}"
        )

else:

    print(
        "✓ No unexpected non-cache files "
        "found in dataset root."
    )

print()


# ============================================================
# FINAL SUMMARY
# ============================================================

print_separator()
print("FINAL SUMMARY")
print_separator()
print()

train = split_stats.get(
    "train",
    {}
)

val = split_stats.get(
    "val",
    {}
)

print(
    f"Train images : "
    f"{train.get('images', 0)}"
)

print(
    f"Train labels : "
    f"{train.get('labels', 0)}"
)

print(
    f"Val images   : "
    f"{val.get('images', 0)}"
)

print(
    f"Val labels   : "
    f"{val.get('labels', 0)}"
)

print()

print("Expected:")
print(
    f"Train images : "
    f"{EXPECTED_TRAIN_IMAGES}"
)

print(
    f"Val images   : "
    f"{EXPECTED_VAL_IMAGES}"
)

print()


# ============================================================
# TRAIN/VAL COUNT CHECK
# ============================================================

if train.get("images") == EXPECTED_TRAIN_IMAGES:

    print(
        "✓ Training image count is correct."
    )

else:

    print(
        "✗ Training image count differs "
        "from expected."
    )


if val.get("images") == EXPECTED_VAL_IMAGES:

    print(
        "✓ Validation image count is correct."
    )

else:

    print(
        "✗ Validation image count differs "
        "from expected."
    )


if (
    train.get("images")
    == train.get("labels")
):

    print(
        "✓ Training image/label counts match."
    )

else:

    print(
        "✗ Training image/label counts "
        "DO NOT match."
    )


if (
    val.get("images")
    == val.get("labels")
):

    print(
        "✓ Validation image/label counts match."
    )

else:

    print(
        "✗ Validation image/label counts "
        "DO NOT match."
    )


print()


# ============================================================
# FINAL RESULT
# ============================================================

print_separator()

if not all_problems:

    print("RESULT: DATASET AUDIT PASSED")
    print()
    print(
        "No structural, pairing, image-integrity, "
        "annotation, or train/validation leakage "
        "problems were detected."
    )
    print()
    print(
        "The dataset is ready for the next review "
        "step before Kaggle upload."
    )

else:

    print(
        "RESULT: DATASET AUDIT FOUND "
        f"{len(all_problems)} ISSUE(S)"
    )

    print()
    print(
        "DO NOT upload to Kaggle yet."
    )

    print()
    print("Issues detected:")

    for i, problem in enumerate(
        all_problems[:100],
        1
    ):

        print(
            f"{i}. {problem}"
        )

    if len(all_problems) > 100:

        print()
        print(
            f"... and "
            f"{len(all_problems) - 100} "
            f"additional issue(s)."
        )

print_separator()

print()
print("AUDIT COMPLETE.")
print("No files were modified.")