from pathlib import Path
from collections import Counter
import random
import shutil
import xml.etree.ElementTree as ET

# ============================================================
# ROADVISION: RDD2022 -> YOLO DATASET
# ============================================================

# -------------------------
# Configuration
# -------------------------

PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_DIR = Path(r"D:\dataset_roads\RDD2022_released_through_CRDDC2022\RDD2022")
OUTPUT_DIR = PROJECT_DIR / "dataset_rebuilt"

VAL_RATIO = 0.20
RANDOM_SEED = 42

# False: stop if the output directory already exists.
# True: delete and regenerate the output directory.
# The script never deletes or modifies SOURCE_DIR.
OVERWRITE_OUTPUT = False

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# XML annotation label -> YOLO class ID
CLASS_MAP = {
    "D00": 0,
    "D01": 0,
    "D0w0": 0,

    "D10": 1,
    "D11": 1,

    "D20": 2,

    "D40": 3,
}

CLASS_NAMES = [
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole",
]

# Labels we intentionally exclude from this four-class model.
KNOWN_EXCLUDED_LABELS = {
    "D43",
    "D44",
    "D50",
    "Repair",
    "Block crack",
}


# ============================================================
# Helpers
# ============================================================

def find_country_folders():
    """Find country/source folders containing training images and XMLs."""

    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(
            f"Source directory not found:\n{SOURCE_DIR}\n\n"
            "Update SOURCE_DIR at the top of this script."
        )

    folders = []

    for country_dir in sorted(SOURCE_DIR.iterdir()):
        if not country_dir.is_dir():
            continue

        images_dir = country_dir / "train" / "images"
        xml_dir = country_dir / "train" / "annotations" / "xmls"

        if images_dir.is_dir() and xml_dir.is_dir():
            folders.append(
                (country_dir.name, images_dir, xml_dir)
            )

    if not folders:
        raise RuntimeError(
            f"No valid country folders found under {SOURCE_DIR}"
        )

    return folders


def index_images(images_dir):
    """
    Index images by filename.

    A dictionary allows XML filenames to be matched to images without
    assuming that image and XML files are in the same directory.
    """

    result = {}

    for path in images_dir.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # RDD2022 XML filenames are expected to identify the image.
        key = path.name

        if key in result:
            raise RuntimeError(
                f"Duplicate image filename within {images_dir}:\n"
                f"{result[key]}\n{path}"
            )

        result[key] = path

    return result


def parse_xml(xml_path):
    """Parse an XML file and return its root element."""

    try:
        return ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ValueError(
            f"Could not parse XML: {xml_path}\n{exc}"
        ) from exc


def get_text(element, tag, default=None):
    """Return stripped XML child text, or a default value."""

    child = element.find(tag)

    if child is None or child.text is None:
        return default

    return child.text.strip()


def parse_annotation(xml_path, image_path):
    """
    Convert a Pascal VOC XML annotation to normalized YOLO labels.

    Returns:
        labels: list of YOLO annotation lines
        metadata: dimensions, observed classes, and diagnostics
    """

    root = parse_xml(xml_path)

    size = root.find("size")

    if size is None:
        raise ValueError(f"Missing <size> element: {xml_path}")

    try:
        xml_width = int(get_text(size, "width"))
        xml_height = int(get_text(size, "height"))
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid image dimensions in {xml_path}"
        )

    if xml_width <= 0 or xml_height <= 0:
        raise ValueError(
            f"Non-positive image dimensions in {xml_path}"
        )

    # Verify the actual image dimensions rather than blindly trusting XML.
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            actual_width, actual_height = image.size

    except Exception as exc:
        raise ValueError(
            f"Could not open image {image_path}: {exc}"
        ) from exc

    if (actual_width, actual_height) != (xml_width, xml_height):
        raise ValueError(
            f"XML/image dimension mismatch:\n"
            f"Image: {image_path}\n"
            f"XML: {xml_width}x{xml_height}\n"
            f"Actual: {actual_width}x{actual_height}"
        )

    labels = []
    observed_classes = Counter()
    excluded_classes = Counter()
    unknown_classes = Counter()
    invalid_boxes = 0

    for obj in root.findall("object"):
        class_name = get_text(obj, "name")

        if not class_name:
            unknown_classes["<missing name>"] += 1
            continue

        observed_classes[class_name] += 1

        if class_name not in CLASS_MAP:
            if class_name in KNOWN_EXCLUDED_LABELS:
                excluded_classes[class_name] += 1
            else:
                unknown_classes[class_name] += 1

            continue

        bbox = obj.find("bndbox")

        if bbox is None:
            invalid_boxes += 1
            continue

        try:
            xmin = float(get_text(bbox, "xmin"))
            ymin = float(get_text(bbox, "ymin"))
            xmax = float(get_text(bbox, "xmax"))
            ymax = float(get_text(bbox, "ymax"))
        except (TypeError, ValueError):
            invalid_boxes += 1
            continue

        # Clip boxes to the image boundaries.
        xmin = max(0.0, min(xmin, float(actual_width)))
        xmax = max(0.0, min(xmax, float(actual_width)))
        ymin = max(0.0, min(ymin, float(actual_height)))
        ymax = max(0.0, min(ymax, float(actual_height)))

        if xmax <= xmin or ymax <= ymin:
            invalid_boxes += 1
            continue

        # Pascal VOC absolute coordinates -> YOLO normalized coordinates.
        x_center = ((xmin + xmax) / 2.0) / actual_width
        y_center = ((ymin + ymax) / 2.0) / actual_height
        width = (xmax - xmin) / actual_width
        height = (ymax - ymin) / actual_height

        class_id = CLASS_MAP[class_name]

        labels.append(
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

    metadata = {
        "width": actual_width,
        "height": actual_height,
        "observed_classes": observed_classes,
        "excluded_classes": excluded_classes,
        "unknown_classes": unknown_classes,
        "invalid_boxes": invalid_boxes,
    }

    return labels, metadata


# ============================================================
# Main dataset preparation
# ============================================================

def main():
    print("=" * 65)
    print("RoadVision RDD2022 Dataset Preparation")
    print("=" * 65)

    country_folders = find_country_folders()

    print(f"\nSource directory: {SOURCE_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Country/source folders found: {len(country_folders)}")

    for country, _, _ in country_folders:
        print(f"  - {country}")

    if OUTPUT_DIR.exists():
        if not OVERWRITE_OUTPUT:
            raise FileExistsError(
                f"\nOutput directory already exists:\n{OUTPUT_DIR}\n\n"
                "To protect existing work, nothing was changed.\n"
                "If you intentionally want to regenerate it, set "
                "OVERWRITE_OUTPUT = True at the top of the script."
            )

        # Safety check: never delete the source dataset.
        if OUTPUT_DIR.resolve() == SOURCE_DIR.resolve():
            raise RuntimeError(
                "Output directory cannot equal source directory."
            )

        print("\nRemoving the previous generated output...")
        shutil.rmtree(OUTPUT_DIR)

    # Prepare empty output directories.
    for split in ("train", "val"):
        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True, exist_ok=True
        )
        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

    random_generator = random.Random(RANDOM_SEED)

    records = []
    globally_seen_names = {}
    source_image_count = 0
    missing_xml_count = 0
    xml_without_image_count = 0
    malformed_xml_count = 0
    dimension_mismatch_count = 0
    invalid_box_count = 0

    all_class_counts = Counter()
    all_observed_counts = Counter()
    all_excluded_counts = Counter()
    all_unknown_counts = Counter()

    report_lines = []

    # --------------------------------------------------------
    # Scan and convert every country/source folder.
    # --------------------------------------------------------

    for country, images_dir, xml_dir in country_folders:
        print(f"\nProcessing: {country}")

        image_index = index_images(images_dir)

        xml_index = {}

        for xml_path in xml_dir.rglob("*.xml"):
            key = xml_path.stem

            if key in xml_index:
                raise RuntimeError(
                    f"Duplicate XML stem in {xml_dir}: {key}"
                )

            xml_index[key] = xml_path

        source_image_count += len(image_index)

        print(f"  Images: {len(image_index)}")
        print(f"  XML files: {len(xml_index)}")

        # XML files whose corresponding image is absent.
        for stem in sorted(set(xml_index) - {
            Path(name).stem for name in image_index
        }):
            xml_without_image_count += 1
            report_lines.append(
                f"XML_WITHOUT_IMAGE | {country} | {xml_index[stem]}"
            )

        for image_name, image_path in sorted(image_index.items()):
            xml_path = xml_index.get(image_path.stem)

            if xml_path is None:
                missing_xml_count += 1
                report_lines.append(
                    f"IMAGE_WITHOUT_XML | {country} | {image_path}"
                )
                continue

            # Keep original filenames. If two source folders contain the
            # same name, stop rather than silently overwrite either file.
            if image_name in globally_seen_names:
                raise RuntimeError(
                    "Filename collision across source folders:\n"
                    f"First: {globally_seen_names[image_name]}\n"
                    f"Second: {image_path}\n\n"
                    "Resolve the collision before continuing."
                )

            globally_seen_names[image_name] = image_path

            try:
                labels, metadata = parse_annotation(
                    xml_path, image_path
                )

            except ValueError as exc:
                malformed_xml_count += 1

                if "dimension mismatch" in str(exc):
                    dimension_mismatch_count += 1

                report_lines.append(
                    f"INVALID_SAMPLE | {country} | {exc}"
                )
                continue

            all_observed_counts.update(
                metadata["observed_classes"]
            )
            all_excluded_counts.update(
                metadata["excluded_classes"]
            )
            all_unknown_counts.update(
                metadata["unknown_classes"]
            )

            invalid_box_count += metadata["invalid_boxes"]

            # A source label can contain multiple boxes. Count the mapped
            # YOLO instances, not merely whether a class appears in an image.
            for line in labels:
                class_id = int(line.split()[0])
                all_class_counts[class_id] += 1

            if metadata["unknown_classes"]:
                report_lines.append(
                    f"UNKNOWN_LABELS | {country} | "
                    f"{image_name} | "
                    f"{dict(metadata['unknown_classes'])}"
                )

            if metadata["invalid_boxes"]:
                report_lines.append(
                    f"INVALID_BOXES | {country} | "
                    f"{image_name} | {metadata['invalid_boxes']}"
                )

            records.append({
                "country": country,
                "image_path": image_path,
                "image_name": image_name,
                "labels": labels,
            })

        print(f"  Cumulative usable samples: {len(records)}")

    # --------------------------------------------------------
    # Stop if the source contains unknown labels.
    # --------------------------------------------------------

    if all_unknown_counts:
        print("\nERROR: Unrecognized annotation labels were found:")

        for label, count in sorted(all_unknown_counts.items()):
            print(f"  {label}: {count}")

        print(
            "\nThe script has not generated the final split.\n"
            "Review the report and update CLASS_MAP or "
            "KNOWN_EXCLUDED_LABELS explicitly before continuing."
        )

        report_path = PROJECT_DIR / "annotation_review.txt"
        report_path.write_text(
            "\n".join(report_lines) + "\n",
            encoding="utf-8"
        )

        raise RuntimeError(
            f"Unexpected labels require review. Details: {report_path}"
        )

    if not records:
        raise RuntimeError("No usable image/XML pairs were found.")

    # --------------------------------------------------------
    # Deterministic 80/20 split.
    #
    # Keep each image and all of its boxes together.
    # This is a reproducible random split, not a grouped
    # road-sequence split.
    # --------------------------------------------------------

    random_generator.shuffle(records)

    val_count = max(1, round(len(records) * VAL_RATIO))

    if val_count >= len(records):
        val_count = len(records) - 1

    val_records = records[:val_count]
    train_records = records[val_count:]

    split_records = {
        "train": train_records,
        "val": val_records,
    }

    split_class_counts = {
        "train": Counter(),
        "val": Counter(),
    }

    split_empty_labels = {
        "train": 0,
        "val": 0,
    }

    # --------------------------------------------------------
    # Copy images and write YOLO labels.
    # --------------------------------------------------------

    for split, split_items in split_records.items():
        print(f"\nWriting {split}: {len(split_items)} images")

        for record in split_items:
            image_name = record["image_name"]
            image_destination = (
                OUTPUT_DIR / "images" / split / image_name
            )

            label_destination = (
                OUTPUT_DIR / "labels" / split /
                f"{Path(image_name).stem}.txt"
            )

            shutil.copy2(
                record["image_path"],
                image_destination
            )

            # An empty .txt file is valid for an image with no selected
            # class objects.
            label_destination.write_text(
                "\n".join(record["labels"]),
                encoding="utf-8"
            )

            if not record["labels"]:
                split_empty_labels[split] += 1

            for line in record["labels"]:
                class_id = int(line.split()[0])
                split_class_counts[split][class_id] += 1

    # --------------------------------------------------------
    # Write YOLO data.yaml.
    # --------------------------------------------------------

    yaml_text = (
        f"path: {OUTPUT_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
    )

    for class_id, class_name in enumerate(CLASS_NAMES):
        yaml_text += f"  {class_id}: {class_name}\n"

    (OUTPUT_DIR / "data.yaml").write_text(
        yaml_text,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Write preparation report.
    # --------------------------------------------------------

    report_path = OUTPUT_DIR / "preparation_report.txt"

    with report_path.open("w", encoding="utf-8") as report:
        report.write("ROADVISION DATASET PREPARATION REPORT\n")
        report.write("=" * 55 + "\n\n")

        report.write(f"Source directory: {SOURCE_DIR}\n")
        report.write(f"Output directory: {OUTPUT_DIR}\n")
        report.write(f"Source images found: {source_image_count}\n")
        report.write(f"Usable image/XML pairs: {len(records)}\n")
        report.write(f"Training images: {len(train_records)}\n")
        report.write(f"Validation images: {len(val_records)}\n")
        report.write(f"Images without XML: {missing_xml_count}\n")
        report.write(
            f"XML files without images: {xml_without_image_count}\n"
        )
        report.write(
            f"Malformed/unusable samples: {malformed_xml_count}\n"
        )
        report.write(
            f"Dimension mismatches: {dimension_mismatch_count}\n"
        )
        report.write(f"Invalid bounding boxes: {invalid_box_count}\n")

        report.write("\nCLASS MAPPING\n")
        for class_id, class_name in enumerate(CLASS_NAMES):
            report.write(
                f"{class_id}: {class_name} "
                f"({all_class_counts[class_id]} instances)\n"
            )

        report.write("\nSPLIT CLASS COUNTS\n")
        for split in ("train", "val"):
            report.write(f"\n{split.upper()}\n")
            report.write(
                f"Images: {len(split_records[split])}\n"
            )
            report.write(
                f"Images with empty labels: {split_empty_labels[split]}\n"
            )

            for class_id, class_name in enumerate(CLASS_NAMES):
                report.write(
                    f"{class_name}: "
                    f"{split_class_counts[split][class_id]}\n"
                )

        report.write("\nOBSERVED XML LABEL COUNTS\n")
        for label, count in sorted(all_observed_counts.items()):
            report.write(f"{label}: {count}\n")

        report.write("\nEXCLUDED LABEL COUNTS\n")
        for label, count in sorted(all_excluded_counts.items()):
            report.write(f"{label}: {count}\n")

        report.write("\nISSUES\n")
        if report_lines:
            report.write("\n".join(report_lines))
        else:
            report.write("No sample-level issues recorded.")

        report.write("\n")

    # --------------------------------------------------------
    # Console summary.
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 65)

    print(f"Usable image/XML pairs: {len(records)}")
    print(f"Training images: {len(train_records)}")
    print(f"Validation images: {len(val_records)}")
    print(f"Images without XML: {missing_xml_count}")
    print(f"XML files without images: {xml_without_image_count}")
    print(f"Unusable samples: {malformed_xml_count}")
    print(f"Invalid bounding boxes: {invalid_box_count}")

    print("\nClass instances by split:")

    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name:20s} "
            f"train={split_class_counts['train'][class_id]:6d} "
            f"val={split_class_counts['val'][class_id]:6d}"
        )

    print("\nEmpty-label images:")
    for split in ("train", "val"):
        print(f"  {split}: {split_empty_labels[split]}")

    print(f"\nYOLO configuration: {OUTPUT_DIR / 'data.yaml'}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
