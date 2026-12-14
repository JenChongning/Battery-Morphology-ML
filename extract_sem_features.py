"""Extract frozen ImageNet ResNet18 features from the SEM QC training manifest."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as transforms


FEATURES = [f"f_{index:03}" for index in range(512)]
IMAGE_FIELDS = ["sample_id", "image_id", "filename", "magnification", "region_id",
                "sample_matching_status"]
SAMPLE_FIELDS = ["sample_id", "sample_matching_status", "image_count"]
PREFIX = "SEM_ResNet18_"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, records):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(records)


def eligible(row):
    return (row["training_eligible"] == "yes" and not row["training_exclusion_reason"]
            and row["image_view"] == "surface" and row["sample_id"]
            and row["sample_match_status"] in {"confirmed", "inferred"}
            and row["cross_sample_duplicate"] != "yes")


def validate_selection(training, qc):
    selected = {row["original_path"]: row for row in qc if eligible(row)}
    if len(training) != len(selected) or len({r["original_path"] for r in training}) != len(training):
        raise ValueError("Training and QC manifest eligibility counts do not reconcile")
    for row in training:
        if not eligible(row) or row != selected.get(row["original_path"]):
            raise ValueError(f"Training row fails QC manifest verification: {row['original_path']}")
    by_pixels = defaultdict(set)
    for row in qc:
        if row["pixel_sha256"] and row["sample_id"]:
            by_pixels[row["pixel_sha256"]].add(row["sample_id"])
    for row in training:
        if not row["pixel_sha256"] or len(by_pixels[row["pixel_sha256"]]) != 1:
            raise ValueError(f"Missing or cross-sample pixel identity: {row['original_path']}")
    paths = {row["morphology_image_path"].casefold() for row in training}
    if len(paths) != len(training):
        raise ValueError("Repeated morphology file paths in the training manifest")
    return sorted(training, key=lambda row: (row["sample_id"], row["morphology_image_path"]))


class SEMImages(Dataset):
    def __init__(self, rows, image_root, normalization):
        self.rows = rows
        self.image_root = image_root.resolve()
        self.normalization = normalization

    def __len__(self):
        return len(self.rows)

    def image_path(self, row):
        path = PurePosixPath(row["morphology_image_path"])
        if (len(path.parts) < 3 or path.parts[:2] != ("SEM_CNN_ready", "training_eligible")
                or ".." in path.parts):
            raise ValueError(f"Unexpected training morphology path: {path}")
        source = self.image_root.joinpath(*path.parts[1:]).resolve()
        if not source.is_relative_to(self.image_root) or not source.is_file():
            raise ValueError(f"Morphology file missing or outside the image root: {source}")
        return source

    def __getitem__(self, index):
        row = self.rows[index]
        source = self.image_path(row)
        data = source.read_bytes()
        if sha256(data).hexdigest() != row["morphology_sha256"]:
            raise ValueError(f"Morphology SHA-256 mismatch: {source}")
        with Image.open(BytesIO(data)) as image:
            dimensions = (int(row["cropped_width"]), int(row["cropped_height"]))
            if image.size != dimensions:
                raise ValueError(f"Morphology dimensions differ from QC: {source}")
            width, height = image.size
            factor = 224 / max(width, height)
            size = (max(1, round(width * factor)), max(1, round(height * factor)))
            resized = image.convert("L").convert("RGB").resize(size, Image.Resampling.BILINEAR)
            tensor = transforms.normalize(transforms.to_tensor(resized), *self.normalization)
        canvas = tensor.new_zeros((3, 224, 224))
        left, top = (224 - size[0]) // 2, (224 - size[1]) // 2
        canvas[:, top:top + size[1], left:left + size[0]] = tensor
        return canvas


def extract(dataset, weights, device, batch_size, weights_path):
    if weights_path:
        model = resnet18()
        if not sha256(weights_path.read_bytes()).hexdigest().startswith("f37072fd"):
            raise ValueError("Checkpoint differs from the official ResNet18 ImageNet weight hash")
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    else:
        model = resnet18(weights=weights)
    model.requires_grad_(False)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    outputs = []
    with torch.inference_mode():
        for batch in loader:
            outputs.append(model(batch.to(device)).cpu())
    result = torch.cat(outputs)
    if result.shape != (len(dataset), 512) or not torch.isfinite(result).all():
        raise ValueError("Every image must produce 512 finite features")
    return result


def group_features(rows, features):
    groups = defaultdict(list)
    matching = {}
    for row, vector in zip(rows, features, strict=True):
        sample, status = row["sample_id"], row["sample_match_status"]
        if matching.setdefault(sample, status) != status:
            matching[sample] = "mixed"
        mag = Decimal(row["magnification"])
        if not mag.is_finite() or mag <= 0:
            raise ValueError(f"Invalid magnification for {row['original_path']}")
        groups[sample, None].append(vector)
        groups[sample, mag].append(vector)
    means = {key: torch.stack(vectors).to(torch.float64).mean(0).tolist()
             for key, vectors in groups.items()}
    return groups, means, matching


def duplicate_groups(features, ids):
    grouped = defaultdict(list)
    for vector, image_id in zip(features, ids, strict=True):
        # Numerical equality, including any equivalent signed zeros.
        grouped[tuple(vector.tolist())].append(image_id)
    return [members for members in grouped.values() if len(members) > 1]


def write_outputs(output, rows, features, device, weights):
    groups, means, matching = group_features(rows, features)
    all_samples = sorted(matching)
    names = [PurePosixPath(r["morphology_image_path"]).name for r in rows]
    ids = [PurePosixPath(name).stem for name in names]
    if len(set(ids)) != len(ids):
        raise ValueError("Image IDs must be unique")
    duplicates = duplicate_groups(features, ids)
    subset_specs = [("allmag", None), ("5k", 5000), ("10k", 10000)]
    counts = {}
    for label, mag in subset_specs:
        samples = [sample for sample in all_samples if (sample, mag) in groups]
        counts[label] = (sum(len(groups[sample, mag]) for sample in samples), len(samples))
    sample_5k = {sample for sample in all_samples if (sample, 5000) in groups}
    sample_10k = {sample for sample in all_samples if (sample, 10000) in groups}
    both = sample_5k & sample_10k
    both_images = sum(len(groups[sample, mag]) for sample in both for mag in (5000, 10000))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sem-features-", dir=output) as temporary:
        stage = Path(temporary)
        write_csv(stage / f"{PREFIX}image_features.csv", IMAGE_FIELDS + FEATURES, (
            (row["sample_id"], image_id, filename, row["magnification"],
             row["standardized_region_id"], row["sample_match_status"], *vector.tolist())
            for row, image_id, filename, vector in zip(rows, ids, names, features, strict=True)
        ))
        for label, mag in subset_specs:
            write_csv(stage / f"{PREFIX}{label}_features.csv", SAMPLE_FIELDS + FEATURES, (
                (sample, matching[sample], len(groups[sample, mag]), *means[sample, mag])
                for sample in all_samples if (sample, mag) in groups
            ))
        write_csv(stage / f"{PREFIX}multiscale_features.csv",
                  ["sample_id", "sample_matching_status", "has_5k", "has_10k", "has_both",
                   "image_count_5k", "image_count_10k"] +
                  [f"{scale}_{field}" for scale in ("5k", "10k") for field in FEATURES], (
                      (sample, matching[sample], sample in sample_5k, sample in sample_10k, sample in both,
                       len(groups.get((sample, 5000), ())), len(groups.get((sample, 10000), ())),
                       *means.get((sample, 5000), [""] * 512), *means.get((sample, 10000), [""] * 512))
                      for sample in all_samples
                  ))
        image_status = Counter(r["sample_match_status"] for r in rows)
        sample_status = Counter(matching.values())
        lines = [
            "# SEM ResNet18 morphology features", "",
            f"- PyTorch device **{device}**",
            f"- Weights **{weights.name}** from {weights.url}",
            "- Frozen ResNet18 in evaluation mode with the classifier replaced by an identity layer.",
            "- Morphology TIFFs were converted to three identical grayscale channels, resized with bilinear "
            "interpolation to fit 224 × 224, normalized using ImageNet mean and standard deviation, "
            "and centered with zero padding in normalized space. Extraction used no augmentation.",
            "- The training manifest matched the QC-eligible subset exactly. Source crop SHA-256 values "
            "and dimensions matched the manifest. Cross-sections, unknown views, unmatched images and "
            "cross-sample duplicate images were excluded.",
            f"- Every image produced **512 finite features**. Exact duplicate feature groups **{len(duplicates)}**.",
            f"- Matching status by image **{dict(sorted(image_status.items()))}**",
            f"- Matching status by sample **{dict(sorted(sample_status.items()))}**",
            "", "## Output counts", "",
            "| Dataset | Contributing images | Sample IDs | Output rows | Feature columns |",
            "|---|---:|---:|---:|---:|",
            f"| Image level | {len(rows)} | {len(all_samples)} | {len(rows)} | 512 |",
            *[f"| {label} mean | {images} | {samples} | {samples} | 512 |"
              for label, (images, samples) in counts.items()],
            f"| Multiscale availability and features | {counts['5k'][0] + counts['10k'][0]} | "
            f"{len(sample_5k | sample_10k)} | {len(all_samples)} | 1,024 |",
            f"| Multiscale complete subset | {both_images} | {len(both)} | {len(both)} | 1,024 |",
            "", f"Both 5,000× and 10,000× are available for **{len(both)}** samples.", "",
            *[f"- {sample}" for sample in sorted(both)],
            "", "The multiscale table retains every matched sample. Unobserved feature blocks are blank. "
            "Use has_both to select complete concatenated vectors. Pooling uses each sample's own images.",
            "", "No PCA, feature selection, dataset-wide feature standardization, regression or tuning was run.",
        ]
        if duplicates:
            lines.extend(["", "## Exact duplicate feature groups", "",
                          *["- " + ", ".join(members) for members in duplicates]])
        (stage / "SEM_feature_extraction_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        products = list(stage.iterdir())
        if any((output / product.name).exists() for product in products):
            raise FileExistsError("Output already contains an SEM feature deliverable")
        for product in products:
            product.rename(output / product.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--qc-manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True, help="SEM_CNN_ready directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights-path", type=Path, help="Local official ImageNet checkpoint")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    rows = validate_selection(read_csv(args.manifest), read_csv(args.qc_manifest))
    if (len(rows), len({row["sample_id"] for row in rows})) != (90, 17):
        raise ValueError("Expected 90 QC-eligible SEM images from 17 samples")
    weights = ResNet18_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    dataset = SEMImages(rows, args.image_root, (transform.mean, transform.std))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    features = extract(dataset, weights, device, args.batch_size, args.weights_path)
    write_outputs(args.output, rows, features, device, weights)
    print(f"Extracted {len(rows)} feature vectors on {device}")


if __name__ == "__main__":
    main()
