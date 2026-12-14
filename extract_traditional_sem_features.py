"""Extract deterministic conventional morphology descriptors from QC-approved SEM TIFFs."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import scipy
from scipy.ndimage import sobel
import skimage
from skimage.feature import canny, graycomatrix, graycoprops, local_binary_pattern


SIZE = (256, 192)
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
DISTANCES = (1, 2, 4, 8)
ANGLES = np.deg2rad([0, 45, 90, 135])
GLCM_PROPERTIES = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
FEATURES = (
    ["gray_mean", "gray_std", "gray_skewness", "gray_excess_kurtosis", "gray_entropy_bits"]
    + [f"gray_p{p:02}" for p in PERCENTILES]
    + [f"glcm_{prop.lower()}_d{d}" for d in DISTANCES for prop in GLCM_PROPERTIES]
    + [f"lbp_uniform_bin_{i:02}" for i in range(10)]
    + ["lbp_entropy_bits", "sobel_magnitude_mean", "sobel_magnitude_std", "canny_edge_density",
       "fft_low_energy_fraction", "fft_mid_energy_fraction", "fft_high_energy_fraction"]
)
IMAGE_FIELDS = ["sample_id", "image_id", "filename", "magnification", "region_id",
                "sample_matching_status"]
PREFIX = "SEM_traditional_"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def eligible(row):
    return (row["training_eligible"] == "yes" and row["image_view"] == "surface"
            and row["sample_id"] and row["sample_match_status"] in {"confirmed", "inferred"}
            and row["cross_sample_duplicate"] != "yes" and not row["training_exclusion_reason"])


def feature_identity(row):
    filename = PurePosixPath(row["morphology_image_path"]).name
    return (row["sample_id"], PurePosixPath(filename).stem, filename, row["magnification"],
            row["standardized_region_id"], row["sample_match_status"])


def validate_selection(training, qc, resnet):
    selected = {r["original_path"]: r for r in qc if eligible(r)}
    if (len(selected) != len(training) or len({r["original_path"] for r in training}) != len(training)
            or any(not eligible(r) or r != selected.get(r["original_path"]) for r in training)):
        raise ValueError("Training manifest differs from QC-approved selection")
    pixel_samples = defaultdict(set)
    for row in qc:
        if row["pixel_sha256"] and row["sample_id"]:
            pixel_samples[row["pixel_sha256"]].add(row["sample_id"])
    if any(len(pixel_samples[r["pixel_sha256"]]) != 1 for r in training):
        raise ValueError("Missing pixel identity or cross-sample duplicate in training subset")
    expected = [tuple(row[key] for key in IMAGE_FIELDS) for row in resnet]
    if Counter(expected) != Counter(map(feature_identity, training)):
        raise ValueError("Image, magnification, region or matching-status parity with ResNet18 failed")
    if (len(training), len({r["sample_id"] for r in training})) != (90, 17):
        raise ValueError("Expected 90 SEM images and 17 sample IDs")
    if len({identity[1] for identity in expected}) != len(expected):
        raise ValueError("Image identifiers are not unique")
    by_identity = {feature_identity(row): row for row in training}
    return [by_identity[identity] for identity in expected]


def load_grayscale(root, row):
    relative = PurePosixPath(row["morphology_image_path"])
    if relative.parts[:2] != ("SEM_CNN_ready", "training_eligible") or ".." in relative.parts:
        raise ValueError(f"Invalid morphology path: {relative}")
    path = root.joinpath(*relative.parts[1:]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Morphology file outside the input root: {path}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["morphology_sha256"]:
        raise ValueError(f"Morphology SHA-256 mismatch: {path}")
    with Image.open(BytesIO(data)) as image:
        if image.size != (int(row["cropped_width"]), int(row["cropped_height"])):
            raise ValueError(f"Morphology dimensions differ from manifest: {path}")
        if image.width * SIZE[1] != image.height * SIZE[0]:
            raise ValueError(f"Unexpected source aspect ratio: {path}")
        return np.asarray(image.convert("L").resize(SIZE, Image.Resampling.LANCZOS))


def entropy(probabilities):
    p = probabilities[probabilities > 0]
    return float(-np.dot(p, np.log2(p)))


def frequency_bands(image):
    height, width = image.shape
    win = np.outer(np.hanning(height), np.hanning(width))
    centered = (image - np.sum(win * image) / np.sum(win)) * win
    power = np.abs(np.fft.fft2(centered)) ** 2
    power[0, 0] = 0
    radial = np.hypot(np.fft.fftfreq(height)[:, None], np.fft.fftfreq(width)[None, :])
    total = power.sum()
    if total <= 0:
        raise ValueError("No non-DC spectral power")
    return [power[band].sum() / total for band in (
        radial < 0.0625, (radial >= 0.0625) & (radial < 0.1875), radial >= 0.1875
    )]


def describe(gray):
    image = gray.astype(np.float64) / 255
    mean, std = image.mean(), image.std()
    if std <= 0:
        raise ValueError("A constant image has undefined higher moments")
    z = (image - mean) / std
    hist = np.bincount(gray.ravel(), minlength=256) / gray.size
    intensity = [mean, std, np.mean(z**3), np.mean(z**4) - 3, entropy(hist),
                 *np.percentile(image, PERCENTILES, method="linear")]
    glcm = graycomatrix(gray // 8, DISTANCES, ANGLES, levels=32, symmetric=True, normed=True)
    properties = {prop: graycoprops(glcm, prop).mean(axis=1) for prop in GLCM_PROPERTIES}
    texture = [properties[prop][index] for index in range(len(DISTANCES)) for prop in GLCM_PROPERTIES]
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")[1:-1, 1:-1].astype(np.intp)
    lbp_hist = np.bincount(lbp.ravel(), minlength=10) / lbp.size
    grad = np.hypot(sobel(image, axis=0, mode="reflect"), sobel(image, axis=1, mode="reflect")) / 8
    edges = canny(image, sigma=1, low_threshold=.10, high_threshold=.20,
                  use_quantiles=False, mode="reflect")
    spectrum = frequency_bands(image)
    result = np.array([*intensity, *texture, *lbp_hist, entropy(lbp_hist),
                       grad[1:-1, 1:-1].mean(), grad[1:-1, 1:-1].std(),
                       edges[1:-1, 1:-1].mean(), *spectrum])
    if (result.shape != (len(FEATURES),) or not np.isfinite(result).all()
            or not np.isclose(lbp_hist.sum(), 1) or not np.isclose(sum(spectrum), 1)):
        raise ValueError("Descriptor length, finiteness or fraction normalization failed")
    return result


def aggregate(rows, vectors):
    groups = defaultdict(list)
    statuses = defaultdict(set)
    for row, vector in zip(rows, vectors, strict=True):
        sample = row["sample_id"]
        mag = Decimal(row["magnification"])
        if not mag.is_finite() or mag <= 0:
            raise ValueError(f"Invalid magnification for {sample}")
        groups[sample, None].append(vector)
        groups[sample, mag].append(vector)
        statuses[sample].add(row["sample_match_status"])
    means = {key: np.mean(np.stack(values), axis=0).tolist() for key, values in groups.items()}
    matching = {s: next(iter(values)) if len(values) == 1 else "mixed" for s, values in statuses.items()}
    return groups, means, matching


def write_report(path, rows, matching, counts, both, groups, duplicates):
    image_status = Counter(row["sample_match_status"] for row in rows)
    sample_status = Counter(matching.values())
    complete_images = sum(len(groups[sample, mag]) for sample in both for mag in (5000, 10000))
    count5, count10 = counts["5k"], counts["10k"]
    lines = [
        "# Traditional SEM morphology features", "",
        f"- **{len(rows)}** eligible surface images from **{len(matching)}** matched samples, "
        "with exact image-ID, filename, magnification, region and match-status parity with ResNet18.",
        f"- **{len(FEATURES)}** finite descriptors per image. Exact duplicate vector groups **{duplicates}**.",
        f"- Image matching status **{image_status['confirmed']} confirmed, {image_status['inferred']} inferred**.",
        f"- Sample matching status **{sample_status['confirmed']} confirmed, {sample_status['inferred']} inferred**.",
        f"- Runtime NumPy {np.__version__}, SciPy {scipy.__version__} and scikit-image {skimage.__version__}.",
        "", "## Image preprocessing", "",
        "QC-approved, annotation-free morphology TIFFs were read after matching each SHA-256 and crop dimension "
        "to the manifest. Cross-sections, uncertain views, unmatched images and cross-sample duplicates were excluded. "
        "Pillow converted each raster to 8-bit grayscale and downsampled the entire 4:3 field to 256 × 192 with "
        "Lanczos antialiasing. No padding, intensity equalization or random augmentation was applied. "
        "Intensity, gradient and spectral calculations use grayscale divided by 255. TIFFs remain unchanged.",
        "", "## Descriptor definitions", "",
        "- **Grayscale** uses mean, population standard deviation, standardized third central moment, standardized "
        "fourth central moment minus three, Shannon entropy in bits from the 256-level histogram, and linear "
        "percentiles at 1, 5, 10, 25, 50, 75, 90, 95 and 99%.",
        "- **GLCM** uses 32 equal-width levels from floor(gray8 / 8), isotropically summarized over 0°, 45°, "
        "90° and 135°. Each matrix is symmetric and normalized. Offsets use nominal distances 1, 2, 4 and 8 "
        "resampled pixels, rounded to integer row and column offsets. Diagonal offsets are (1,1), (1,1), (3,3), "
        "and (6,6) in magnitude respectively. Contrast, dissimilarity, homogeneity, energy, correlation and "
        "angular second moment are computed separately by direction then averaged for each distance. "
        "[scikit-image feature definitions](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops).",
        "- **Uniform LBP** uses eight circular neighbors at radius one pixel and rotation-invariant uniform coding. "
        "Bins 0–8 are the count of ones in a uniform pattern; bin 9 combines nonuniform patterns. The one-pixel "
        "border is excluded. Histogram fractions sum to one; Shannon entropy is in bits.",
        "- **Edges** use the mean and population SD of the Euclidean Sobel magnitude from reflected-boundary "
        "horizontal and vertical derivatives divided by eight. Canny uses Gaussian sigma 1 pixel, absolute "
        "thresholds 0.10 and 0.20 on the [0,1] input, and reflected boundary handling. Density is the fraction "
        "of edge pixels. Both summaries exclude the one-pixel boundary.",
        "- **Spatial frequencies** use Hann-weighted mean removal, a separable Hann taper, and squared magnitude "
        "of the 2D FFT with DC excluded. Radial bands are low below 0.0625, mid 0.0625 to below 0.1875, "
        "and high at or above 0.1875 cycles per resampled pixel, including diagonal frequencies. "
        "Band powers are divided by total non-DC power.",
        "", "Intensity statistics are image descriptors. They cannot establish physical roughness. "
        "Particle size and porosity were not estimated. Distances and frequency bands use analysis pixels "
        "and do not imply calibrated physical scales across magnifications.",
        "", "## Sample coverage", "",
        "| Dataset | Contributing images | Samples with observations | Output rows | Descriptor columns |",
        "|---|---:|---:|---:|---:|",
        f"| Image level | {len(rows)} | {len(matching)} | {len(rows)} | {len(FEATURES)} |",
        *[f"| {label} mean | {images} | {samples} | {samples} | {len(FEATURES)} |"
          for label, (images, samples) in counts.items()],
        f"| Multiscale | {count5[0] + count10[0]} | {count5[1] + count10[1] - len(both)} | "
        f"{len(matching)} | {2 * len(FEATURES)} |",
        f"| Multiscale complete subset | {complete_images} | {len(both)} | {len(both)} | {2 * len(FEATURES)} |",
        "", "Per-sample means equally weight eligible images within the requested magnification subset. "
        "The multiscale table contains every matched sample, availability flags, and observed descriptor blocks. "
        "Unavailable blocks are blank. The complete intersection is:", "",
        *[f"- {sample}" for sample in sorted(both)],
        "", "No dataset-wide feature standardization, PCA, feature selection, or regression was performed.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_outputs(output, rows, vectors):
    groups, means, matching = aggregate(rows, vectors)
    samples = sorted(matching)
    variants = (("allmag", None), ("5k", 5000), ("10k", 10000))
    by_variant = {label: [sample for sample in samples if (sample, mag) in groups]
                  for label, mag in variants}
    counts = {label: (sum(len(groups[sample, mag]) for sample in by_variant[label]),
                      len(by_variant[label])) for label, mag in variants}
    both = set(by_variant["5k"]) & set(by_variant["10k"])
    occurrences = Counter(tuple(vector) for vector in vectors)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sem-traditional-", dir=output) as scratch:
        stage = Path(scratch)
        write_csv(stage / f"{PREFIX}image_features.csv", IMAGE_FIELDS + FEATURES, (
            (*feature_identity(row), *vector) for row, vector in zip(rows, vectors, strict=True)
        ))
        for label, mag in variants:
            write_csv(stage / f"{PREFIX}{label}_features.csv",
                      ["sample_id", "sample_matching_status", "image_count", *FEATURES], (
                          (sample, matching[sample], len(groups[sample, mag]), *means[sample, mag])
                          for sample in by_variant[label]
                      ))
        write_csv(stage / f"{PREFIX}multiscale_features.csv",
                  ["sample_id", "sample_matching_status", "has_5k", "has_10k", "has_both",
                   "image_count_5k", "image_count_10k"]
                  + [f"{scale}_{feature}" for scale in ("5k", "10k") for feature in FEATURES], (
                      (sample, matching[sample], (sample, 5000) in groups, (sample, 10000) in groups,
                       sample in both, len(groups.get((sample, 5000), ())), len(groups.get((sample, 10000), ())),
                       *means.get((sample, 5000), [""] * len(FEATURES)),
                       *means.get((sample, 10000), [""] * len(FEATURES)))
                      for sample in samples
                  ))
        write_report(stage / "SEM_traditional_feature_report.md", rows, matching, counts, both, groups,
                     sum(count > 1 for count in occurrences.values()))
        products = list(stage.iterdir())
        if any((output / product.name).exists() for product in products):
            raise FileExistsError("Destination already has a traditional-feature deliverable")
        for product in products:
            product.rename(output / product.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--qc-manifest", type=Path, required=True)
    parser.add_argument("--resnet-image-features", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = validate_selection(read_csv(args.manifest), read_csv(args.qc_manifest),
                              read_csv(args.resnet_image_features))
    vectors = np.stack([describe(load_grayscale(args.image_root.resolve(), row)) for row in rows])
    write_outputs(args.output, rows, vectors)
    print(f"Extracted {vectors.shape[1]} descriptors for {vectors.shape[0]} SEM images")


if __name__ == "__main__":
    main()
