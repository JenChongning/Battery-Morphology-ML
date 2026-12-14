"""Capture SEM ResNet18 activations using the original extraction pipeline."""

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18


SAMPLES = ("CuSb_2min_N001", "CuSb_1hr_N002", "CuSb_48hr_N001")
LAYERS = ("conv1", "relu", "layer1", "layer2", "layer3", "layer4", "avgpool")
SPATIAL = LAYERS[:-1]
ATOL, RTOL = 1e-6, 1e-5


def select_images(rows):
    selected = []
    for sample in SAMPLES:
        choices = [[i for i, row in enumerate(rows) if row["sample_id"] == sample
                    and row["magnification"] == mag] for mag in ("5000", "10000")]
        if not all(choices):
            raise ValueError(f"Both magnifications are required for {sample}")
        shared = set.intersection(*({rows[i]["standardized_region_id"] for i in pool}
                                    for pool in choices)) - {"RUNK", ""}
        region = min(shared) if shared else None
        for pool in choices:
            selected.append(min((i for i in pool if not region or rows[i]["standardized_region_id"] == region),
                                key=lambda i: rows[i]["morphology_image_path"]))
    return selected


def capture(model, dataset, selected, device):
    results = {index: {} for index in selected}
    current = {}

    def hook(layer):
        def store(_module, _inputs, output):
            for position, index in current.items():
                # The top-level ReLU is in-place. Clone before forward execution resumes.
                results[index][layer] = output[position].detach().clone().cpu().numpy()
        return store

    handles = [getattr(model, name).register_forward_hook(hook(name)) for name in LAYERS]
    try:
        with torch.inference_mode():
            for start in sorted({index // 16 * 16 for index in selected}):
                stop = min(start + 16, len(dataset))
                current = {index - start: index for index in selected if start <= index < stop}
                inputs = torch.stack([dataset[i] for i in range(start, stop)])
                result = model(inputs.to(device)).cpu().numpy()
                for position, index in current.items():
                    results[index]["cnn_input"] = inputs[position].numpy()
                    np.testing.assert_array_equal(results[index]["avgpool"].ravel(), result[position])
    finally:
        for handle in handles:
            handle.remove()
    return results


def display_settings(results):
    settings = {}
    for layer in SPATIAL:
        stack = np.stack([maps[layer] for maps in results.values()])
        scores = stack.std(axis=(2, 3), dtype=np.float64).mean(axis=0)
        channels = np.lexsort((np.arange(len(scores)), -scores))[:8]
        values = stack[:, channels]
        limit = float(np.percentile(abs(values) if layer == "conv1" else values, 99))
        settings[layer] = dict(channels=channels.tolist(), vmin=-limit if layer == "conv1" else 0,
                               vmax=limit, cmap="RdBu_r" if layer == "conv1" else "magma")
    return settings


def draw_map(ax, values, setting):
    artist = ax.imshow(values, cmap=setting["cmap"], vmin=setting["vmin"], vmax=setting["vmax"],
                       interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    return artist


def save(fig, directory, name):
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def input_rgb(maps, transform):
    return np.clip(maps["cnn_input"].transpose(1, 2, 0) * np.array(transform.std)
                   + np.array(transform.mean), 0, 1)


def individual(directory, image_id, raw, maps, settings, transform):
    fig = plt.figure(figsize=(13, 10.5), layout="constrained")
    grid = fig.add_gridspec(8, 8, height_ratios=[2.3, 1, 1, 1, 1, 1, 1, 1.4])
    original = fig.add_subplot(grid[0, :4])
    original.imshow(raw, cmap="gray", vmin=0, vmax=255)
    original.set_title(f"Original SEM · {raw.shape[1]} × {raw.shape[0]}", fontsize=9)
    original.set_axis_off()
    input_ax = fig.add_subplot(grid[0, 4:])
    input_ax.imshow(input_rgb(maps, transform))
    input_ax.set_title("CNN input · 3 × 224 × 224 · normalization reversed for display", fontsize=9)
    input_ax.set_axis_off()
    for row, layer in enumerate(SPATIAL, 1):
        setting = settings[layer]
        for col, channel in enumerate(setting["channels"]):
            ax = fig.add_subplot(grid[row, col])
            draw_map(ax, maps[layer][channel], setting)
            ax.set_title(f"ch {channel}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{layer}\n{maps[layer].shape}\n[{setting['vmin']:.2f}, {setting['vmax']:.2f}]",
                              fontsize=7)
    ax = fig.add_subplot(grid[-1, :])
    ax.plot(maps["avgpool"].ravel(), lw=.65, color="#24647b")
    ax.set(xlim=(0, 511), xlabel="Zero-based channel", ylabel="Activation",
           title="avgpool · 512 × 1 × 1")
    fig.suptitle(image_id, fontsize=15)
    save(fig, directory, image_id)


def combined(directory, selected, rows, results, settings, transform):
    fig, axes = plt.subplots(6, 8, figsize=(16, 11.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.18, 1, 1, 1, 1, 1, 1, 1.5]})
    vector_max = max(float(maps["avgpool"].max()) for maps in results.values())
    artists = {}
    for row, index in enumerate(selected):
        entry, maps = rows[index], results[index]
        ax = axes[row, 0]
        ax.imshow(input_rgb(maps, transform))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(f"{entry['sample_id']}\n{int(entry['magnification']):,}× · {entry['standardized_region_id']}",
                      rotation=0, ha="right", va="center", fontsize=8)
        if row == 0:
            ax.set_title("CNN input", fontsize=9)
        for col, layer in enumerate(SPATIAL, 1):
            channel = settings[layer]["channels"][0]
            artists[layer] = draw_map(axes[row, col], maps[layer][channel], settings[layer])
            if row == 0:
                axes[row, col].set_title(f"{layer} · ch {channel}\n{maps[layer].shape}", fontsize=8)
        ax = axes[row, -1]
        ax.plot(maps["avgpool"].ravel(), lw=.55, color="#24647b")
        ax.set(xlim=(0, 511), ylim=(0, vector_max * 1.04))
        ax.tick_params(labelsize=6)
        if row == 0:
            ax.set_title("avgpool · 512 × 1 × 1", fontsize=8)
    for col, layer in enumerate(SPATIAL, 1):
        cb = fig.colorbar(artists[layer], ax=axes[:, col], location="bottom", shrink=.85, pad=.015)
        cb.ax.tick_params(labelsize=6)
    fig.suptitle("Frozen ResNet18 activations for QC-approved surface SEM images", fontsize=16)
    save(fig, directory, "SEM_ResNet18_combined_layers")


def run(args):
    spec = importlib.util.spec_from_file_location("original_sem_extractor", args.feature_script)
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    rows = pipeline.validate_selection(pipeline.read_csv(args.manifest), pipeline.read_csv(args.qc_manifest))
    if (len(rows), len({r["sample_id"] for r in rows})) != (90, 17):
        raise ValueError("Input cohort differs from the original experiment")
    selected = select_images(rows)
    references = {r["image_id"]: r for r in pipeline.read_csv(args.reference_features)}
    checkpoint = sha256(args.weights.read_bytes()).hexdigest()
    if not checkpoint.startswith("f37072fd"):
        raise ValueError("Incorrect IMAGENET1K_V1 checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    model = resnet18()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    dataset = pipeline.SEMImages(rows, args.image_root, (transform.mean, transform.std))
    results = capture(model, dataset, selected, device)
    settings = display_settings(results)
    figures, arrays = args.output / "figures", args.output / "arrays"
    figures.mkdir(parents=True, exist_ok=False)
    arrays.mkdir()
    stats, verification = [], []
    for index in selected:
        row, maps = rows[index], results[index]
        image_id = Path(row["morphology_image_path"]).stem
        prior = references[image_id]
        for field, key in (("sample_id", "sample_id"), ("magnification", "magnification"),
                           ("region_id", "standardized_region_id"), ("sample_matching_status", "sample_match_status")):
            if prior[field] != row[key]:
                raise ValueError(f"Reference feature lineage differs for {image_id}")
        expected = np.array([float(prior[key]) for key in pipeline.FEATURES])
        vector = maps["avgpool"].ravel()
        np.testing.assert_allclose(vector, expected, rtol=RTOL, atol=ATOL, err_msg=image_id)
        verification.append((image_id, row["original_path"], row["sample_match_status"],
                             float(np.max(abs(vector - expected)))))
        for layer in LAYERS:
            a = maps[layer]
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite activation at {image_id} {layer}")
            stats.append((image_id, layer, *a.shape, float(a.mean(dtype=np.float64)),
                          float(a.std(dtype=np.float64)),
                          " ".join(map(str, settings[layer]["channels"])) if layer in settings else "all 512"))
        raw_path = args.raw_root / row["original_path"]
        if sha256(raw_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Raw image hash mismatch for {image_id}")
        with Image.open(raw_path) as source:
            raw = np.array(source.convert("L"))
        np.savez_compressed(arrays / f"{image_id}.npz", **maps, feature_vector=vector,
                            reference_feature_vector=expected)
        individual(figures, image_id, raw, maps, settings, transform)
    combined(figures, selected, rows, results, settings, transform)
    with (args.output / "SEM_activation_statistics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "layer", "channels", "height", "width", "activation_mean",
                         "activation_population_sd", "displayed_zero_based_channels"))
        writer.writerows(stats)
    (args.output / "SEM_activation_display_settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8")
    lines = [
        "# ResNet18 layer visualizations for SEM morphology", "",
        f"Frozen torchvision ResNet18 IMAGENET1K_V1 in evaluation mode on {device}. "
        f"Checkpoint SHA-256 {checkpoint}. No weights changed and no training was performed.",
        "", "## Selection and extraction", "",
        "One QC-approved surface image per sample and magnification. The lowest common numbered region "
        "is preferred across magnifications. Ties and unnumbered regions use lexicographic morphology path order. "
        "The examples are illustrative. Each raw TIFF matched the QC source hash.",
        "", "Forward hooks captured conv1 before the in-place top-level ReLU, then relu, layer1 through layer4, "
        "and avgpool. Stage-specific channels are ranked by mean within-map spatial standard deviation across the "
        "six images. Ties use the lower index. Each spatial stage shows eight common zero-based channels, and the "
        "combined figure shows the first ranked channel for each stage. Avgpool is shown as a 512-value vector.",
        "", "The script imports the original SEMImages preprocessing and uses the original ordered 16-image "
        "batch context. It retains grayscale as three channels, bilinear aspect-preserving resizing, ImageNet "
        "normalization and centered zero padding in normalized space to 224 × 224. CNN input panels reverse "
        "normalization solely for display. NPZ arrays are unmodified C × H × W values.",
        "", "## Color scaling and statistics", "",
        "Conv1 uses a diverging scale symmetric about zero at the pooled 99th percentile of absolute "
        "displayed activations. Other spatial stages use a sequential scale from zero to their pooled "
        "99th percentile. Display clips at these bounds. Scales are shared across images within a stage "
        "and differ across stages. Some high-variance channels respond along the image–padding boundary, "
        "so the displayed responses can reflect padding as well as morphology. "
        "CSV means and population SDs use all elements of each raw tensor.",
        "", "## Verification", "",
        f"All 512 values per image matched the prior feature CSV at atol={ATOL:g}, rtol={RTOL:g}.",
        "", "| Image ID | Raw file | Sample match | Maximum absolute error |",
        "|---|---|---|---:|",
        *[f"| {image_id} | {path} | {status} | {error:.3g} |" for image_id, path, status, error in verification],
        "", "PNG exports are 350 dpi. SVG exports have vector text and plots with embedded raster panels.",
    ]
    (args.output / "SEM_ResNet18_activation_methodology.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Verified six pooled vectors. Maximum absolute error:", max(row[-1] for row in verification))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("feature-script", "manifest", "qc-manifest", "image-root", "raw-root", "weights",
                 "reference-features", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
