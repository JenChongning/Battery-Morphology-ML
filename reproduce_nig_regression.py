"""Reproduce historical NiG plating-label regression and audit its sensitivity."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torchvision import models, transforms

from extract_traditional_sem_features import describe


IDS = [f"N{i}" for i in range(1, 9)]
# Visible JEOL footer transcriptions in sorted original archive basename order.
MAG = (
    12000,1000,250,500,500,5000,5000,100,100,100,1000,15000,500,1000,10000,1000,1000,5000,5000,1000,5000,1000,5000,5000,
    5000,1000,5000,550,1000,500,250,5000,5000,5000,250,12000,250,10000,500,370,100,100,250,500,250,5000,100,1000,
    500,5000,1000,1000,5000,5000,5000,1000,500,500,5000,500,1000,800,1000,500,200,10000,1000,100,250,270,500,500,
)
REFERENCE = {("all", "CNN"): -.633, ("all", "CNN + temperature"): -1.144,
             ("without_N6", "CNN"): .647, ("without_N6", "CNN + temperature"): .844}


def csv_rows(path):
    return list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def digest(data):
    return sha256(data).hexdigest()


def audit(args):
    metadata = {m["original_sample_id"]: m for m in csv_rows(args.metadata) if m["material"] == "NiG"}
    assert set(metadata) == set(IDS)
    with ZipFile(args.source / "NiG_SEM_standardized.zip") as archive:
        regions = {r["original_filename"]: r for r in
                   csv.DictReader(StringIO(archive.read("image_manifest.csv").decode("utf-8-sig")))}
        for record in regions.values():
            if record["status"] == "included":
                assert digest(archive.read(record["relative_path"])) == record["sha256"]
    electro = []
    with ZipFile(args.source / "NiG_lithiation_standardized.zip") as standard, \
            ZipFile(args.source / "Ni_G_lithiation_csv.zip") as raw:
        for sample in IDS:
            m = metadata[sample]
            corrected = 700 if int(sample[1:]) <= 4 else 900
            assert int(float(m["temperature_C"])) == corrected
            raw_name = next(n for n in raw.namelist() if not n.startswith("__MACOSX/")
                            and PurePosixPath(n).name == m["original_filename"])
            checksums = {digest(raw.read(raw_name)), digest(standard.read(m["relative_path"])), m["sha256"]}
            assert len(checksums) == 1
            electro.append(dict(original_sample_id=sample, sample_id=m["sample_id"], temperature_C=corrected,
                                original_member=raw_name, standardized_member=m["relative_path"],
                                sha256=m["sha256"], hash_match=True))
    images, rows = [], []
    with ZipFile(args.source / "Ni-G SEM.zip") as raw:
        names = sorted(n for n in raw.namelist() if not n.startswith("__MACOSX/")
                       and re.fullmatch(r"N[1-8].*\.(bmp|tif)", PurePosixPath(n).name, re.I))
        assert len(names) == len(MAG) == 72
        assert set(regions) == {PurePosixPath(name).name for name in names}
        for name, mag in zip(names, MAG, strict=True):
            filename = PurePosixPath(name).name
            sample = filename[:2].upper()
            record = regions[filename]
            m = metadata[sample]
            assert record["sample_id"] == m["sample_id"]
            data = raw.read(name)
            if record["status"] == "included":
                assert digest(data) == record["sha256"]
            with Image.open(BytesIO(data)) as im:
                assert im.size == (1280, 1026) and im.mode == "L"
                pixel_hash = digest(str((1026, 1280)).encode() + im.tobytes())
                crop = im.crop((0, 0, 1280, 960))
                crop_hash = digest(crop.tobytes())
            token = re.search(r"_(700|900)(?:_|\.)", filename)
            rows.append(dict(original_sample_id=sample, sample_id=m["sample_id"], filename=filename,
                             temperature_C=int(float(m["temperature_C"])),
                             conflicting_filename_temperature_C=token[1] if token else "",
                             magnification=mag, magnification_source="manual JEOL footer transcription",
                             region_id=record["region_id"], original_region_token=record["original_region"],
                             region_status=record["status"], sha256=digest(data),
                             pixel_sha256=pixel_hash, crop_pixel_sha256=crop_hash))
            images.append(crop)
    for key in ("sha256", "pixel_sha256", "crop_pixel_sha256"):
        counts = Counter(r[key] for r in rows)
        for r in rows:
            r[key + "_occurrences"] = counts[r[key]]
    assert sum(r["region_status"] == "included" for r in rows) == 46
    return rows, images, electro


def extract(images, weights):
    state = weights.read_bytes()
    assert digest(state).startswith("f37072fd")
    model = models.resnet18()
    model.load_state_dict(torch.load(BytesIO(state), map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    model.fc = torch.nn.Identity()
    model.eval()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    params = models.ResNet18_Weights.IMAGENET1K_V1.transforms()
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                    transforms.ToTensor(), transforms.Normalize(params.mean, params.std)])
    with torch.inference_mode():
        cnn = np.stack([model(transform(im.convert("RGB"))[None]).numpy()[0] for im in images])
    traditional = np.stack([describe(np.asarray(im.resize((256, 192), Image.Resampling.LANCZOS)))
                            for im in images])
    assert cnn.shape == (72, 512) and traditional.shape == (72, 55)
    assert np.isfinite(cnn).all() and np.isfinite(traditional).all()
    return cnn, traditional


def feature_block(train, test, pca):
    mean, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0] = 1
    train, test = (train - mean) / sd, (test - mean) / sd
    if pca:
        center = train.mean(axis=0)
        _, _, axes = np.linalg.svd(train - center, full_matrices=False)
        train, test = (train - center) @ axes[:2].T, (test - center) @ axes[:2].T
    return train, test


def loo(indices, y, blocks):
    predicted = []
    for index in indices:
        train = indices[indices != index]
        if not blocks:
            predicted.append(y[train].mean())
            continue
        xs, xt = zip(*(feature_block(x[train], x[index], pca) for x, pca in blocks))
        x, test = np.column_stack(xs), np.concatenate(xt)
        center = x.mean(axis=0)
        x = x - center
        target = y[train] - y[train].mean()
        beta = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ target)
        predicted.append(y[train].mean() + (test - center) @ beta)
    return np.array(predicted)


def metrics(y, p):
    residual = y - p
    return dict(mae_mV=float(abs(residual).mean()), rmse_mV=float(np.sqrt(np.mean(residual**2))),
                r2=float(1 - np.sum(residual**2) / np.sum((y - y.mean())**2)))


def run(args):
    rows, images, electro = audit(args)
    notebook = json.loads(args.notebook.read_text(encoding="utf-8-sig"))["cells"]
    label_cell = "".join(notebook[16]["source"])
    target = np.array(json.loads(re.search(r'"plating_mV":\s*(\[[^\]]+\])', label_cell)[1]))
    cnn, traditional = extract(images, args.weights)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "NiG_SEM_audit.csv", rows)
    for r, value in zip(electro, target, strict=True):
        r.update(historical_plating_label_mV=value)
    write(args.output / "NiG_lithiation_audit.csv", electro)
    np.savez_compressed(args.output / "NiG_image_features.npz", cnn=cnn, traditional=traditional,
                        filenames=[r["filename"] for r in rows], sample_ids=[r["sample_id"] for r in rows])
    temperature = np.array([[r["temperature_C"]] for r in electro], dtype=float)
    scores, predictions, comparison, pooled_features = [], [], [], {}
    design = {"Mean": [], "Temperature": [("temperature", False)], "CNN": [("cnn", True)],
              "CNN + temperature": [("cnn", True), ("temperature", False)],
              "Traditional": [("traditional", True)],
              "Traditional + temperature": [("traditional", True), ("temperature", False)]}
    full = np.arange(8)
    for scope in ("72_historical_images", "46_region_identified_images"):
        def pool(features):
            return np.stack([features[[j for j, r in enumerate(rows) if r["original_sample_id"] == sample
                                       and (scope.startswith("72") or r["region_id"])]].mean(axis=0)
                             for sample in IDS]).astype(float)
        features = dict(cnn=pool(cnn), traditional=pool(traditional), temperature=temperature)
        pooled_features.update({f"{scope}_{name}": features[name] for name in ("cnn", "traditional")})
        for model, terms in design.items():
            blocks = [(features[name], pca) for name, pca in terms]
            full_pred = loo(full, target, blocks)
            for omitted in ("", *IDS):
                idx = full if not omitted else full[full != IDS.index(omitted)]
                p = full_pred if not omitted else loo(idx, target, blocks)
                cohort = "all" if not omitted else "without_" + omitted
                result = metrics(target[idx], p)
                scores.append(dict(image_scope=scope, cohort=cohort, model=model, n=len(idx), **result,
                                   full_model_scored_on_same_ids_r2=metrics(target[idx], full_pred[idx])["r2"]))
                predictions.extend(dict(image_scope=scope, cohort=cohort, model=model, sample=IDS[j],
                                        sample_id=electro[j]["sample_id"], actual_mV=target[j],
                                        prediction_mV=value) for j, value in zip(idx, p, strict=True))
                ref = REFERENCE.get((cohort, model)) if scope.startswith("72") else None
                if ref is not None:
                    comparison.append((cohort, model, ref, result["r2"], result["mae_mV"], result["rmse_mV"]))
    np.savez_compressed(args.output / "NiG_sample_features.npz", sample_ids=[r["sample_id"] for r in electro],
                        temperature_C=temperature.ravel(), **pooled_features)
    write(args.output / "NiG_sensitivity_metrics.csv", scores)
    write(args.output / "NiG_oof_predictions.csv", predictions)
    lines = [
        "# Phase 13 · NiG reproduction", "",
        "Verified 8 sample IDs, 72 raw SEM images, 46 standardized region members by SHA-256, "
        "and all 8 electrochemical files against original and master checksums.",
        f"Exact file, decoded-image and morphology-crop duplicate occurrences: "
        f"{', '.join(str(sum(c - 1 for c in Counter(r[key] for r in rows).values())) for key in ('sha256','pixel_sha256','crop_pixel_sha256'))}.",
        f"Magnification distribution from visible JEOL footers: {dict(sorted(Counter(r['magnification'] for r in rows).items()))}.",
        "The standardized region assignments map 5h, 10h and 50h filename tokens to R01–R03. "
        "The tokens do not independently establish physical region or pre-plating acquisition. "
        "Temperature-like filename tokens conflict with the master. Modeling used N1–N4 = 700 °C and N5–N8 = 900 °C.",
        "", "## Historical reference verification", "",
        "| Cohort | Model | Reference R² | Reproduced R² | MAE (mV) | RMSE (mV) | Rounds to reference |",
        "|---|---|---:|---:|---:|---:|---|",
        *[f"| {c} | {m} | {ref:.3f} | {value:.6f} | {mae:.3f} | {rmse:.3f} | {round(value,3)==ref} |"
          for c,m,ref,value,mae,rmse in comparison],
        "", "## Methods and interpretation", "",
        "Target is the eight positive plating_mV values in cell 16 of Copy_of_Untitled10.ipynb. "
        "The original voltage reference, plateau window and sign transformation have not been verified. "
        "This experiment reproduces the reported labels without substituting new electrochemical measurements.",
        "Historical preprocessing crops the footer at y=960, converts grayscale to RGB, resizes the shorter side "
        "to 256, center-crops 224 × 224 and applies ImageNet normalization. Frozen ResNet18 IMAGENET1K_V1 "
        "runs in evaluation mode on CPU, one image at a time. Feature vectors are mean-pooled by substrate.",
        "The independent NumPy regression fits fold-local population standardization, two PCA components per "
        "SEM block and ridge α=1 with an unpenalized intercept. Temperature is standardized separately. "
        "The mean baseline uses the training-fold mean. The conventional comparison uses the project’s 55 "
        "descriptors on the same morphology fields at 256 × 192 and the same regression structure. "
        "The older traditional NiG implementation was unavailable, so these are new baseline estimates.",
        "Every single-sample removal was tested under the fixed settings. Each removal changes both the training "
        "folds and evaluation set. The metrics CSV also scores the original eight-cohort out-of-fold predictions "
        "on the corresponding retained IDs, separating score-set changes from retraining effects without "
        "equating it to an independent test. The region-only run is a secondary cohort check, not tuning.",
        "There is no held-out external batch. Neither image replication nor improved scores after sample "
        "removal establish generalization.", "",
    ]
    (args.output / "NiG_reproduction_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[8:16]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "metadata", "notebook", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
