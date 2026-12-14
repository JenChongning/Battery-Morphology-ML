"""Fixed, sample-level CuSb regression, target audit and removal sensitivity."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler


TARGETS = ("late_voltage", "plateau_voltage", "dip_delta")
SHORT = {"late_voltage": "Late-stage voltage", "plateau_voltage": "Candidate plateau",
         "dip_delta": "Candidate dip difference"}
CANDIDATES = ("CuSb_3hr_N001", "CuSb_12hr_N001")
DESIGNS = {
    "Mean": (), "Duration": ("duration",), "Handcrafted": ("handcrafted",),
    "Handcrafted + duration": ("handcrafted", "duration"), "CNN": ("cnn",),
    "CNN + duration": ("cnn", "duration"), "Handcrafted + CNN": ("handcrafted", "cnn"),
    "All features": ("handcrafted", "cnn", "duration"),
}
PRIMARY = ("CNN", "CNN + duration")
COLORS = {"Mean": "#929ba5", "CNN": "#244b78", "CNN + duration": "#16877d",
          CANDIDATES[0]: "#c25b38", CANDIDATES[1]: "#7d4d89"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "svg.fonttype": "none", "font.size": 10})


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def indexed(rows):
    result = {row["sample_id"]: row for row in rows if row["sample_id"].startswith("CuSb_")}
    if len(result) != 14:
        raise ValueError("Expected fourteen CuSb sample IDs")
    if sum(row["sample_id"].startswith("CuSb_") for row in rows) != len(result):
        raise ValueError("Duplicate CuSb sample ID")
    return result


def read_trace(path, expected_hash):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Master hash mismatch for {path}")
    current_scale = None
    parsed = defaultdict(list)
    for fields in csv.reader(data.decode("utf-8-sig").splitlines()):
        if len(fields) == 2 and fields[0].isdigit():
            mode = fields[1]
        elif fields and fields[0] == "Record":
            current_scale = {"Current/uA": .001, "Current/mA": 1}[fields[2]]
            if fields[1] != "TestTime" or fields[4] != "Voltage/V":
                raise ValueError(f"Unexpected voltage or time units in {path}")
        elif len(fields) == 5 and fields[0].isdigit():
            h, m, s = map(float, fields[1].split(":"))
            parsed[mode].append((h * 3600 + m * 60 + s, float(fields[4]) * 1000,
                                 float(fields[2]) * current_scale))
    traces = {mode: np.asarray(records) for mode, records in parsed.items()}
    if set(traces) != {"Rest", "CCD"}:
        raise ValueError(f"Expected rest and CCD steps in {path}")
    test = traces["CCD"]
    if not np.isfinite(test).all() or np.any(np.diff(test[:, 0]) < 0) or np.any(test[:, 2] >= 0):
        raise ValueError(f"Unexpected CCD records in {path}")
    return traces


def load(root):
    meta = indexed(read(root / "battery_master_metadata_v3.csv"))
    labels = indexed(read(root / "lithiation_labels_candidate.csv"))
    cnn = indexed(read(root / "SEM_ResNet18_allmag_features.csv"))
    hand = indexed(read(root / "SEM_traditional_allmag_features.csv"))
    samples = sorted(meta)
    target_audit, traces = [], {}
    hcols = [key for key in hand[samples[0]] if key not in {"sample_id", "image_count", "sample_matching_status"}]
    ccols = [f"f_{i:03}" for i in range(512)]
    for sample in samples:
        m, label = meta[sample], labels[sample]
        if (cnn[sample]["image_count"], cnn[sample]["sample_matching_status"]) != (
            hand[sample]["image_count"], hand[sample]["sample_matching_status"]
        ):
            raise ValueError(f"SEM feature lineage differs for {sample}")
        if any(m[k] != label[k] for k in ("material", "condition", "electrodeposition_minutes", "original_filename")):
            raise ValueError(f"Label lineage differs for {sample}")
        path = root / "Cu_CuSb_lithiation_standardized" / m["relative_path"]
        raw = read_trace(path, m["sha256"])
        traces[sample] = raw
        ccd = raw["CCD"]
        t = ccd[:, 0] - ccd[0, 0]
        v, current = ccd[:, 1], ccd[:, 2]
        late = v[(t >= 36000) & (t <= 43200)]
        p = float(label["plateau_voltage_V"]) * 1000 if label["plateau_voltage_V"] else None
        d = float(label["candidate_dip_to_plateau_delta_V"]) * 1000 if label["candidate_dip_to_plateau_delta_V"] else None
        delta = np.diff(v)
        steep = (np.abs(delta) >= 100) & (np.diff(t) <= 10)
        if not len(late):
            raise ValueError(f"Empty late-stage window for {sample}")
        if p is not None:
            keep = (t >= float(label["plateau_start_s"])) & (t <= float(label["plateau_end_s"]))
            tt, vv = t[keep], v[keep]
            weights = np.r_[np.diff(tt), 0] + np.r_[0, np.diff(tt)]
            np.testing.assert_allclose(p, np.average(vv, weights=weights), atol=1e-8)
        if d is not None:
            local = v[t == float(label["nucleation_time_s"])]
            dip = float(label["nucleation_voltage_V"]) * 1000
            if not np.isclose(local, dip, atol=1e-8).any():
                raise ValueError(f"Candidate dip is absent from the measured record for {sample}")
            np.testing.assert_allclose(d, p - dip, atol=1e-8)
        target_audit.append(dict(
            sample_id=sample, deposition_minutes=m["electrodeposition_minutes"],
            sample_matching_status=cnn[sample]["sample_matching_status"], image_count=cnn[sample]["image_count"],
            late_voltage_mV=float(np.median(late)), plateau_voltage_mV=p, dip_delta_mV=d,
            voltage_reference=label["voltage_reference"], plateau_start_s=label["plateau_start_s"],
            plateau_end_s=label["plateau_end_s"], dip_time_s=label["nucleation_time_s"],
            raw_sha256=m["sha256"], CCD_duration_h=t[-1]/3600, current_min_mA=float(current.min()),
            current_max_mA=float(current.max()), late_min_mV=float(late.min()), late_max_mV=float(late.max()),
            full_CCD_min_mV=float(v.min()), full_CCD_max_mV=float(v.max()),
            jumps_at_least_100mV_within_10s=int(steep.sum()),
        ))
    matrix = {
        "cnn": np.array([[float(cnn[s][k]) for k in ccols] for s in samples]),
        "handcrafted": np.array([[float(hand[s][k]) for k in hcols] for s in samples]),
        "duration": np.array([[float(meta[s]["electrodeposition_minutes"])] for s in samples]),
    }
    assert matrix["handcrafted"].shape == (14, 55)
    assert all(np.isfinite(a).all() for a in matrix.values())
    targets = {k: np.array([r[k + "_mV"] if r[k + "_mV"] is not None else np.nan
                            for r in target_audit]) for k in TARGETS}
    assert [np.isfinite(targets[k]).sum() for k in TARGETS] == [14, 9, 7]
    return samples, matrix, targets, target_audit, traces


def design_fold(blocks, train, held):
    xx, tt = [], []
    for name, features in blocks:
        scaler = StandardScaler().fit(features[train])
        x, t = scaler.transform(features[train]), scaler.transform(features[[held]])
        if name != "duration":
            pca = PCA(n_components=2, svd_solver="full").fit(x)
            x, t = pca.transform(x), pca.transform(t)
        xx.append(x)
        tt.append(t)
    return np.column_stack(xx), np.column_stack(tt)


def score(y, predicted):
    errors = predicted - y
    return dict(MAE_mV=float(abs(errors).mean()), RMSE_mV=float(np.sqrt(np.mean(errors**2))),
                R2=float(1 - np.sum(errors**2) / np.sum((y - y.mean())**2)))


def loo(y, cohort, blocks, robust):
    predictions = []
    for held in cohort:
        train = cohort[cohort != held]
        if not blocks:
            predictions.append(float(y[train].mean()))
            continue
        x, test = design_fold(blocks, train, held)
        if robust:
            model = HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=5000, tol=1e-8)
        else:
            model = Ridge(alpha=1.0)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            model.fit(x, y[train])
        predictions.append(float(model.predict(test)[0]))
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite out-of-fold prediction")
    return np.array(predictions)


def experiment(samples, matrix, targets):
    summary, sensitivity, robust_rows, predictions = [], [], [], []
    for target, y in targets.items():
        complete = np.flatnonzero(np.isfinite(y))
        exclusions = [(), *((i,) for i in complete)]
        if target == "late_voltage":
            exclusions.append(tuple(samples.index(sample) for sample in CANDIDATES))
        full_predictions = {}
        for removed in exclusions:
            cohort = np.array([i for i in complete if i not in removed])
            omitted = " | ".join(samples[i] for i in removed)
            for robust in ((False, True) if not removed else (False,)):
                estimator = "Huber" if robust else "Ridge"
                baseline = score(y[cohort], loo(y, cohort, (), False))
                for name, terms in DESIGNS.items():
                    p = loo(y, cohort, [(term, matrix[term]) for term in terms], robust)
                    result = score(y[cohort], p)
                    if not robust and not removed:
                        full_predictions[name] = dict(zip(cohort, p))
                    row = dict(target=target, excluded_samples=omitted, estimator=estimator,
                               model=name, independent_sample_count=len(cohort), **result,
                               mean_baseline_MAE_mV=baseline["MAE_mV"],
                               mean_baseline_RMSE_mV=baseline["RMSE_mV"], mean_baseline_R2=baseline["R2"],
                               MAE_minus_mean_mV=result["MAE_mV"] - baseline["MAE_mV"],
                               RMSE_minus_mean_mV=result["RMSE_mV"] - baseline["RMSE_mV"],
                               R2_minus_mean=result["R2"] - baseline["R2"])
                    if removed:
                        original = np.array([full_predictions[name][i] for i in cohort])
                        row.update({f"complete_fit_on_retained_ids_{key}": value
                                    for key, value in score(y[cohort], original).items()})
                        sensitivity.append(row)
                    elif robust:
                        robust_rows.append(row)
                    else:
                        summary.append(row)
                    predictions.extend(dict(target=target, excluded_samples=omitted, estimator=estimator,
                                            model=name, sample_id=samples[i], actual_mV=y[i],
                                            prediction_mV=pred, residual_mV=pred-y[i])
                                       for i, pred in zip(cohort, p, strict=True))
    matched = {(r["target"], r["model"]): r for r in summary}
    for row in robust_rows:
        ridge = matched[row["target"], row["model"]]
        row.update({f"ridge_{k}": ridge[k] for k in ("MAE_mV", "RMSE_mV", "R2")})
    return summary, sensitivity, robust_rows, predictions


def export(fig, folder, stem):
    for suffix in ("png", "svg"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bar_metrics(ax, rows, metric, categories, models):
    width = .75 / len(models)
    for j, model in enumerate(models):
        values = [next(r[metric] for r in group if r["model"] == model) for group in rows]
        ax.bar(np.arange(len(categories)) + (j - (len(models)-1)/2)*width,
               values, width, color=COLORS[model], label=model)
    ax.set_xticks(range(len(categories)), categories)
    ax.set_ylabel(metric.replace("_mV", " (mV)").replace("R2", "R²"))
    ax.axhline(0, color=".45", lw=.6)


def plots(folder, traces, summary, sensitivity, robust, predictions):
    folder.mkdir()
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for sample, trace in traces.items():
        a = trace["CCD"]
        t = (a[:, 0] - a[0, 0])/3600
        if sample not in CANDIDATES:
            ax.plot(t, a[:, 1], color="#b9c2ca", alpha=.72, lw=.65, zorder=1)
        else:
            ax.plot(t, a[:, 1], color=COLORS[sample], lw=1, label=sample, zorder=2)
            window = (t >= 10) & (t <= 12)
            zoom.plot(t[window], a[window, 1], color=COLORS[sample], lw=1, label=sample)
        rest = trace["Rest"]
        ax.scatter((rest[:, 0] - a[0, 0])/3600, rest[:, 1], color=COLORS.get(sample, "#b9c2ca"),
                   s=7, alpha=.7)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Full recorded curves")
    ax.axvspan(10, 12, alpha=.10, color="#244b78")
    zoom.set(xlim=(10, 12), title="Late-stage target window")
    for a in (ax, zoom):
        a.set(xlabel="Time from CCD onset (h)", ylabel="Recorded cell voltage (mV)")
        a.grid(alpha=.18)
    export(fig, folder, "01_lithiation_curves")

    late = [r for r in summary + sensitivity if r["target"] == "late_voltage"]
    omitted = ["", *CANDIDATES, " | ".join(CANDIDATES)]
    groups = [[r for r in late if r["excluded_samples"] == key] for key in omitted]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, metric in zip(axes, ("MAE_mV", "RMSE_mV", "R2")):
        bar_metrics(ax, groups, metric, ["All\n14", "−3hr N001\n13", "−12hr N001\n13", "−Both\n12"],
                    ("Mean", *PRIMARY))
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Late-stage voltage after candidate removals")
    export(fig, folder, "02_candidate_exclusion")

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.4), layout="constrained")
    for ax, target in zip(axes, TARGETS):
        subset = [r for r in sensitivity if r["target"] == target and " | " not in r["excluded_samples"]]
        keys = list(dict.fromkeys(r["excluded_samples"] for r in subset))
        for model in PRIMARY:
            values = [next(r["R2"] for r in subset if r["model"] == model and r["excluded_samples"] == k) for k in keys]
            ax.plot(range(len(keys)), values, "o-", color=COLORS[model], lw=1, label=model)
            original = next(r["R2"] for r in summary if r["model"] == model and r["target"] == target)
            ax.axhline(original, color=COLORS[model], ls=":", lw=1)
        ax.axhline(0, color=".55", lw=.6)
        ax.set_xticks(range(len(keys)), [k.removeprefix("CuSb_") for k in keys], rotation=30, ha="right")
        ax.set(ylabel="OOF R²", title=SHORT[target])
        if target == "dip_delta":
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylabel("OOF R² (symlog)")
    axes[0].legend(frameon=False, ncol=2, fontsize=8)
    export(fig, folder, "03_single_sample_sensitivity")

    fig, axes = plt.subplots(3, 2, figsize=(9, 11), layout="constrained")
    for i, target in enumerate(TARGETS):
        for j, model in enumerate(PRIMARY):
            ax = axes[i, j]
            p = [r for r in predictions if r["target"] == target and r["model"] == model
                 and r["estimator"] == "Ridge" and not r["excluded_samples"]]
            x, y = [r["actual_mV"] for r in p], [r["prediction_mV"] for r in p]
            low, high = min(x+y), max(x+y)
            ax.plot([low, high], [low, high], "--", color=".55", lw=.8)
            for row in p:
                ax.scatter(row["actual_mV"], row["prediction_mV"], s=22,
                           color=COLORS.get(row["sample_id"], COLORS[model]))
            result = next(r for r in summary if r["target"] == target and r["model"] == model)
            ax.set(xlabel="Measured descriptor (mV)", ylabel="OOF prediction (mV)",
                   title=f"{SHORT[target]} · {model}\nn={len(p)}, R²={result['R2']:.3f}")
    export(fig, folder, "04_oof_parity")

    fig, axes = plt.subplots(3, 3, figsize=(12, 8), layout="constrained")
    for i, target in enumerate(TARGETS):
        for j, metric in enumerate(("MAE_mV", "RMSE_mV", "R2")):
            ax = axes[i, j]
            groups = [[r for r in rows if r["target"] == target] for rows in (summary, robust)]
            bar_metrics(ax, groups, metric, ["Ridge", "Huber"], ("Mean", *PRIMARY))
            if j == 0:
                ax.set_title(SHORT[target])
    axes[0, 0].legend(frameon=False, fontsize=8)
    export(fig, folder, "05_ridge_huber")

    fig, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    for i, target in enumerate(TARGETS):
        rows = [r for r in summary if r["target"] == target]
        for j, metric in enumerate(("MAE_mV", "RMSE_mV", "R2")):
            ax = axes[i, j]
            bar_metrics(ax, [rows], metric, [f"n={rows[0]['independent_sample_count']}"], ("Mean", *PRIMARY))
            if j == 0:
                ax.set_title(SHORT[target])
    axes[0, 0].legend(frameon=False, fontsize=8)
    export(fig, folder, "06_complete_cohort_metrics")


def report(output, targets, audit, full, sensitivity, robust):
    find = lambda rows, target, model, excluded="": next(
        r for r in rows if (r["target"], r["model"], r["excluded_samples"]) == (target, model, excluded))
    historical = {"late_voltage": (520.8, 357.1), "dip_delta": (22.08, 18.21)}
    late_all = find(full, "late_voltage", "CNN")
    dip = find(full, "dip_delta", "CNN")
    lines = [
        "# Phase 14 · CuSb regression and sample-removal sensitivity", "",
        "## Data and target verification", "",
        "All 14 CuSb electrochemical CSV hashes match the master. Sample-level all-magnification ResNet18 "
        "and handcrafted features have corresponding sample IDs, image counts and matching status. "
        "The pretrained weights, preprocessing, and existing pooled features were reused.",
        "", "- **Late-stage voltage (n = 14)** is the signed median recorded cell voltage from 10 to 12 h after CCD onset.",
        "- **Candidate plateau (n = 9)** is the time-weighted mean over the saved sample-specific plateau window.",
        "- **Candidate dip difference (n = 7)** is candidate plateau minus local dip. The recorded point and calculation were verified.",
        "", "All modeled responses are in mV. The reference and active plating phase remain unconfirmed. "
        "Plateau and dip targets are provisional recorded-voltage descriptors. Missing labels stay unavailable.",
        "", "## Regression and reproducibility", "",
        f"scikit-learn {sklearn.__version__}. Each leave-one-out fold fits standardization and two PCA "
        "components separately for each SEM feature block. Duration is standardized and concatenated as a scalar. "
        "Ridge α=1 uses an intercept. Huber uses fixed ε=1.35, α=1, maximum 5,000 iterations and tolerance 1e−8. "
        "The two losses have different scales. The mean baseline uses only training labels. "
        "No parameter selection or CNN retraining was performed.",
        "Each metric uses one out-of-fold prediction per retained experimental sample. R² is calculated once "
        "over the complete prediction vector. Residuals are predicted minus observed. Original OOF predictions "
        "rescored on retained IDs are included to illustrate changes in evaluation composition.",
        "", "| Target | Model | n | MAE (mV) | RMSE (mV) | R² | Prior figure MAE (mV) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for target in TARGETS:
        for model in ("Mean", *PRIMARY):
            r = find(full, target, model)
            prior = historical.get(target)
            old = (f"{prior[model == 'CNN']:.2f}" if prior and model in {"Mean", "CNN"} else "—")
            lines.append(f"| {SHORT[target]} | {model} | {r['independent_sample_count']} | "
                         f"{r['MAE_mV']:.3f} | {r['RMSE_mV']:.3f} | {r['R2']:.3f} | {old} |")
    lines.extend(["", "The prior poster and Phase 8 figures supply reference scores. Their underlying metrics CSV "
                  "and modeling implementation were unavailable. The CNN candidate-dip scores agree at published "
                  "precision (MAE 18.21 mV, RMSE 24.30 mV, R² −0.065). The late-stage CNN MAE does not reproduce "
                  "the archived 357.1 mV. CNN plus duration also does not reproduce the poster’s 18.04 mV dip MAE. "
                  "Comparisons here use the fixed documented reconstruction and retain the discrepancies.",
                  "", "## Influential curves and sample-removal results", ""])
    for sample in CANDIDATES:
        r = next(r for r in audit if r["sample_id"] == sample)
        lines.append(f"- **{sample}** has a late median of {r['late_voltage_mV']:.1f} mV, range "
                     f"{r['late_min_mV']:.1f} to {r['late_max_mV']:.1f} mV in that window, and "
                     f"{r['jumps_at_least_100mV_within_10s']} ≥100 mV jumps within 10 s across CCD. "
                     f"Current stayed between {r['current_min_mA']:.4f} and {r['current_max_mA']:.4f} mA.")
    lines.extend(["", "The 3 h trace develops a sustained downward drift with repeated excursions. "
                  "The 12 h trace shows repeated abrupt transitions between negative voltage levels. "
                  "The recorded current remains cathodic. The traces support abnormal behavior and raise hypotheses "
                  "of intermittent contact, cell instability or genuine polarization. The traces alone cannot determine "
                  "cause. Instrument logs, contact verification and independent repeats are needed before permanent exclusion.",
                  "", "| Removed | Model | n | MAE (mV) | RMSE (mV) | R² | ΔR² vs full | MAE/RMSE vs full |",
                  "|---|---|---:|---:|---:|---:|---:|---|"])
    for removed in [*CANDIDATES, " | ".join(CANDIDATES)]:
        for model in PRIMARY:
            b = find(full, "late_voltage", model)
            r = find(sensitivity, "late_voltage", model, removed)
            direction = "/".join("lower" if r[k] < b[k] else "higher" if r[k] > b[k] else "same"
                                 for k in ("MAE_mV", "RMSE_mV"))
            lines.append(f"| {removed.replace(' | ', ' and ')} | {model} | {r['independent_sample_count']} | "
                         f"{r['MAE_mV']:.3f} | {r['RMSE_mV']:.3f} | {r['R2']:.3f} | "
                         f"{r['R2']-b['R2']:+.3f} | {direction} |")
    lines.extend(["", "### Are the two candidates uniquely influential?", ""])
    for target in TARGETS:
        for model in PRIMARY:
            rows = [r for r in sensitivity if r["target"] == target and r["model"] == model
                    and " | " not in r["excluded_samples"]]
            best = max(rows, key=lambda r: r["R2"])
            worst = min(rows, key=lambda r: r["R2"])
            base = find(full, target, model)
            improved = sum(r["R2"] > base["R2"] for r in rows)
            lines.append(f"- {SHORT[target]}, {model}. {improved}/{len(rows)} single removals increased R². "
                         f"Highest was {best['R2']:.3f} without {best['excluded_samples']}, and lowest "
                         f"{worst['R2']:.3f} without {worst['excluded_samples']}.")
    lines.extend(["", "### Baseline, duration and robust regression comparisons", "",
                  "Differences below are relative to the stated comparator on the identical complete target cohort. "
                  "Negative MAE/RMSE differences and positive R² differences favor the first model.", "",
                  "| Target | Comparison | ΔMAE (mV) | ΔRMSE (mV) | ΔR² |",
                  "|---|---|---:|---:|---:|"])
    for target in TARGETS:
        comparisons = [
            ("Ridge CNN vs mean", find(full, target, "CNN"), find(full, target, "Mean")),
            ("Ridge CNN + duration vs CNN", find(full, target, PRIMARY[1]), find(full, target, PRIMARY[0])),
            *[(f"Huber vs ridge, {model}", find(robust, target, model), find(full, target, model))
              for model in PRIMARY],
        ]
        for label, a, b in comparisons:
            lines.append(f"| {SHORT[target]} | {label} | {a['MAE_mV']-b['MAE_mV']:+.3f} | "
                         f"{a['RMSE_mV']-b['RMSE_mV']:+.3f} | {a['R2']-b['R2']:+.3f} |")
    lines.extend(["", "No candidate was permanently excluded. Removal changes both evaluation membership "
                  "and fitted models. Results are retrospective and do not establish independently validated performance. "
                  "The plateau and dip cohorts were analyzed separately without transferring late-stage exclusions.", "",
                  "Numerical results for every configuration, the fold predictions, target audit, and publication figures "
                  "accompany this report."])
    (output / "CuSb_sensitivity_analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    joint = find(sensitivity, "late_voltage", "CNN", " | ".join(CANDIDATES))
    (output / "CuSb_poster_summary.md").write_text(
        "# CuSb morphology and voltage prediction\n\n"
        "Fixed sample-level leave-one-out comparisons used pooled SEM features. "
        "Cohorts were 14 late-stage voltages, nine candidate plateaus, and seven candidate dip differences.\n\n"
        f"- CNN late-stage voltage, all 14: MAE {late_all['MAE_mV']:.2f} mV, R² {late_all['R2']:.3f}.\n"
        f"- CNN late-stage voltage, after removing both flagged samples: MAE {joint['MAE_mV']:.2f} mV, "
        f"R² {joint['R2']:.3f}, n=12.\n"
        f"- CNN candidate dip difference: MAE {dip['MAE_mV']:.2f} mV, R² {dip['R2']:.3f}, n=7.\n\n"
        "The extreme traces require instrument or experimental confirmation. "
        "Removals are exploratory. Targets are recorded-voltage descriptors and the Li/Li⁺ reference is unconfirmed.\n",
        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples, matrix, targets, audit, traces = load(args.dataset)
    full, sensitivity, robust, predictions = experiment(samples, matrix, targets)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("model_comparison", full), ("sample_removal_sensitivity", sensitivity),
        ("out_of_fold_predictions", predictions), ("robust_regression_comparison", robust),
        ("target_audit", audit),
    ):
        write(args.output / f"CuSb_{name}.csv", rows)
    plots(args.output / "figures", traces, full, sensitivity, robust, predictions)
    report(args.output, targets, audit, full, sensitivity, robust)
    print(f"{len(full) + len(sensitivity) + len(robust)} comparisons, {len(predictions)} OOF predictions")


if __name__ == "__main__":
    main()
