"""Inventory and plot standardized lithiation exports and quantify reviewed candidates."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TARGETS = ("nucleation_voltage", "nucleation_time", "plateau_voltage", "nucleation_overpotential",
           "plating_overpotential", "plateau_fluctuation", "plateau_slope")
# Hours from the first CCD record. Each interval was chosen after reviewing the full trace.
# Tuple entries are onset display, local dip search, post-transition interval and possible Sb shoulder.
WINDOWS = {
    "NiG_T700_N001": ((0, .85), (.40, .52), (9, 19.8), None),
    "NiG_T700_N002": ((0, 1.7), (1.08, 1.35), (10, 19.8), None),
    "NiG_T700_N003": ((0, 1.35), (.84, 1.05), (10, 19.8), None),
    "NiG_T700_N004": ((0, 1.15), (.70, .84), (10, 19.8), None),
    "NiG_T900_N001": ((0, .65), (.26, .38), (12, 23), None),
    "NiG_T900_N002": ((0, .62), (.25, .40), (12, 24), None),
    "NiG_T900_N003": ((0, .62), (.23, .38), (4, 9), None),
    "NiG_T900_N004": ((0, .60), (.18, .25), (10, 23), None),
    "CuSb_10min_N001": ((0, 9.3), (8.12, 8.65), (9.8, 13.1), None),
    "CuSb_12hr_N001": ((0, 3.6), None, None, None),
    "CuSb_12hr_N002": ((0, 2.2), None, None, None),
    "CuSb_12hr_N003": ((0, 4.2), (3.05, 3.3), (8, 13.35), None),
    "CuSb_1hr_N001": ((0, 9.5), (8.55, 9.03), (10.7, 13.45), (1.2, 3.15)),
    "CuSb_1hr_N002": ((0, 3.3), (.87, 1.18), (8, 13.05), None),
    "CuSb_1min_N001": ((0, 3.6), None, (8.6, 12.9), None),
    "CuSb_2min_N001": ((0, 3.6), (2.67, 2.88), (5.5, 12.8), None),
    "CuSb_3hr_N001": ((0, 4), None, None, None),
    "CuSb_3hr_N002": ((0, 5.5), (4.0, 4.63), (8.0, 13.35), None),
    "CuSb_3min_N001": ((0, 8.25), None, None, None),
    "CuSb_48hr_N001": ((0, 3.8), (2.44, 2.73), (9, 13.4), None),
    "CuSb_4min_N001": ((0, 4.3), None, None, None),
    "CuSb_5min_N001": ((0, 8.7), None, (8.7, 13.1), None),
}
ANOMALIES = {
    "NiG_T700_N002": "Sharp excursions at startup and near zero crossing; later dip attribution uncertain",
    "NiG_T900_N002": "Large startup negative excursions; wiring or transient origin unconfirmed",
    "NiG_T900_N003": "Late negative drift and fluctuations after the earlier quasi-flat segment",
    "CuSb_12hr_N001": "Large repeated negative excursions and discontinuities; stable plating plateau unclear",
    "CuSb_12hr_N002": "Noisy negative branch near -0.3 V without clear recovery into stable plating",
    "CuSb_1hr_N002": "Abrupt secondary drop near 2.4 h separates the initial dip from the later plateau",
    "CuSb_1min_N001": "Severe excursions and jumps; late quasi-flat segment does not verify plating",
    "CuSb_2min_N001": "Strong early polarity-like voltage excursions before a second descent; current stays negative",
    "CuSb_3hr_N001": "Severe sustained negative drift and large discontinuities; stable plating plateau unclear",
    "CuSb_3hr_N002": "Isolated startup negative transient excluded from the local dip search",
    "CuSb_3min_N001": "Repeated dips and drifting negative segment; onset and stable plateau unclear",
    "CuSb_4min_N001": "Large excursions and resets; stable plating plateau unclear",
    "CuSb_5min_N001": "Transient voltage spikes and current excursion; late flat section is a candidate only",
}
WEAK_DIPS = {"CuSb_10min_N001", "CuSb_1hr_N002", "CuSb_3hr_N002"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sources(dataset, extra_zips, metadata):
    known = defaultdict(set)
    for row in metadata:
        for key in ("new_filename", "relative_path"):
            known[PurePosixPath(row[key]).name.casefold()].add(row["sample_id"])
    for file in sorted(dataset.rglob("*")):
        if file.is_file() and file.suffix.lower() in {".csv", ".cex"} and (
                "lithiation" in {part.casefold() for part in file.parts}
                or file.name.casefold() in known or file.stem.casefold().endswith("_lithiation")):
            yield str(file), file.name, file.read_bytes()
    for path in extra_zips:
        with ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                file = PurePosixPath(member)
                if file.suffix.lower() in {".csv", ".cex"} and (
                        file.name.casefold() in known or file.stem.casefold().endswith("_lithiation")
                        or "lithiation" in {part.casefold() for part in file.parts}):
                    yield f"{path}!/{member}", file.name, archive.read(member)


def seconds(text):
    match = re.fullmatch(r"(?:(\d+)[dD -]\s*)?(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)", text.strip())
    if not match:
        raise ValueError(f"Unrecognized TestTime {text!r}")
    days, hours, minutes, secs = match.groups()
    return int(days or 0) * 86400 + int(hours) * 3600 + int(minutes) * 60 + float(secs)


def parse(data):
    blocks = []
    columns = set()
    for row in csv.reader(StringIO(data.decode("utf-8-sig"))):
        if not row or not any(row):
            continue
        row = [cell.strip() for cell in row]
        if row[0] == "Step":
            continue
        if len(row) == 2 and row[0].isdigit():
            blocks.append((int(row[0]), row[1], []))
            continue
        if row[0] == "Record":
            columns.update(row)
            if len(row) != 5 or row[1] != "TestTime" or row[4] != "Voltage/V":
                raise ValueError(f"Unrecognized columns {row}")
            current_scale = {"Current/uA": .001, "Current/mA": 1}[row[2]]
            capacity_scale = {"Capacity/uAh": .001, "Capacity/mAh": 1}[row[3]]
            continue
        if not blocks or len(row) != 5:
            raise ValueError(f"Malformed record {row}")
        record, time, current, capacity, voltage = row
        blocks[-1][2].append((int(record), seconds(time), float(voltage),
                              float(current) * current_scale, float(capacity) * capacity_scale))
    steps = [(number, mode, np.array(rows, dtype=float)) for number, mode, rows in blocks if rows]
    if not steps:
        raise ValueError("No numeric records")
    joined = np.concatenate([array for _, _, array in steps])
    if not np.isfinite(joined).all() or np.any(np.diff(joined[:, 1]) < 0):
        raise ValueError("Non-finite values or nonmonotonic test clock")
    return steps, sorted(columns)


def classify(mode):
    if mode.casefold() == "rest":
        return "Rest"
    if mode.casefold() == "ccd":
        return "CCD"
    return "Other"


def inventory(dataset, archives, metadata):
    by_name = {m["new_filename"].casefold(): m for m in metadata}
    records, curves = [], {}
    for path, name, data in sources(dataset, archives, metadata):
        digest = sha256(data).hexdigest()
        mapping = by_name.get(name.casefold())
        row = dict(sample_id=mapping["sample_id"] if mapping else "", source_path=path,
                   format=Path(name).suffix.lower().lstrip("."), sha256=digest,
                   metadata_sha256=mapping["sha256"] if mapping else "",
                   mapping_status="unmatched file")
        records.append(row)
        if not mapping:
            continue
        sample = row["sample_id"]
        row.update(material=mapping["material"], condition=mapping["condition"],
                   original_filename=mapping["original_filename"],
                   verification_note=mapping["verification_note"],
                   metadata_hash_match=digest == mapping["sha256"])
        if digest != mapping["sha256"]:
            row["mapping_status"] = "hash mismatch; hold for review"
            continue
        row["mapping_status"] = "matched by standardized filename and SHA-256"
        if row["format"] == "cex":
            row.update(data_status="CEX requires vendor CSV export", voltage_reference="unconfirmed")
            continue
        try:
            steps, columns = parse(data)
        except (ValueError, KeyError, UnicodeError) as exc:
            row.update(data_status="parse failed", issue=str(exc))
            continue
        if sample in curves:
            row["data_status"] = "duplicate source copy; already inventoried"
            continue
        curves[sample] = steps
        ccd = [a for _, mode, a in steps if classify(mode) == "CCD"]
        total = np.concatenate([a for _, _, a in steps])
        loaded = np.concatenate(ccd) if ccd else np.empty((0, 5))
        duration = sum(a[-1, 1] - a[0, 1] for a in ccd)
        measured = float(np.median(loaded[:, 3])) if len(loaded) else ""
        expected = 72000 if re.search(r"20\s*h", mapping["original_filename"], re.I) else ""
        row.update(data_status="parsed", columns=" | ".join(columns),
                   source_time_format="elapsed HH:MM:SS with D-HH:MM:SS after 24 h" if np.max(total[:, 1]) >= 86400
                   else "elapsed HH:MM:SS",
                   standardized_units="s | V | mA | mAh", voltage_reference="unconfirmed; recorded cell voltage",
                   steps=" | ".join(f"{i}:{mode} ({len(a)} records)" for i, mode, a in steps),
                   sample_count=len(total), rest_record_count=sum(len(a) for _, mode, a in steps
                                                                  if classify(mode) == "Rest"),
                   ccd_record_count=len(loaded), test_duration_s=total[-1, 1] - total[0, 1],
                   ccd_duration_s=duration, nominal_duration_from_filename_s=expected,
                   observed_duration_vs_filename=("shorter" if expected and duration < expected else
                                                   "meets filename duration" if expected else "unknown"),
                   current_mA=measured, ccd_current_min_mA=float(min(loaded[:, 3])) if len(loaded) else "",
                   ccd_current_max_mA=float(max(loaded[:, 3])) if len(loaded) else "",
                   ccd_nonnegative_current_records=int(np.sum(loaded[:, 3] >= 0)),
                   min_voltage_V=float(min(total[:, 2])), max_voltage_V=float(max(total[:, 2])),
                   final_voltage_V=float(total[-1, 2]),
                   final_capacity_mAh=float(loaded[-1, 4]) if len(loaded) else "")
    listed = {r["sample_id"] for r in records}
    for m in metadata:
        if m["sample_id"] not in listed:
            records.append(dict(sample_id=m["sample_id"], material=m["material"], condition=m["condition"],
                                original_filename=m["original_filename"], metadata_sha256=m["sha256"],
                                data_status="source missing"))
    return records, curves


def ccd_trace(steps):
    return next((a for _, mode, a in steps if classify(mode) == "CCD"), np.empty((0, 5)))


def save(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def inspection(curves, output):
    for material in ("NiG", "CuSb"):
        ids = [sample for sample in curves if sample.startswith(material + "_")]
        fig, axes = plt.subplots((len(ids) + 2) // 3, 3, figsize=(15, 2.8 * ((len(ids) + 2) // 3)),
                                 layout="constrained", squeeze=False)
        for ax, sample in zip(axes.flat, ids):
            a = ccd_trace(curves[sample])
            ax.plot((a[:, 1] - a[0, 1]) / 3600, a[:, 2], lw=.75)
            ax.axhline(0, color=".65", lw=.6)
            ax.set(title=sample, xlabel="CCD elapsed (h)", ylabel="Recorded voltage (V)")
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(ids):]:
            ax.set_axis_off()
        save(fig, output / f"{material}_full_CCD_overview.png")


def interval_points(t, interval):
    return (t >= interval[0] * 3600) & (t <= interval[1] * 3600)


def plateau_stats(t, v):
    # Weight by the adjacent elapsed intervals, so dense transient logging does not dominate.
    weights = np.r_[np.diff(t), 0] + np.r_[0, np.diff(t)]
    center = np.average(t, weights=weights)
    mean = np.average(v, weights=weights)
    x = (t - center) / 3600
    slope = np.average(x * (v - mean), weights=weights) / np.average(x * x, weights=weights)
    residual = v - mean - slope * x
    return float(mean), float(np.sqrt(np.average(residual**2, weights=weights))), float(slope)


def candidates(metadata, records, curves):
    primary = {}
    for record in records:
        primary.setdefault(record["sample_id"], record)
        if record.get("data_status") == "parsed":
            primary[record["sample_id"]] = record
    labels = []
    for m in metadata:
        sample = m["sample_id"]
        record = primary[sample]
        row = {key: m[key] for key in ("sample_id", "material", "condition", "temperature_C",
                                       "electrodeposition_minutes", "separator_configuration",
                                       "original_filename")}
        row.update({key: record.get(key, "") for key in (
            "source_path", "current_mA", "test_duration_s", "ccd_duration_s", "voltage_reference",
            "observed_duration_vs_filename", "nominal_duration_from_filename_s"
        )})
        row.update(dict.fromkeys(("nucleation_voltage_V", "nucleation_time_s", "nucleation_test_time_s",
                                  "plateau_voltage_V", "plateau_start_s", "plateau_end_s",
                                  "plateau_fluctuation_V", "plateau_slope_V_per_h",
                                  "nucleation_overpotential_V", "apparent_plating_overpotential_V",
                                  "candidate_dip_to_plateau_delta_V", "dip_search_start_s",
                                  "dip_search_end_s", "possible_alloying_start_s",
                                  "possible_alloying_end_s"), ""))
        row.update({target + "_quality": "unavailable" for target in TARGETS})
        row.update(sample_identity_quality="uncertain" if "ss li" in m["original_filename"].casefold()
                   else "valid", current_direction_quality="unavailable",
                   possible_alloying="not assessed", review_state="pending manual approval",
                   supervised_label_status="hold", notes="", exclusion_reasons="")
        reasons = []
        if row["sample_identity_quality"] == "uncertain":
            reasons.append("Original filename contains ss li; bare-Cu identity unconfirmed")
        if sample not in curves:
            reasons.append(record.get("data_status", "No verified readable source"))
            row["exclusion_reasons"] = " | ".join(reasons)
            labels.append(row)
            continue
        a = ccd_trace(curves[sample])
        if not len(a):
            row["exclusion_reasons"] = "No constant-current discharge step"
            labels.append(row)
            continue
        t, v = a[:, 1] - a[0, 1], a[:, 2]
        polarity_ok = not np.any(a[:, 3] >= 0)
        row["current_direction_quality"] = "valid" if polarity_ok else "uncertain"
        if not polarity_ok:
            reasons.append("Nonnegative CCD current records; check sign and setup")
        if row["observed_duration_vs_filename"] == "shorter":
            reasons.append("Recorded CCD ends before 20 h suggested by original filename; termination cause unknown")
        if sample in ANOMALIES:
            reasons.append(ANOMALIES[sample])
        reasons.append("Li/Li+ reference and metallic plating phase unconfirmed in source")
        _, dip, plateau, alloy = WINDOWS.get(sample, (None, None, None, None))
        if m["material"] == "CuSb":
            row["possible_alloying"] = ("Positive-voltage shoulder; possible Sb alloying"
                                       if alloy else "Positive-voltage processes may include alloying; no discrete segment assigned")
        elif m["material"] == "NiG":
            row["possible_alloying"] = "Sb alloying not applicable; graphite lithiation may contribute to early response"
        if alloy:
            row["possible_alloying_start_s"], row["possible_alloying_end_s"] = (h * 3600 for h in alloy)
        if polarity_ok and dip:
            row["dip_search_start_s"], row["dip_search_end_s"] = (h * 3600 for h in dip)
            indices = np.flatnonzero(interval_points(t, dip))
            if len(indices) >= 5:
                local = v[indices]
                index = indices[np.argmin(local)]
                flank = max(3, len(indices) // 8)
                # Require evidence of a local recovery on both sides; reject edge minima.
                if (indices[0] < index < indices[-1] and v[index] < 0
                        and min(np.median(local[:flank]), np.median(local[-flank:])) - v[index] >= .001):
                    row.update(nucleation_voltage_V=float(v[index]), nucleation_time_s=float(t[index]),
                               nucleation_test_time_s=float(a[index, 1]), nucleation_voltage_quality="uncertain",
                               nucleation_time_quality="uncertain")
                    if sample in WEAK_DIPS:
                        reasons.append("Shallow or interrupted local dip; nucleation attribution is weak")
                else:
                    reasons.append("Selected onset interval lacks a resolved dip and recovery")
        if polarity_ok and plateau:
            mask = interval_points(t, plateau)
            tt, vv = t[mask], v[mask]
            if len(tt) >= 5 and np.ptp(tt) > 0:
                mean, noise, slope = plateau_stats(tt, vv)
                row.update(plateau_voltage_V=mean, plateau_start_s=float(tt[0]), plateau_end_s=float(tt[-1]),
                           plateau_fluctuation_V=noise, plateau_slope_V_per_h=slope,
                           plateau_voltage_quality="uncertain", plateau_fluctuation_quality="uncertain",
                           plateau_slope_quality="uncertain")
                if row["nucleation_voltage_V"] != "" and mean > row["nucleation_voltage_V"]:
                    row["candidate_dip_to_plateau_delta_V"] = mean - row["nucleation_voltage_V"]
                    row["nucleation_overpotential_quality"] = "uncertain"
        if row["nucleation_voltage_V"] == "":
            reasons.append("No defensible metallic nucleation candidate selected")
        if row["plateau_voltage_V"] == "":
            reasons.append("No defensible plateau interval selected")
        row["exclusion_reasons"] = " | ".join(reasons)
        row["notes"] = "Time coordinates are relative to CCD onset except nucleation_test_time_s"
        labels.append(row)
    return labels


def axis_style(ax, xlabel, title):
    ax.set(title=title, xlabel=xlabel, ylabel="Recorded voltage (V)")
    ax.axhline(0, color="0.55", linewidth=.65)
    ax.grid(alpha=.2)


def markers(ax, row, offset=0):
    if row["nucleation_voltage_V"] != "":
        ax.scatter((row["nucleation_time_s"] + offset) / 3600, row["nucleation_voltage_V"],
                   s=24, color="#b82d45", zorder=5, label="Candidate local dip")
    if row["plateau_start_s"] != "":
        ax.axvspan((row["plateau_start_s"] + offset) / 3600, (row["plateau_end_s"] + offset) / 3600,
                   color="#19806a", alpha=.16, label="Candidate plateau")
    if row["possible_alloying_start_s"] != "":
        ax.axvspan((row["possible_alloying_start_s"] + offset) / 3600,
                   (row["possible_alloying_end_s"] + offset) / 3600, color="#cb8c22", alpha=.14,
                   label="Possible Sb-related shoulder")


def plot_review(labels, curves, output):
    for row in labels:
        sample = row["sample_id"]
        if sample not in curves:
            fig, ax = plt.subplots(figsize=(8, 2.6))
            ax.set_axis_off()
            ax.text(.5, .64, sample, ha="center", fontsize=15, weight="bold")
            ax.text(.5, .35, "Curve unavailable: export the CEX file to CSV.", ha="center")
            if row["sample_identity_quality"] == "uncertain":
                ax.text(.5, .14, "Original filename contains ss li; material pending verification.",
                        ha="center", color="#b82d45")
            save(fig, output / f"{sample}_export_required.png")
            continue
        steps = curves[sample]
        a = ccd_trace(steps)
        first = min(values[0, 1] for _, _, values in steps)
        offset = a[0, 1] - first
        t = (a[:, 1] - a[0, 1]) / 3600
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
        full, capacity, initial, detail = axes.flat
        for number, mode, points in steps:
            full.plot((points[:, 1] - first) / 3600, points[:, 2], lw=.85, label=f"{number} {mode}")
            if classify(mode) == "Rest":
                full.scatter((points[:, 1] - first) / 3600, points[:, 2], s=13, zorder=3)
        axis_style(full, "Test elapsed time (h)", "Full recorded voltage range, including rest")
        markers(full, row, offset)
        full.legend(fontsize=8)
        capacity.plot(a[:, 4], a[:, 2], lw=.75)
        axis_style(capacity, "Reported CCD capacity (mAh)", "Voltage versus capacity")
        if row["nucleation_time_s"] != "":
            index = np.argmin(abs(t * 3600 - row["nucleation_time_s"]))
            capacity.scatter(a[index, 4], a[index, 2], color="#b82d45", s=22)
        inset, dip, plateau, _ = WINDOWS.get(sample, ((0, t[-1]), None, None, None))
        initial.plot(t, a[:, 2], lw=.85)
        markers(initial, row)
        initial.set_xlim(inset)
        keep = (t >= inset[0]) & (t <= inset[1])
        if any(keep):
            low, high = np.min(a[keep, 2]), np.max(a[keep, 2])
            initial.set_ylim(low - .06 * (high - low), high + .06 * (high - low))
        axis_style(initial, "CCD elapsed time (h)", "Enlarged initial lithiation")
        if dip:
            padding = (dip[1] - dip[0]) * .6
            detail_bounds = (max(0, dip[0] - padding), dip[1] + padding)
            heading = "Local onset review"
        elif plateau:
            detail_bounds, heading = plateau, "Candidate plateau review"
        else:
            detail_bounds, heading = inset, "Near-zero crossing review; no dip assigned"
        mask = (t >= detail_bounds[0]) & (t <= detail_bounds[1])
        detail.plot(t[mask], a[mask, 2], lw=.85)
        axis_style(detail, "CCD elapsed time (h)", heading)
        markers(detail, row)
        detail.set_xlim(detail_bounds)
        if any(mask):
            zz = a[mask, 2]
            edge = max(.002, .06 * np.ptp(zz))
            detail.set_ylim(min(zz) - edge, max(zz) + edge)
        fig.suptitle(f"{sample}  |  {row['separator_configuration'] or 'separator unconfirmed'}")
        save(fig, output / f"{sample}.png")
    for material, name in (("NiG", "graphitization_temperature"), ("CuSb", "deposition_duration")):
        groups = defaultdict(list)
        for row in labels:
            if row["material"] == material and row["sample_id"] in curves:
                groups[row["condition"]].append(row)
        if not groups:
            continue
        conditions = sorted(groups, key=lambda k: int(re.search(r"\d+", k)[0]) * (60 if k.endswith("hr") else 1))
        fig, axes = plt.subplots((len(conditions) + 1) // 2, 2, figsize=(12, 3.0 * ((len(conditions) + 1) // 2)),
                                 layout="constrained", squeeze=False)
        for ax, condition in zip(axes.flat, conditions):
            for row in groups[condition]:
                steps = curves[row["sample_id"]]
                trace = np.concatenate([a for _, _, a in steps])
                ax.plot((trace[:, 1] - trace[0, 1]) / 3600, trace[:, 2], lw=.75,
                        label=row["sample_id"])
            axis_style(ax, "Test elapsed time (h)", condition)
            ax.legend(fontsize=7)
        for ax in list(axes.flat)[len(conditions):]:
            ax.set_axis_off()
        save(fig, output / f"{material}_by_{name}_full_voltage.png")
    references = [row for row in labels if row["material"] == "Cu"]
    if references:
        fig, ax = plt.subplots(figsize=(10, 3.8))
        if any(row["sample_id"] in curves for row in references):
            for row in references:
                if row["sample_id"] in curves:
                    trace = np.concatenate([a for _, _, a in curves[row["sample_id"]]])
                    ax.plot((trace[:, 1] - trace[0, 1]) / 3600, trace[:, 2], label=row["sample_id"])
            axis_style(ax, "Test elapsed time (h)", "Bare-Cu reference records")
            ax.legend()
        else:
            ax.set_axis_off()
            ax.text(.5, .85, "Bare-Cu reference curves unavailable", ha="center", fontsize=15, weight="bold")
            for index, row in enumerate(references):
                ax.text(.5, .63 - .17 * index, f"{row['sample_id']}   {row['original_filename']}",
                        ha="center")
        save(fig, output / "bare_Cu_reference_status.png")


def write_report(path, metadata, records, labels, curves):
    counts = Counter(row["data_status"] for row in records if row.get("data_status"))
    material = Counter(row["material"] for row in metadata if row["sample_id"] in curves)
    early_termination = sum(row["observed_duration_vs_filename"] == "shorter" for row in labels)
    dips = sum(row["nucleation_voltage_V"] != "" for row in labels)
    plateaus = sum(row["plateau_voltage_V"] != "" for row in labels)
    contrast = sum(row["candidate_dip_to_plateau_delta_V"] != "" for row in labels)
    lines = [
        "# Lithiation candidate labels and scientific review", "",
        f"- Master records **{len(metadata)}**. Readable distinct curves **{len(curves)}** "
        f"({', '.join(f'{group} {count}' for group, count in sorted(material.items()))}).",
        f"- Source inventory **{len(records)}** entries, including **{counts['duplicate source copy; already inventoried']}** "
        "duplicate archive copies. Inputs were matched by standardized filename and master SHA-256.",
        f"- CEX exports required **{counts['CEX requires vendor CSV export']}**.",
        f"- Candidate local dips **{dips}**. Candidate plateaus **{plateaus}**. "
        f"Provisional dip-to-plateau differences **{contrast}**.",
        "- **All labels are on hold for manual scientific approval.**",
        "", "## Inputs, units and duration", "",
        "The NiG data came from the standardized NiG archive. The local CuSb copies and prior standardized "
        "CuSb archive were both checked. The inventory records the source for every copy.",
        "The parser reads Record, TestTime, Current, Capacity and Voltage columns. It converts µA and µAh "
        "to mA and mAh when applicable, and converts HH:MM:SS and D-HH:MM:SS to elapsed seconds. "
        "Explicit Rest and CCD blocks are preserved separately. A repeated step-boundary timestamp is retained. "
        "Voltages remain in V at their recorded sign. CCD current is negative for all readable curves. "
        "No export documents cell wiring or establishes the Li/Li+ reference.",
        "", f"**{early_termination} CuSb files** end after roughly 13.2–13.6 hours on CCD although their "
        "original filenames include 20h. Early termination or an incomplete export is possible. "
        "NiG T700 records span approximately 20 h and T900 approximately 50 h. Termination causes were unavailable.",
        "", "## Scientific interpretation", "",
        "Full-range time and capacity plots were reviewed before selecting sample-specific onset and plateau intervals. "
        "The candidate dip is the lowest recorded point in the reviewed local interval, accepted only when negative "
        "and at least 1 mV below both flank medians. Startup spikes and later excursions outside the reviewed "
        "region do not enter the dip search. The 1 mV contrast is a review threshold, not an electrochemical criterion.",
        "A local dip followed by recovery is consistent with lithium nucleation under appropriate cell conditions. "
        "Curve shape alone cannot establish the active phase here. [Pei et al., Nano Letters](https://doi.org/10.1021/acs.nanolett.6b04755).",
        "The CuSb 1hr N001 positive-voltage shoulder is marked as possible Sb-related activity. Its assignment "
        "is tentative, and other positive branches may combine alloying and interphase processes. "
        "[Antimony lithiation and in situ Raman analysis](https://livrepository.liverpool.ac.uk/3008453/1/EA_In%20situ%20Raman%20analysis%20of%20sol-gel%20synthesised%20antimony%20particle_elements.pdf#page=11).",
        "Plateau voltage is the elapsed-time-weighted mean of observed points. Fluctuation is the weighted RMS "
        "residual from a weighted linear fit and slope is in V/h. Interval bounds are the first and last observed "
        "times retained. Times are relative to CCD onset unless labeled test time.",
        "Candidate dip-to-plateau differences use plateau voltage minus dip voltage. They are separate from the "
        "verified nucleation-overpotential field, which remains blank. Apparent plating overpotential also remains "
        "blank pending confirmation of the reference and metallic plating regime, after which it is |plateau voltage|.",
        "", "## Bare-Cu export and identity holds", "",
        *[f"- {row['sample_id']} — {row['original_filename']}" for row in labels
          if row["material"] == "Cu" and row["sample_id"] not in curves],
        "", "Cu_0min_N003 contains ss li in the original filename and remains an unconfirmed material reference. "
        "Export the CEX records with test and step times, current, voltage and capacity, and confirm cell setup, "
        "material and separator from the experimental log. The bare-Cu plot files document unavailable curves.",
        "", "## Manual review", "",
        "Use lithiation_label_review.csv and the marked figures to review the candidate minimum and plateau, "
        "check cell wiring/reference, inspect discontinuities, and resolve test-duration discrepancies. "
        "A target can be uncertain when a descriptive measurement exists, or unavailable when evidence is absent. "
        "Every experimental record is retained, including curves with extreme values. Regression was not run.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = read_csv(args.dataset / "battery_master_metadata_v3.csv")
    records, curves = inventory(args.dataset, args.archive, metadata)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "lithiation_data_inventory.csv", records)
    plots = args.output / "lithiation_plots"
    plots.mkdir(exist_ok=True)
    inspection(curves, plots)
    labels = candidates(metadata, records, curves)
    plot_review(labels, curves, plots)
    write_csv(args.output / "lithiation_labels_candidate.csv", labels)
    review = [dict(row, reviewer_nucleation_decision="", reviewer_plateau_decision="",
                   referee_reference_confirmation="", reviewer_notes="") for row in labels]
    write_csv(args.output / "lithiation_label_review.csv", review)
    write_report(args.output / "lithiation_label_extraction_report.md", metadata, records, labels, curves)


if __name__ == "__main__":
    main()
