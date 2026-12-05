"""Render the completed prospective development study."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HYBRID = "Refit axial + tensor stress and viscosity"
TENSOR = "Tensor correction"
REFIT = "Refitted Kim–Kamrin"

def markdown(headings, rows):
    return "\n".join(["| " + " | ".join(headings) + " |",
                      "| " + " | ".join("---" for _ in headings) + " |",
                      *["| " + " | ".join(str(value) for value in row) + " |" for row in rows]])

def number(value):
    return f"{value:.3f}"

def blind():
    scores = pd.read_csv(ROOT / "blind_scores.csv")
    summary = pd.read_csv(ROOT / "blind_summary.csv")
    attempts = pd.read_csv(ROOT / "blind_attempts.csv").groupby("run").tail(1)
    failures = json.loads((ROOT / "blind_failures.json").read_text())
    frozen = json.loads((ROOT / "blind_manifest.json").read_text())
    lines = [
        "## Blind geometry transfer", "",
        f"The ten-model roster was frozen before the six DEM jobs at {frozen['frozen_utc']}.",
        "All runs used the same contact material, periodic drive and slope. The new width–depth pairs"
        " test geometry transfer. The dimensionless transverse RMSE is weighted equally across geometries"
        " and packings within each geometry.", "",
        markdown(("Run", "Attempt", "Scalar stationary", "Transverse stationary"),
                 ((row.run, row.attempt, row.passed, row.map_passed) for row in attempts.itertuples())),
        "",
    ]
    panels = summary[summary.panel == "stationary"] if scores.eligible.all() else summary
    for panel, group in panels.groupby("panel", sort=False):
        lines.extend([f"### {panel.capitalize()}", "", markdown(
            ("Model", "Dimensionless transverse", "Transverse (mm/s)", "Downstream (mm/s)",
             "Converged / scored", "Geometries"),
            ((row.model, f"{row.transverse_dimensionless:.5f}", number(row.transverse_mm_s),
              number(row.downstream_mm_s), f"{row.converged}/{row.runs}", row.geometries)
             for row in group.itertuples())), ""])
    models = [TENSOR, REFIT, HYBRID, "Kim–Kamrin"]
    compare = scores[scores.model.isin(models)]
    converged = compare.groupby("run").apply(lambda rows: rows.converged.all() and rows.eligible.all())
    shared = compare[compare.run.isin(converged[converged].index)]
    if not shared.empty:
        summary_shared = shared.groupby(["model", "geometry"])[
            ["transverse_mm_s", "downstream_mm_s"]].mean().groupby("model").mean()
        lines.extend(["The four main competitors have a shared stationary and converged subset of "
                      f"{shared.run.nunique()} packings across {shared.geometry.nunique()} geometries.", "",
                      markdown(("Model", "Transverse (mm/s)", "Downstream (mm/s)"),
                               ((key, number(row.transverse_mm_s), number(row.downstream_mm_s))
                                for key, row in summary_shared.iterrows())), ""])
    fine_path = ROOT / "blind_refined_scores.csv"
    if fine_path.exists():
        finest = pd.read_csv(fine_path)
        lines.extend(["### Refined wide/shallow comparison", "",
                      "These 64- and 80-depth-cell predictions were frozen before scoring. All versions"
                      " use the original physical scoring mask. The 48-cell scorecard above records the"
                      " initial numerical failures.", "",
                      markdown(("Run", "Depth cells", "Model", "Converged", "Transverse (mm/s)",
                                "Downstream (mm/s)"),
                               ((row.run, row.depth, row.model, row.converged, number(row.transverse_mm_s),
                                 number(row.downstream_mm_s)) for row in finest.itertuples())), ""])
    geometry_scores = scores.groupby(["model", "geometry"]).transverse_mm_s.mean().unstack()
    lines.extend(["### Transverse RMSE by geometry", "", markdown(
        ("Model", *geometry_scores.columns),
        ((key, *(number(value) for value in row)) for key, row in geometry_scores.iterrows())), ""])
    if fine_path.exists():
        wide_runs = set(finest.run)
        metrics = ["transverse_mm_s", "downstream_mm_s"]
        narrow = scores[scores.model.isin(models) & ~scores.run.isin(wide_runs)]
        sensitivity_rows = []
        for depth, wide in finest.groupby("depth"):
            if not (narrow.converged.all() and wide.converged.all()):
                continue
            geometry = scores[scores.run.isin(wide_runs)].geometry.unique()
            mixed = pd.concat([narrow, wide.assign(geometry=geometry[0])])
            aggregate = mixed.groupby(["model", "geometry"])[metrics].mean().groupby("model").mean()
            sensitivity_rows.extend((depth, model, number(row.transverse_mm_s), number(row.downstream_mm_s))
                                    for model, row in aggregate.iterrows())
        if sensitivity_rows:
            lines.extend(["### Aggregate sensitivity using the finer wide-chute grid", "",
                          "The two other geometries use the frozen 48-cell predictions.", "",
                          markdown(("Wide depth cells", "Model", "Transverse (mm/s)", "Downstream (mm/s)"),
                                   sensitivity_rows), ""])
    if failures:
        lines.append("Simulation or scoring failures: " + ", ".join(failures))
    lines.extend(["This is a three-geometry prospective screen. The proposed 72-run multi-slope panel remains pending.", ""])
    return lines

def probe():
    selection = json.loads((ROOT / "probe_amplitude.json").read_text())
    summary = pd.read_csv(ROOT / "probe_summary.csv")
    parents = [json.loads(path.read_text()) for path in sorted(ROOT.glob("probe_seed_*.json"))]
    lines = [
        "## Signed transverse-force pilot", "",
        f"The tuning packing was {selection['tuning_seed']}. The selected amplitude was"
        f" {selection['chosen']:.3f}. Half-amplitude response resolved: {selection['half_resolved']}."
        f" Agreement between amplitudes: {selection['half_agrees']}.", "",
        "The odd velocity signal is half the difference between the signed arms. The even signal is"
        " the mean of the signed arms minus the zero arm. Loop uncertainty is the descriptive standard"
        " error of the eight paired time blocks within each parent.", "",
    ]
    rows = []
    resolved_count = 0
    resolved_signs = 0
    eligible_branches = 0
    for record in parents:
        eligible_branches += sum(arm["passed"] and arm["map_passed"] for arm in record["arms"].values())
        for trial in record["outcomes"]:
            gain = np.asarray(trial["gain"]) * 1e6
            se = np.asarray(trial["block_standard_error"]) * 1e6
            arms = [record["arms"][str(amp)] for amp in (trial["amplitude"], -trial["amplitude"], 0.)]
            stationary = all(arm["passed"] and arm["map_passed"] for arm in arms)
            if record["seed"] != selection["tuning_seed"] and stationary:
                resolved = np.abs(gain) > 2 * se
                predicted = next(score for score in trial["scores"] if score["model"] == "tensor scalar")
                signs = np.sign([predicted["left"], predicted["right"]])
                resolved_count += np.count_nonzero(resolved)
                resolved_signs += np.count_nonzero(resolved & (np.sign(gain) == signs))
            rows.append((record["seed"], "×".join(map(str, record["geometry"])), trial["amplitude"],
                         stationary, number(trial["odd_response_mm_s"]), number(trial["even_response_mm_s"]),
                         f"{gain[0]:.2f} ± {se[0]:.2f}", f"{gain[1]:.2f} ± {se[1]:.2f}",
                         number(record["restart_zero_difference_mm_s"])))
    lines.extend([f"{eligible_branches} of {sum(len(parent['arms']) for parent in parents)} branches passed both stationarity screens."
                  f" On the held parents, {resolved_count} loop responses exceeded two block standard errors."
                  f" The tensor scalar model predicted the sign of {resolved_signs} of those responses.", "",
                  markdown(("Seed", "Geometry", "Amplitude", "All arms stationary", "Odd (mm/s)",
                            "Even (mm/s)", "Left gain (mm²/s)", "Right gain (mm²/s)", "Parent–zero RMSE (mm/s)"),
                           rows), "", markdown(("Seed", "Amplitude", "Response model",
                                                 "RMSE (mm/s per amplitude)", "Symmetric minimum eigenvalue"),
                                                ((row.seed, row.amplitude, row.model,
                                                  number(row.mm_s_per_amplitude), f"{row.symmetric_min:.3g}")
                                                 for row in summary.itertuples())), ""])
    return lines

if __name__ == "__main__":
    sections = ["# Prospective chute study", ""]
    if (ROOT / "probe_summary.csv").exists():
        sections.extend(probe())
    if (ROOT / "blind_summary.csv").exists():
        sections.extend(blind())
    if len(sections) == 2:
        raise SystemExit("No completed study stage has a summary yet.")
    (ROOT / "RESULTS.md").write_text("\n".join(sections) + "\n")
