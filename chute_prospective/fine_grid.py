"""Freeze a label-free refinement check for the OOD geometry with failed solves."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from run import (CONFIG, OUTPUT, REFIT, TENSOR, HYBRID, calibration, cb, dem,
                 geometry_args, hash_file, observe, read_cases, read_lock, research, write_json)

MODELS = ("Kim–Kamrin", REFIT, TENSOR, HYBRID)
DEPTHS = (64, 80)
MANIFEST = OUTPUT / "fine_grid_manifest.json"


def freeze(cases):
    if MANIFEST.exists():
        return
    closures, _ = calibration()
    files = {}
    for case in cases:
        width, height, floor, slope, gravity, ny, nz = geometry_args(case, closures.packing)
        arrays = {}
        for depth in DEPTHS:
            lateral = 4 * round(ny * depth / (4 * nz))
            args = width, height, floor, slope, gravity, lateral, depth
            flows = {name: cb.solve_chute(name, closures, *args) for name in MODELS[:-1]}
            flows[HYBRID] = next(flow for stress, eta, flow in research.crossed_chute_flows(flows[REFIT], closures)
                                 if stress == eta == TENSOR)
            arrays[f"y_{depth}"], arrays[f"z_{depth}"] = flows[REFIT]["y"], flows[REFIT]["z"]
            arrays[f"velocity_{depth}"] = np.stack([flows[model]["velocity"] for model in MODELS])
            arrays[f"residual_{depth}"] = np.array([flows[model]["momentum_residual"] for model in MODELS])
            print(case["run"], lateral, depth, dict(zip(MODELS, arrays[f"residual_{depth}"])), flush=True)
        path = OUTPUT / "predictions" / (case["run"] + "_refined.npz")
        np.savez_compressed(path, models=MODELS, depths=DEPTHS, **arrays)
        files[path.name] = hash_file(path)
    from datetime import datetime, timezone
    write_json(MANIFEST, dict(frozen_utc=datetime.now(timezone.utc).isoformat(), files=files,
                             reason="48-depth axial nonconvergence before scoring",
                             source_sha256=hash_file(Path(__file__))))


def score(cases, packing):
    manifest = __import__("json").loads(MANIFEST.read_text())
    attempts = pd.read_csv(OUTPUT / "blind_attempts.csv")
    rows = []
    for case in cases:
        run = case["run"]
        last = attempts[attempts.run == run].iloc[-1]
        label = run + "_extension" if last.attempt == 2 else run
        folder, = dem.DEM_ROOT.glob(label + "-*")
        obs = observe(case, {"dumps": str((folder / "output-dem-*.txt.gz").relative_to(dem.ROOT))}, packing)
        points = np.stack(np.meshgrid(obs["y"], obs["z"], indexing="ij"), axis=-1)[obs["mask"]]
        archive = OUTPUT / "predictions" / (run + "_refined.npz")
        if hash_file(archive) != manifest["files"][archive.name]:
            raise RuntimeError(f"Refined prediction changed: {archive.name}")
        with np.load(archive) as d:
            for depth in DEPTHS:
                for i, model in enumerate(MODELS):
                    interp = RegularGridInterpolator((d[f"y_{depth}"], d[f"z_{depth}"]),
                                                     d[f"velocity_{depth}"][i])
                    error = interp(points) - obs["velocity"][obs["mask"]]
                    residual = d[f"residual_{depth}"][i]
                    rows.append(dict(run=run, model=model, depth=depth, residual=residual,
                                     converged=residual < 0.003,
                                     transverse_mm_s=1000 * cb.vector_rms(error[:, 1:]),
                                     downstream_mm_s=1000 * np.sqrt(np.mean(error[:, 0]**2))))
    pd.DataFrame(rows).to_csv(OUTPUT / "blind_refined_scores.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    stage = cli.parse_args().stage
    cases = read_cases(CONFIG["blind"], "blind_", CONFIG["blind_steps"])
    lock = read_lock(cases)
    widest = max(case["packing_cells"][1] for case in cases)
    cases = [case for case in cases if case["packing_cells"][1] == widest]
    if stage == "freeze":
        freeze(cases)
    else:
        score(cases, lock["packing"])
