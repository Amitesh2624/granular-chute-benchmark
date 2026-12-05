"""Read the exported run catalog and benchmark arrays without a simulator."""
from pathlib import Path

import h5py
import pandas as pd

RELEASE = Path(__file__).resolve().parent / "v1"


def catalog(release=RELEASE):
    """Index attempts by immutable run_id. Several attempts can share a run name."""
    return pd.read_csv(Path(release) / "runs.csv").set_index("run_id", verify_integrity=True)


def planar(row, release=RELEASE):
    with h5py.File(Path(release) / row["file"], "r") as handle:
        return {key: value[:] for key, value in handle["planar"].items()}


def chute(row, depth=48, release=RELEASE):
    """Load the observed maps and block fields in the reduced solver's native format."""
    with h5py.File(Path(release) / row["file"], "r") as handle:
        group = handle[f"chute_{depth}"]
        obs = {key: array[:] for key, array in group.items()}
        for key in ("width", "height", "floor"):
            obs[key] = group.attrs[key]
        width, height, floor, tan_theta, gravity, ny, nz = group.attrs["solver_args"]
        obs["solver_args"] = (width, height, floor, tan_theta, gravity, int(ny), int(nz))
        obs["audit"] = {key: value for key, value in group.attrs.items()
                        if key not in ("width", "height", "floor", "solver_args")}
        return obs
