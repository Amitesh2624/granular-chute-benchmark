"""Check the HDF5 release and optionally compare every particle value to its source dump."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np


def check(row, release, cache):
    path = release / row["file"]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != row["sha256"]:
        raise ValueError(f"{path}: file checksum mismatch")
    count, frames = int(row["atoms"]), int(row["frames"])
    with h5py.File(path) as h:
        p = h["particles"]
        if h.attrs["run_id"] != row["run_id"] or p["velocity"].shape != (frames, count, 3):
            raise ValueError(f"{path}: catalog and particle arrays disagree")
        expected = np.arange(int(row["first_step"]), int(row["last_step"]) + 1, int(row["step_interval"]))
        np.testing.assert_array_equal(p["step"][:], expected)
        if "planar" in h:
            fields = h["planar"]
            n = fields["steps"].shape[0]
            np.testing.assert_array_equal(fields["steps"][:].ravel(), expected[1:1+n*10])
            if fields["stress"].shape != (n, 96, 6) or not np.isfinite(fields["pressure"][:]).all():
                raise ValueError(f"{path}: invalid planar fields")
        for key in ("chute_48", "chute_32"):
            if key in h:
                g = h[key]
                mask = g["mask"][:]
                if g["block_counts"][:].sum() != frames-1 or not mask.any():
                    raise ValueError(f"{path}: invalid chute blocks or mask")
                if not np.isfinite(g["velocity"][:][mask]).all():
                    raise ValueError(f"{path}: nonfinite measured velocity")
        if cache is not None:
            folder = cache / row["run_id"]
            paths = sorted(folder.glob("output-dem-*.txt.gz"))
            static = [p[name][:] for name in ("id", "type", "diameter", "mass")]
            if len(paths) != frames:
                raise ValueError(f"{folder}: different number of frames")
            hashes = p["source_sha256"][:]
            for i, source in enumerate(paths):
                raw = source.read_bytes()
                if hashlib.sha256(raw).hexdigest().encode() != hashes[i]:
                    raise ValueError(f"{source}: source checksum mismatch")
                stream = BytesIO(gzip.decompress(raw))
                head = [stream.readline().split() for _ in range(9)]
                if int(head[1][0]) != expected[i] or int(head[3][0]) != count:
                    raise ValueError(f"{source}: header mismatch")
                np.testing.assert_array_equal(p["box_bounds"][i], np.array(head[5:8], dtype=float))
                values = np.loadtxt(stream)
                values = values[np.argsort(values[:, head[8][2:].index(b"id")])]
                reconstructed = np.column_stack([*static[:2], p["position"][i], p["velocity"][i],
                                                 *static[2:], p["pair_virial"][i]])
                np.testing.assert_array_equal(reconstructed, values, err_msg=str(source))
    return frames, frames * count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parent / "v1")
    parser.add_argument("--cache", type=Path, help="also compare all values with this dem_generated directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with (args.release / "runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["run_id"] for r in rows}
    if not ids or len(ids) != len(rows) or ids != {p.stem for p in (args.release / "runs").glob("*.h5")}:
        raise ValueError("Run IDs differ between the catalog and release files")
    if args.cache and ids != {p.name for p in args.cache.iterdir() if p.is_dir() and not p.name.startswith(".")}:
        raise ValueError("Run IDs differ between the catalog and source cache")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(check, rows, [args.release]*len(rows), [args.cache]*len(rows)))
    frames, records = map(sum, zip(*results))
    print(f"Verified {len(rows)} runs, {frames:,} snapshots and {records:,} particle records.")


if __name__ == "__main__":
    main()
