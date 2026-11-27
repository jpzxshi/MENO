"""Convert local AhmedML run folders into independent HDF5 case fields."""

from pathlib import Path
import csv

from prepare import CaseStore
import numpy as np


# Keep geometry channels in a fixed order.
GEOMETRY_FIELDS = (
    "body-length", "body-height", "body-width", "front-arc-diameter",
    "slant-angle-length", "slant-angle-height", "slant-surface-length", "slant-angle-degrees",
)


def _read_case(source, case_id):
    """Read one sample's cell centers, physical fields and geometry conditions."""
    import pyvista as pv

    case_dir = source / f"run_{case_id}"
    mesh = pv.read(case_dir / f"boundary_{case_id}.vtp")
    # Preserve the source mesh orientation when computing cell normals.
    normal_mesh = mesh.compute_normals(
        cell_normals=True, point_normals=False, consistent_normals=False,
        auto_orient_normals=False, inplace=False,
    )
    with (case_dir / f"geo_parameters_{case_id}.csv").open(encoding="utf-8", newline="") as stream:
        parameters = next(csv.DictReader(stream))
    case = {
        # Cell centers align with cell-based targets and area weights.
        "coordinates": np.asarray(mesh.cell_centers(vertex=False).points),
        "normals": np.asarray(normal_mesh.cell_data["Normals"], np.float32),
        "weights": np.load(case_dir / f"boundary_cell_area_{case_id}.npy", allow_pickle=False).reshape(-1),
        "targets": np.column_stack((mesh.cell_data["static(p)_coeffMean"],
                                    mesh.cell_data["wallShearStressMean"])).astype(np.float32),
        # Store geometry once per case; broadcast it only at query time.
        "conditions": np.asarray([float(parameters[name]) for name in GEOMETRY_FIELDS], np.float32),
    }
    return case


def prepare_raw(data_dir):
    """Prepare raw cases from local sources and return the output directory."""
    data_dir = Path(data_dir).resolve()
    raw_dir = data_dir / "raw"
    # Reuse complete raw outputs; never overwrite partial results.
    if raw_dir.exists():
        if (raw_dir / "manifest.json").is_file() and (raw_dir / "cases.h5").is_file():
            return raw_dir
        raise FileExistsError(
            f"Incomplete raw output at {raw_dir}; expected manifest.json and cases.h5. Use a new data directory."
        )
    source_dir = data_dir / "raw_zipped"
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Place the Ahmed source in the expected directory: {source_dir}")
    for case_id in range(1, 501):
        case_dir = source_dir / f"run_{case_id}"
        for name in (f"boundary_{case_id}.vtp", f"boundary_cell_area_{case_id}.npy", f"geo_parameters_{case_id}.csv"):
            source_file = case_dir / name
            if not source_file.is_file():
                raise FileNotFoundError(f"Missing Ahmed source file: {source_file}")
    # Use seed 42 for the 400/50/50 train/validation/test split.
    case_order = np.random.default_rng(42).permutation(np.arange(1, 501))
    splits = {
        "train": [f"{case_id:05d}" for case_id in sorted(case_order[:400])],
        "validation": [f"{case_id:05d}" for case_id in sorted(case_order[400:450])],
        "test": [f"{case_id:05d}" for case_id in sorted(case_order[450:])],
    }
    cases = ((f"{case_id:05d}", _read_case(source_dir, case_id)) for case_id in range(1, 501))
    CaseStore.write(raw_dir, cases, splits)
    return raw_dir

