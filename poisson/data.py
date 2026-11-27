"""Poisson quadrature, Local fields and split policy over shared HDF5/RAM data."""


from functools import partial
import json
from pathlib import Path

from prepare import CaseStore, CoordinateTransform, ModelScaling, QueryDataset
from mfe import MFE
from poisson.raw import prepare_raw
import numpy as np


def encode_moments(case, mode, transform):
    """Encode three domain channels and the independent boundary channel."""
    # Domain: three-point triangle quadrature for [1, k, f].
    nodal_values = np.column_stack((np.ones(len(case["coordinates"])), case["k"], case["f"]))
    points, weights, values = MFE.triangles(case["coordinates"], case["triangle"], nodal_values)
    domain = MFE.encode(points, weights, values, mode, transform)
    # Boundary: five-point line quadrature; g follows the source edge ordering.
    endpoints = np.stack((case["g"], np.roll(case["g"], -1)), axis=1)[..., None]
    points, weights, values = MFE.lines(case["coordinates"], case["line"], endpoints)
    boundary = MFE.encode(points, weights, values, mode, transform)
    return np.concatenate((domain, boundary), axis=1)


def build_local_features(case, selection, coordinates, *, mode):
    """Build f, k and the MFE boundary reconstruction on selected query points."""
    # Decode the boundary channel at already normalized query coordinates.
    boundary = MFE.decode(coordinates, case["moments"][:, 3:4], mode)
    return np.column_stack((case["f"][selection], case["k"][selection], boundary[:, 0]))


def prepare_data(data_dir, mode=12, workers=4):
    """Prepare raw cases, MFE moments and train-only scaling."""
    data_dir = Path(data_dir).resolve()
    metadata_file = data_dir / "manifest.json"
    scaling_file = data_dir / "moment/scaling.h5"
    # Reuse complete artifacts or restore the saved transform to fit missing scaling.
    if metadata_file.is_file():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata["mode"] != mode:
            raise ValueError("Prepared MFE mode differs; use a separate data directory")
        if scaling_file.is_file():
            return data_dir
        transform = CoordinateTransform.from_metadata(metadata["coordinate_transform"])
    else:
        prepare_raw(data_dir)
        # Fixed prior: [0, 1]^2 maps to [-1, 1]^2.
        transform = CoordinateTransform(np.full(2, 0.5), np.full(2, 0.5))
        MFE.build(data_dir, mode, transform, encode_moments, workers=workers)
    records, splits = CaseStore.load_records(data_dir, fields=("coordinates", "targets", "f", "k"))
    train_cases = [records[key] for key in splits["train"]]
    features = partial(build_local_features, mode=mode)
    # Local/target statistics use all training points, with equal weight per case.
    scaling = ModelScaling.fit(train_cases, transform, features)
    scaling.save(scaling_file)
    return data_dir


def load_data(data_dir, mode=12, seed=42, query_count=10000):
    """Load required arrays into CPU RAM and construct shared Dataset views."""
    data_dir = prepare_data(data_dir, mode, workers=4)
    metadata = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    transform = CoordinateTransform.from_metadata(metadata["coordinate_transform"])
    # Cache only query fields and moments; dataset views share these RAM arrays.
    records, splits = CaseStore.load_records(
        data_dir, fields=("coordinates", "targets", "f", "k")
    )
    features = partial(build_local_features, mode=mode)

    def make_dataset(case_ids, query_count):
        """Create a shared RAM view; query_count=None selects all points."""
        cases = [records[case_id] for case_id in case_ids]
        return QueryDataset(cases, transform, features, query_count, seed)

    training = make_dataset(splits["train"], query_count)
    testing = make_dataset(splits["test"], None)
    # Evaluate the final epoch without a selection split.
    selection = None
    return {
        "scaling": ModelScaling.load(data_dir / "moment/scaling.h5"),
        "train": training,
        "selection": selection,
        "test": testing,
        "model": {
            "input_channels": 4,
            "output_channels": 1,
            "dimension": 2,
            "function_channels": 3,
        },
        "metadata": {
            "data_dir": str(data_dir), "mode": mode, "seed": seed,
            "query_count": query_count, "selection_split": "none",
            "coordinate_transform": transform.metadata(),
        },
    }
