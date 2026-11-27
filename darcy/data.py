"""Darcy quadrature, feature mapping and fixed experiment split policy."""


import json
from pathlib import Path

from prepare import CaseStore, CoordinateTransform, ModelScaling, QueryDataset
from mfe import MFE
from darcy.raw import prepare_raw
import numpy as np


def encode_moments(case, mode, transform):
    """Encode domain and permeability channels by triangle quadrature."""
    values = np.column_stack((np.ones(len(case["k"])), case["k"]))
    # Build three-point triangle quadrature; these arrays are temporary.
    points, weights, values = MFE.triangles(case["coordinates"], case["triangle"], values)
    return MFE.encode(points, weights, values, mode, transform)


def build_local_features(case, selection, coordinates):
    """Build the single permeability channel at selected query points."""
    return case["k"][selection, None]


def prepare_data(data_dir, mode=32, workers=4):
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
        # Fixed prior: center=(0, 0), half_span=(2, 2), so xi=x/2.
        transform = CoordinateTransform(np.zeros(2, np.float64), np.full(2, 2., np.float64))
        MFE.build(data_dir, mode, transform, encode_moments, workers=workers)
    records, splits = CaseStore.load_records(data_dir, fields=("coordinates", "targets", "k"))
    train_cases = [records[key] for key in splits["train"]]
    features = build_local_features
    # Local/target statistics use all training points, with equal weight per case.
    scaling = ModelScaling.fit(train_cases, transform, features)
    scaling.save(scaling_file)
    return data_dir


def load_data(data_dir, mode=32, seed=42, query_count=2500):
    """Load required arrays into CPU RAM and construct shared Dataset views."""
    data_dir = prepare_data(data_dir, mode, workers=4)
    metadata = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    transform = CoordinateTransform.from_metadata(metadata["coordinate_transform"])
    # Cache only query fields and moments; dataset views share these RAM arrays.
    records, splits = CaseStore.load_records(
        data_dir, fields=("coordinates", "targets", "k")
    )
    features = build_local_features

    def make_dataset(case_ids, query_count):
        """Create a shared RAM view; query_count=None selects all points."""
        cases = [records[case_id] for case_id in case_ids]
        return QueryDataset(cases, transform, features, query_count, seed)

    def make_evaluation_sets(split):
        """Expose the fine and coarse subsets for full-case evaluation."""
        # Keep fine/coarse results separate for grouped selection and testing.
        return {
            resolution: make_dataset(
                [case_id for case_id in splits[split] if case_id.startswith(resolution + "/")], None
            )
            for resolution in ("fine", "coarse")
        }

    training = make_dataset(splits["train"], query_count)
    testing = make_evaluation_sets("test")
    selection = make_evaluation_sets("selection")
    return {
        "scaling": ModelScaling.load(data_dir / "moment/scaling.h5"),
        "train": training,
        "selection": selection,
        "test": testing,
        "model": {
            "input_channels": 2,
            "output_channels": 1,
            "dimension": 2,
            "function_channels": 1,
        },
        "metadata": {
            "data_dir": str(data_dir), "mode": mode, "seed": seed,
            "query_count": query_count, "selection_split": "selection",
            "coordinate_transform": transform.metadata(),
        },
    }
