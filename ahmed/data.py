"""Ahmed surface features and split policy over shared HDF5 and CPU RAM tools."""


import json
from pathlib import Path

from prepare import CaseStore, CoordinateTransform, ModelScaling, QueryDataset
from mfe import MFE
from ahmed.raw import prepare_raw
import numpy as np


def build_local_features(case, selection, coordinates):
    """Build three normal channels and eight constant geometry parameters."""
    # Broadcast per-case conditions only when constructing query features.
    conditions = np.broadcast_to(case["conditions"], (len(coordinates), len(case["conditions"])))
    return np.concatenate((case["normals"][selection], conditions), axis=-1).astype(np.float32)


def prepare_data(data_dir, mode=16, workers=4):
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
        raw_data = CaseStore(data_dir / "raw", fields=("coordinates",))
        # Fit one transform to training bounds and expand each half-span by 2%.
        transform = CoordinateTransform.fit_cases([raw_data.cases[key] for key in raw_data.splits["train"]])
        del raw_data
        # Use the shared surface recipe with the raw area weights.
        MFE.build(data_dir, mode, transform, MFE.surface, workers=workers)
    records, splits = CaseStore.load_records(
        data_dir, fields=("coordinates", "targets", "normals", "conditions")
    )
    train_cases = [records[key] for key in splits["train"]]
    features = build_local_features
    # Local/target statistics use all training points, with equal weight per case.
    scaling = ModelScaling.fit(train_cases, transform, features)
    # Keep normal components unchanged by statistical normalization.
    scaling.function_mean[:3].zero_()
    scaling.function_std[:3].fill_(1)
    scaling.save(scaling_file)
    return data_dir


def load_data(data_dir, mode=16, seed=42, query_count=16384, validation_query_count=16384):
    """Load required arrays into CPU RAM and construct shared Dataset views."""
    data_dir = prepare_data(data_dir, mode, workers=4)
    metadata = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    transform = CoordinateTransform.from_metadata(metadata["coordinate_transform"])
    # Cache only query fields and moments; dataset views share these RAM arrays.
    records, splits = CaseStore.load_records(
        data_dir, fields=("coordinates", "targets", "normals", "conditions")
    )
    features = build_local_features

    def make_dataset(case_ids, query_count):
        """Create a shared RAM view; query_count=None selects all points."""
        cases = [records[case_id] for case_id in case_ids]
        return QueryDataset(cases, transform, features, query_count, seed)

    training = make_dataset(splits["train"], query_count)
    testing = make_dataset(splits["test"], None)
    # Validation keeps epoch=0 for fixed queries; test uses all points.
    selection = make_dataset(splits["validation"], validation_query_count)
    condition_channels = len(records[splits["train"][0]]["conditions"])
    return {
        "scaling": ModelScaling.load(data_dir / "moment/scaling.h5"),
        "train": training,
        "selection": selection,
        "test": testing,
        "model": {
            "input_channels": 4 + condition_channels,
            "output_channels": 4,
            "dimension": 3,
            "function_channels": 3 + condition_channels,
        },
        "metadata": {
            "data_dir": str(data_dir), "mode": mode, "seed": seed,
            "query_count": query_count, "selection_split": "validation",
            "validation_query_count": validation_query_count,
            "coordinate_transform": transform.metadata(),
        },
    }
