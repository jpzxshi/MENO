"""Shared model scaling statistics and coordinate transforms."""

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import numpy as np
import h5py
import torch
from torch import nn
from torch.utils.data import Dataset


class ModelScaling(nn.Module):
    """Frozen training statistics, owned and moved as part of MENO."""

    STATISTICAL_FIELDS = (
        "input_mean",
        "input_std",
        "function_mean",
        "function_std",
        "target_mean",
        "target_std",
        "coordinate_scale",
    )

    def __init__(
        self,
        input_mean,
        input_std,
        function_mean,
        function_std,
        target_mean,
        target_std,
        coordinate_scale,
    ):
        """Register frozen statistics and coordinate scales as model buffers."""
        super().__init__()
        values = (
            input_mean, input_std, function_mean, function_std,
            target_mean, target_std, coordinate_scale,
        )
        for name, value in zip(self.STATISTICAL_FIELDS, values):
            self.register_buffer(
                name, torch.as_tensor(value, dtype=torch.float32).detach().clone()
            )

    @staticmethod
    def stable_std(value, epsilon=1e-8):
        """Replace near-zero standard deviations with one."""
        value = np.asarray(value, np.float64)
        return np.where(value < epsilon, 1.0, value)

    @staticmethod
    def mean_std(cases):
        """Compute population statistics with equal weight per case and uniform points."""
        cases = iter(cases)
        block = np.asarray(next(cases), np.float64)
        mean = block.mean(axis=0)
        second = np.square(block).mean(axis=0)
        for count, values in enumerate(cases, start=2):
            block = np.asarray(values, np.float64)
            mean += (block.mean(axis=0) - mean) / count
            second += (np.square(block).mean(axis=0) - second) / count
        variance = np.maximum(second - np.square(mean), 0.0)
        return mean, ModelScaling.stable_std(np.sqrt(variance))

    @classmethod
    def fit(cls, cases, transform, features):
        """Fit tokenwise moments and equal-case full-point function/target statistics."""
        moments = np.stack([case["moments"] for case in cases]).astype(np.float64)
        function_mean, function_std = cls.mean_std(
            features(case, slice(None), transform.normalize(case["coordinates"]).astype(np.float32))
            for case in cases
        )
        target_mean, target_std = cls.mean_std(case["targets"] for case in cases)
        return cls(
            moments.mean(axis=0), cls.stable_std(moments.std(axis=0)),
            function_mean, function_std, target_mean, target_std, transform.half_span,
        )

    @classmethod
    def load(cls, filename):
        """Load all seven frozen scaling buffers from HDF5."""
        with h5py.File(filename, "r") as data:
            return cls(
                **{name: np.array(data[name], np.float32) for name in cls.STATISTICAL_FIELDS},
            )

    def save(self, filename):
        """Save all seven buffers as ordinary float32 HDF5 datasets."""
        with h5py.File(filename, "w") as data:
            for name, value in self.named_buffers():
                data.create_dataset(name, data=value.detach().cpu().numpy().astype(np.float32, copy=False))


@dataclass(frozen=True)
class CoordinateTransform:
    """One frozen training-domain transform: xi = (x - center) / half_span."""

    center: np.ndarray
    half_span: np.ndarray

    def normalize(self, coordinates):
        """Map physical coordinates to the fixed reference box."""
        return (np.asarray(coordinates, np.float64) - self.center) / self.half_span

    def metadata(self):
        """Export the frozen affine parameters as serializable metadata."""
        return {
            "center": self.center.tolist(),
            "half_span": self.half_span.tolist(),
        }

    @classmethod
    def fit(cls, raw_minimum, raw_maximum):
        """Fit training bounds with the fixed 1.02 half-span margin."""
        minimum, maximum = (
            np.asarray(raw_minimum, np.float64),
            np.asarray(raw_maximum, np.float64),
        )
        half_span = 0.5 * (maximum - minimum) * 1.02
        if np.any(half_span <= 0):
            raise ValueError("Training coordinate bounds must span every axis")
        return cls(0.5 * (minimum + maximum), half_span)

    @classmethod
    def from_metadata(cls, stored):
        """Restore the frozen transform directly from its saved parameters."""
        return cls(
            **{name: np.asarray(stored[name], np.float64) for name in ("center", "half_span")}
        )

    @classmethod
    def fit_cases(cls, cases):
        """Fit the complete training-coordinate union without equal-size assumptions."""
        cases = iter(cases)
        coordinates = next(cases)["coordinates"]
        minimum, maximum = coordinates.min(axis=0), coordinates.max(axis=0)
        for case in cases:
            minimum = np.minimum(minimum, case["coordinates"].min(axis=0))
            maximum = np.maximum(maximum, case["coordinates"].max(axis=0))
        return cls.fit(minimum, maximum)


class CaseStore:
    """Read/write physical samples and load their arrays into CPU RAM.

    A case is one physical sample, such as one CFD simulation, represented by
    a dictionary of NumPy arrays: coordinates, targets and dataset-specific
    fields. Raw fields and MFE moments are stored in separate HDF5 files;
    load_records() combines the required fields into RAM case dictionaries.

    QueryDataset holds these dictionaries in self.cases by reference, without
    copying their arrays, and samples query points in __getitem__(). HDF5 files
    are closed after loading. CaseStore handles data I/O; QueryDataset keeps
    the resident training and evaluation data.
    """

    @staticmethod
    def write(directory, cases, splits):
        """Write variable-size cases into one HDF5 file and a small index."""
        directory = Path(directory).resolve()
        if directory.exists():
            raise FileExistsError(f"Use an empty output directory: {directory}")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as temporary:
            temporary = Path(temporary)
            entries = []
            with h5py.File(temporary / "cases.h5", "w") as handle:
                for case_id, fields in cases:
                    group = handle.create_group(f"cases/{case_id}")
                    for name, value in fields.items():
                        value = np.asarray(value)
                        group.create_dataset(name, data=value, chunks=True if value.nbytes > 1024**2 else None)
                    entries.append({"id": str(case_id), "file": "cases.h5"})
            index = {"format": "meno-hdf5-v1", "cases": entries, "splits": splits}
            (temporary / "manifest.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
            temporary.replace(directory)
        return directory

    @staticmethod
    def read_index(directory):
        """Read case locations and split membership without loading array data."""
        return json.loads((Path(directory) / "manifest.json").read_text(encoding="utf-8"))

    @staticmethod
    def read_case(filename, case_id, fields=None):
        """Read one case and close its HDF5 file before returning NumPy arrays."""
        with h5py.File(filename, "r") as handle:
            group = handle[f"cases/{case_id}"]
            return {name: group[name][...] for name in (group.keys() if fields is None else fields)}

    def __init__(self, directory, fields=None, case_ids=None):
        """Load requested complete fields once; no HDF5 handles survive initialization."""
        self.directory = Path(directory)
        self.index = self.read_index(directory)
        self.splits = self.index["splits"]
        selected = set(case_ids) if case_ids is not None else None
        self.cases = {}
        by_file = {}
        for entry in self.index["cases"]:
            if selected is None or entry["id"] in selected:
                by_file.setdefault(entry["file"], []).append(entry["id"])
        for filename, ids in by_file.items():
            with h5py.File(self.directory / filename, "r") as handle:
                for case_id in ids:
                    group = handle[f"cases/{case_id}"]
                    self.cases[case_id] = {
                        name: group[name][...] for name in (group.keys() if fields is None else fields)
                    }

    @classmethod
    def load_records(cls, data_dir, fields=None):
        """Load all training/evaluation fields and moments into shared RAM records."""
        data_dir = Path(data_dir)
        moments = cls(data_dir / "moment", fields=("moments",))
        raw = cls(data_dir / "raw", fields=fields, case_ids=moments.cases)
        records = {
            case_id: {**case, "moments": moments.cases[case_id]["moments"]}
            for case_id, case in raw.cases.items()
        }
        return records, moments.splits


class QueryDataset(Dataset):
    """Sample fixed-count queries from variable-size case arrays already in CPU RAM."""

    def __init__(self, cases, transform, features, query_count, seed=42):
        """Keep shared case references and a dataset-specific feature recipe."""
        self.cases, self.transform, self.features = cases, transform, features
        self.query_count, self.seed, self.epoch = query_count, seed, 0

    def __len__(self):
        """Return the number of physical cases in this split view."""
        return len(self.cases)

    def set_epoch(self, epoch):
        """Select the deterministic sampling stream for this training epoch."""
        self.epoch = epoch

    def __getitem__(self, index):
        """Read no files: select RAM points, build local features and return CPU tensors."""
        from train import query_selection

        case = self.cases[index]
        selection = query_selection(len(case["coordinates"]), self.query_count, seed=self.seed, epoch=self.epoch, sample_index=index)
        coordinates = self.transform.normalize(case["coordinates"][selection]).astype(np.float32)
        arrays = {
            "moments": case["moments"], "coordinates": coordinates,
            "functions": self.features(case, selection, coordinates), "targets": case["targets"][selection],
        }
        return {name: torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)) for name, value in arrays.items()}
