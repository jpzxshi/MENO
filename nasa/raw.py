"""Convert the two local NASA-CRM source files into HDF5 cases."""

from contextlib import ExitStack
from pathlib import Path

from prepare import CaseStore
import h5py
import numpy as np


def _read_case(source, case_id):
    """Extract one sample's fields from an already open HDF5 source."""
    group = source[case_id]
    case = {
        "coordinates": np.column_stack(
            [group[name][...] for name in ("CoordinateX", "CoordinateY", "CoordinateZ")]
        ),
        "normals": np.column_stack(
            [group[name][...] for name in ("NormalX", "NormalY", "NormalZ")]
        ),
        # Surface area weights are provided by the source.
        "weights": group["Surface"][...],
        "targets": np.column_stack(
            [group[name][...] for name in ("PressureCoefficient", "cfx", "cfy", "cfz")]
        ),
        # Store operating conditions once per case; broadcast them at query time.
        "conditions": np.asarray(
            [group.attrs[name] for name in (
                "Mach", "AlphaMean", "aileronInboard", "aileronOutboard", "elevator", "htp"
            )], np.float64,
        ),
        # Preserve aerodynamic coefficients; these are not MFE moments.
        "coefficients": np.asarray(
            [group.attrs[name] for name in ("c_d", "c_l", "c_my")], np.float64
        ),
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
        raise FileNotFoundError(f"Place the NASA source in the expected directory: {source_dir}")
    source_files = {
        "train": source_dir / "trainingData_NASA-CRM.h5",
        "test": source_dir / "testData_NASA-CRM.h5",
    }
    for source_file in source_files.values():
        if not source_file.is_file():
            raise FileNotFoundError(f"Missing NASA source file: {source_file}")
    # Keep both source files open until all generated cases are written.
    with ExitStack() as stack:
        sources = {split: stack.enter_context(h5py.File(source_file, "r"))
                   for split, source_file in source_files.items()}
        # Preserve the official 105/44 train/test split.
        splits = {}
        for split, expected_count in (("train", 105), ("test", 44)):
            case_ids = sorted(sources[split])
            if len(case_ids) != expected_count:
                raise ValueError(f"NASA {split} cases={len(case_ids)}, expected={expected_count}")
            splits[split] = [f"{split}/{case_id}" for case_id in case_ids]
        cases = ((sample_id, _read_case(source, sample_id.split("/", 1)[1]))
                 for split, source in sources.items() for sample_id in splits[split])
        CaseStore.write(raw_dir, cases, splits)
    return raw_dir

