"""Convert local Darcy sources to HDF5 cases without downloading data."""

from pathlib import Path
import shutil
import tempfile
import zipfile

from prepare import CaseStore
import numpy as np

RESOLUTION_SUBSETS = {"fine": "smooth_small_scale", "coarse": "smooth_large_scale"}
# Preserve the fixed source index ranges for each subset.
SPLIT_RANGES = {"train": (0, 500), "selection": (1600, 1700), "test": (1800, 2000)}


def _is_macos_metadata(name):
    """Ignore Finder and AppleDouble files in the official archive."""
    return any(part in ("__MACOSX", ".DS_Store") or part.startswith("._")
               for part in str(name).replace("\\", "/").split("/"))


def _read_case(source, case_id):
    """Read one sample's node, triangle and physical field arrays."""
    source_file = source / f"nodes_{case_id:05d}.npy"
    coordinates = np.load(source_file, allow_pickle=False)
    elements = np.load(source / f"elements_{case_id:05d}.npy", allow_pickle=False)
    features = np.load(source / f"features_{case_id:05d}.npy", allow_pickle=False)
    # The source stores a triangle marker before the three node indices.
    if not np.all(elements[:, 0] == 2):
        raise ValueError(f"Expected a two-dimensional triangular mesh: {source_file}")
    case = {
        "coordinates": coordinates,
        "triangle": elements[:, 1:4].astype(np.int64, copy=False),
        "k": features[:, 0],
        "targets": features[:, 1:2],
    }
    return case


def prepare_raw(data_dir):
    """Prepare raw cases from local sources and return the output directory."""
    data_dir = Path(data_dir)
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
        raise FileNotFoundError(f"Place the Darcy source in the expected directory: {source_dir}")
    with tempfile.TemporaryDirectory(prefix=".darcy-source-", dir=data_dir) as temporary:
        extracted_dir = Path(temporary).resolve()
        for archive_file in sorted(source_dir.glob("*.zip")):
            with zipfile.ZipFile(archive_file) as archive:
                for member in archive.infolist():
                    target_file = (extracted_dir / member.filename).resolve()
                    if not target_file.is_relative_to(extracted_dir):
                        raise ValueError(f"ZIP member escapes the extraction directory: {member.filename}")
                    if member.is_dir() or _is_macos_metadata(member.filename):
                        continue
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source_stream, target_file.open("xb") as target_stream:
                        shutil.copyfileobj(source_stream, target_stream)
        # Locate one source directory per subset, from ZIPs or extracted files.
        source_dirs = {}
        for resolution, name in RESOLUTION_SUBSETS.items():
            matches = [path for root in (extracted_dir, source_dir) for path in root.rglob(name)
                       if path.is_dir() and not _is_macos_metadata(path.relative_to(root))]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected exactly one {name} under {source_dir}; found {len(matches)}")
            source_dirs[resolution] = matches[0]
        splits = {
            split: [f"{resolution}/{index:05d}" for resolution in RESOLUTION_SUBSETS
                    for index in range(start, stop)]
            for split, (start, stop) in SPLIT_RANGES.items()
        }
        # Keep only IDs and paths here; load arrays when the writer requests a case.
        case_sources = []
        for resolution, source in source_dirs.items():
            source_files = sorted(source.glob("nodes_*.npy"))
            if not source_files:
                raise FileNotFoundError(f"Expected nodes_*.npy files in {source}")
            for source_file in source_files:
                case_id = int(source_file.stem.split("_")[-1])
                for field in ("nodes", "elements", "features"):
                    required_file = source / f"{field}_{case_id:05d}.npy"
                    if not required_file.is_file():
                        raise FileNotFoundError(f"Missing Darcy source file: {required_file}")
                case_sources.append((f"{resolution}/{case_id:05d}", source, case_id))
        sample_ids = {sample_id for sample_id, _, _ in case_sources}
        for split, split_ids in splits.items():
            missing = set(split_ids) - sample_ids
            if missing:
                raise FileNotFoundError(f"Missing Darcy {split} sample {min(missing)} under {source_dir}")
        cases = ((sample_id, _read_case(source, case_id))
                 for sample_id, source, case_id in case_sources)
        CaseStore.write(raw_dir, cases, splits)
    return raw_dir

