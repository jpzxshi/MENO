"""Convert local Poisson NPZ sources into HDF5 cases with independent field sizes."""

from contextlib import ExitStack
from pathlib import Path
import json
import shutil
import tempfile
import zipfile

from prepare import CaseStore
import numpy as np


def _is_macos_metadata(name):
    """Ignore Finder and AppleDouble sidecars in local sources."""
    return any(part in ("__MACOSX", ".DS_Store") or part.startswith("._")
               for part in str(name).replace("\\", "/").split("/"))


def _read_case(source, case_id):
    """Extract one sample's fields from an already open NPZ archive."""
    case = {
        "vertex": np.asarray(source[f"vertex_{case_id}"]),
        "line": np.asarray(source[f"line_{case_id}"]),
        "triangle": np.asarray(source[f"triangle_{case_id}"]),
        "k": np.asarray(source[f"k_{case_id}"]),
        "f": np.asarray(source[f"f_{case_id}"]),
        # Boundary values have their own length and source ordering.
        "g": np.asarray(source[f"g_{case_id}"]),
        "coordinates": np.asarray(source[f"points_{case_id}"]),
        "targets": np.asarray(source[f"u_{case_id}"])[:, None],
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
        raise FileNotFoundError(f"Place the Poisson source in the expected directory: {source_dir}")
    # Accept ZIP archives or already extracted sources.
    with tempfile.TemporaryDirectory(prefix=".poisson-source-", dir=data_dir) as temporary:
        extracted_dir = Path(temporary).resolve()
        for archive_file in sorted(source_dir.iterdir()):
            if not archive_file.is_file() or archive_file.suffix.lower() != ".zip":
                continue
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
        manifest_files = [path for root in (extracted_dir, source_dir)
                     for path in root.rglob("data_manifest.json")
                     if not _is_macos_metadata(path.relative_to(root))
                     and json.loads(path.read_text(encoding="utf-8")).get("format") == "mfd-poisson-raw"]
        if len(manifest_files) != 1:
            raise FileNotFoundError(
                f"Expected one Poisson data_manifest.json under {source_dir} or its ZIP files; found {len(manifest_files)}"
            )
        dataset_dir = manifest_files[0].parent
        manifest = json.loads(manifest_files[0].read_text(encoding="utf-8"))
        if manifest["format"] != "mfd-poisson-raw" or manifest["coordinate_domain"] != [0.0, 1.0]:
            raise ValueError("Expected the public Poisson source on [0,1]^2")
        # Preserve the source splits and prefix IDs by geometry.
        splits = {
            split: [f"{block['family']}/{index:05d}"
                    for block in details["families"]
                    for index in range(block["start"], block["stop"])]
            for split, details in manifest["splits"].items()
        }
        # Keep each archive open until all generated cases are written.
        with ExitStack() as stack:
            sources = {}
            for family in ("star", "annular"):
                details = manifest["families"][family]
                source_file = (dataset_dir / details["file"]).resolve()
                if not source_file.is_relative_to(dataset_dir.resolve()):
                    raise ValueError(f"Poisson NPZ must be inside its source directory: {source_file}")
                if not source_file.is_file():
                    raise FileNotFoundError(f"Missing Poisson source file: {source_file}")
                source = stack.enter_context(np.load(source_file, allow_pickle=False))
                case_count = int(source["num"])
                if case_count != details["samples"]:
                    raise ValueError(f"Poisson source case count mismatch: {family}")
                sources[family] = (source, case_count)
            cases = ((f"{family}/{case_id:05d}", _read_case(source, case_id))
                     for family, (source, case_count) in sources.items()
                     for case_id in range(case_count))
            CaseStore.write(raw_dir, cases, splits)
    return raw_dir

