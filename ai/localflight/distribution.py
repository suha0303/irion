"""Stage verified source files and models for the desktop installer."""

import importlib.metadata
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import digest, read_json


def copy_regular(source, destination):
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError(
            f"Only regular application files may be packaged: {source}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source, destination, *, python_only=False):
    for p in sorted(Path(source).rglob("*")):
        if p.is_dir():
            continue
        relative = p.relative_to(source)
        if (
            "__pycache__" in relative.parts
            or p.suffix in {".pyc", ".pth"}
            or relative.parts[0] == "bin"
        ):
            continue
        if python_only and p.suffix != ".py":
            continue
        copy_regular(p, Path(destination) / relative)


def _metadata_directories(root):
    for path in sorted(Path(root).iterdir()):
        if not path.name.endswith((".dist-info", ".egg-info")):
            continue
        if path.is_symlink() or not path.is_dir():
            raise ValueError(
                f"Regular package metadata directory required: {path}"
            )
        metadata = importlib.metadata.Distribution.at(path).metadata
        name = metadata["Name"]
        if not name:
            raise ValueError(f"Package metadata has no Name: {path}")
        yield name.lower().replace("_", "-"), path


def prune_overlay_metadata(site: str | Path, overlay: str | Path) -> None:
    """Remove superseded metadata from a copied application site-packages.

    Only metadata directories for packages present in the UI overlay are
    removed. Package code and unrelated distributions remain in place.

    Args:
        site: Copied application site-packages, which this operation may edit.
        overlay: UI package directory, read without modification.

    Raises:
        ValueError: Metadata is linked, is not a directory, or has no Name.
    """
    overlay_names = {
        name: path.name for name, path in _metadata_directories(overlay)
    }
    for name, path in _metadata_directories(site):
        if name in overlay_names and path.name != overlay_names[name]:
            shutil.rmtree(path)


def ui_source(root):
    """Locate the application sources in a complete checkout."""
    source = Path(root) / "UI"
    if not (source / "backend/arion").is_dir():
        raise ValueError(
            "UI backend sources are missing; use a complete project checkout"
        )
    return source


def stage_flight_models(source: Path, output: Path) -> dict:
    """Stage only the sealed files used during inference and adaptation."""
    from learning.flight_models.models import VARIANTS

    source, output = source.absolute(), output.absolute()
    if not source.is_dir() or source.resolve() != source:
        raise ValueError("Choose a regular model directory")
    if output.exists() or output.is_symlink() or output.is_relative_to(source):
        raise ValueError(
            "Choose a new output outside the source model directory"
        )

    checksum_file = source / "SHA256SUMS"
    if checksum_file.is_symlink():
        raise ValueError("The source checksum list must be a regular file")
    checksums = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        expected, _, name = line.partition("  ")
        if not name or len(expected) != 64 or name in checksums:
            raise ValueError(f"Invalid checksum entry: {line}")
        checksums[name] = expected

    files = {"manifest.json": "SOURCE_MANIFEST.json"}
    for model in VARIANTS:
        for relative in (
            "fit/bundle.json",
            "fit/model.safetensors",
            "calibration/calibration.json",
        ):
            name = f"{model}/{relative}"
            files[name] = name
    for name in files:
        path = source / name
        if (
            not path.is_file()
            or path.resolve() != path
            or digest(path) != checksums.get(name)
        ):
            raise ValueError(f"Missing or changed file: {name}")
    manifest = read_json(source / "manifest.json")
    if (
        manifest.get("schema") != "drone-ai.new19.local-best/1"
        or set(manifest.get("models", {})) != VARIANTS.keys()
    ):
        raise ValueError("Expected the sealed model set")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "payload"
        for name, target in files.items():
            copy_regular(source / name, stage / target)
            if digest(stage / target) != checksums[name]:
                raise ValueError(f"source changed during copy: {name}")
        receipt = {
            "schema": "arion.desktop-models/1",
            "models": sorted(VARIANTS),
            "files": {
                target: checksums[name] for name, target in files.items()
            },
        }
        (stage / "MODEL_CONTENTS.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists() or output.is_symlink():
            raise ValueError("Output appeared during staging")
        stage.rename(output)
    return {"path": str(output), "models": len(VARIANTS), "files": len(files)}
