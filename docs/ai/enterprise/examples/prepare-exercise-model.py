"""Create a nine-model exercise input from verified release model files."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from learning.flight_models.models import VARIANTS, make_model
from safetensors.torch import save_file


MODEL = "inflight-lstm-32x2"
FILES = ("fit/bundle.json", "fit/model.safetensors", "calibration/calibration.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(source, output):
    source, output = source.resolve(strict=True), output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new directory outside the original model input")
    checksums = dict(
        (name, expected)
        for expected, name in (row.split("  ", 1) for row in (source / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    )
    manifest_path = source / "manifest.json"
    if digest(manifest_path) != checksums.get("manifest.json"):
        raise ValueError("Original manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_ids = set(manifest["models"])
    if MODEL not in VARIANTS or model_ids != VARIANTS.keys() - {MODEL} or len(model_ids) != 8:
        raise ValueError("Apply the model-addition patch and supply the original eight-model bundle")
    entries = [f"{model}/{relative}" for model in sorted(model_ids) for relative in FILES]
    for name in entries:
        original = source / name
        if not original.is_file() or original.resolve() != original or digest(original) != checksums.get(name):
            raise ValueError(f"Missing or changed original model file: {name}")
    output.mkdir(parents=True, exist_ok=False)
    for name in entries:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
        if digest(target) != checksums[name]:
            raise ValueError(f"Model source changed during copy: {name}")
    fit = output / MODEL / "fit"
    fit.mkdir(parents=True)
    calibration = output / MODEL / "calibration"
    calibration.mkdir()
    torch.manual_seed(0)
    weights = fit / "model.safetensors"
    save_file(make_model(MODEL).state_dict(), str(weights))
    bundle_path = fit / "bundle.json"
    write_json(bundle_path, {
        "schema": "drone-ai.new19.bundle/1",
        "variant": MODEL,
        "model_sha256": digest(weights),
        "exercise_only": True,
        "scaler": {"mean": [0.0] * 19, "scale": [1.0] * 19, "delta_mean": [0.0] * 4, "delta_scale": [1.0] * 4},
    })
    write_json(calibration / "calibration.json", {
        "schema": "drone-ai.new19.calibration/1",
        "bundle_sha256": digest(bundle_path),
        "exercise_only": True,
        "parameters": {
            "center": [0.0] * 3,
            "precision": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "voltage_scale": 1.0,
            "selected": {"threshold": [10.0, 10.0]},
        },
    })
    manifest["models"][MODEL] = {"exercise_only": True}
    manifest["exercise_only"] = True
    write_json(output / "manifest.json", manifest)
    paths = ["manifest.json", *entries, *(f"{MODEL}/{relative}" for relative in FILES)]
    (output / "SHA256SUMS").write_text(
        "".join(f"{digest(output / name)}  {name}\n" for name in sorted(paths)), encoding="utf-8"
    )
    print(f"Created exercise-only model input: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.output)
