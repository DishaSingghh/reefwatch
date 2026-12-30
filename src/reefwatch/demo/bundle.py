"""Pack a finished classifier run for the demo app, and find it again when the app starts.

A run folder holds much more than the app needs (last.pt, saved logits, history). The bundle keeps
only what a prediction reads, so it can be uploaded as a small model repository:

- ``summary.json`` and ``calibration.json`` (classes, training counts, config, temperature, tau);
- ``best.pt`` (the selected weights; about 110 MB for ConvNeXt-T);
- for an ensemble, the same for every member under ``members/<run name>/``;
- ``MANIFEST.json``: the source run, the SHA-256 of every file, and a short model checksum that
  the app and its PDF report show, so a report can be traced to the exact weights.

Weights never go into the Git repository (CC BY-NC-SA 4.0 data; size). Host the bundle as a Hugging
Face model repository, or put it in ``models/`` next to the app for a local run.

Run:  python -m reefwatch.demo.bundle --run results/convnext_s_official_seed0 \\
          --out models/reefwatch_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

from reefwatch.models.ensemble import is_ensemble, member_runs, read_summary

RUN_FILES = ("summary.json", "calibration.json")
MEMBER_FILES = ("summary.json", "best.pt")
ROOT = Path(__file__).resolve().parents[3]


def sha256(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def model_checksum(files: dict[str, str]) -> str:
    """12 hex digits over the weight files' hashes (names and order do not matter)."""
    weights = sorted(v for k, v in files.items() if k.endswith(".pt"))
    return hashlib.sha256("".join(weights).encode()).hexdigest()[:12]


def library_versions() -> dict[str, str]:
    """torch and timm versions where the bundle was made: the app should load it with the same."""
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for lib in ("torch", "timm"):
        try:
            out[lib] = version(lib)
        except PackageNotFoundError:
            out[lib] = "not installed"
    return out


def bundle(run: str | Path, out: str | Path) -> dict:
    """Copy what the app needs from ``run`` into the new folder ``out``; returns the manifest."""
    run, out = Path(run), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    if is_ensemble(run):
        summary = read_summary(run)
        names = []
        for m in member_runs(run):
            dest = out / "members" / m.name
            dest.mkdir(parents=True)
            for f in MEMBER_FILES:
                shutil.copy2(m / f, dest / f)
            names.append(f"members/{m.name}")
        summary["members"] = names
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        shutil.copy2(run / "calibration.json", out / "calibration.json")
    else:
        for f in (*RUN_FILES, "best.pt"):
            shutil.copy2(run / f, out / f)
    files = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*"))
             if p.is_file()}  # fmt: skip
    summary = read_summary(out)
    manifest = {"source_run": run.name, "kind": summary.get("kind", "finetune"),
                "model": summary["config"]["model"]["name"], "classes": len(summary["classes"]),
                "created": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                "model_checksum": model_checksum(files), "versions": library_versions(),
                "files": files}  # fmt: skip
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def resolve(cfg) -> Path:
    """The model folder the app should load: ``REEFWATCH_HF_REPO`` / ``model.hf_repo`` (downloaded
    once into the Hugging Face cache), else ``REEFWATCH_MODEL_RUN`` / ``model.run`` (a path,
    relative to the repository)."""
    repo = os.environ.get("REEFWATCH_HF_REPO") or cfg.model.get("hf_repo")
    if repo:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=repo, revision=cfg.model.get("hf_revision"),
                                      allow_patterns=["*.json", "*.pt"]))  # fmt: skip
    path = Path(os.environ.get("REEFWATCH_MODEL_RUN") or cfg.model.run)
    return path if path.is_absolute() else ROOT / path


def manifest(folder: Path) -> dict:
    """The bundle's manifest; for a plain run folder, one computed on the spot."""
    f = Path(folder) / "MANIFEST.json"
    if f.exists():
        return json.loads(f.read_text())
    files = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(Path(folder).rglob("*.pt"))
             if p.name == "best.pt"}  # fmt: skip
    return {"source_run": Path(folder).name, "model_checksum": model_checksum(files),
            "files": files}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="finished run or ensemble folder")
    parser.add_argument("--out", required=True, help="new folder for the bundle")
    args = parser.parse_args(argv)
    m = bundle(args.run, args.out)
    size = sum((Path(args.out) / f).stat().st_size for f in m["files"]) / 1e6
    print(
        f"{args.out}: {len(m['files'])} files, {size:.0f} MB, model checksum {m['model_checksum']}"
    )


if __name__ == "__main__":
    main()
