"""Reproducibility helpers for distributed training."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_snapshot(project_root: Path) -> dict:
    """Hash the executable project sources needed to identify a dirty run."""

    candidates = []
    scripts_root = project_root / "scripts"
    candidates.extend(scripts_root.rglob("*.py"))
    candidates.extend(scripts_root.rglob("*.sh"))
    for relative_root in ("model", "utils/LISA_4C"):
        candidates.extend((project_root / relative_root).rglob("*.py"))
    for filename in ("requirements.txt", "requirements-flair.txt", "zero2.json"):
        candidates.append(project_root / filename)
    files = {}
    combined = hashlib.sha256()
    for path in sorted({path.resolve() for path in candidates if path.is_file()}):
        relative = path.relative_to(project_root.resolve()).as_posix()
        digest = _sha256(path)
        files[relative] = {"sha256": digest, "size_bytes": path.stat().st_size}
        combined.update(relative.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\0")
    return {
        "algorithm": "sha256(path\\0sha256\\0)",
        "combined_sha256": combined.hexdigest(),
        "file_count": len(files),
        "files": files,
    }


def _installed_versions() -> dict[str, str | None]:
    packages = (
        "torch",
        "torchvision",
        "deepspeed",
        "transformers",
        "peft",
        "numpy",
        "opencv-python",
        "Pillow",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _nvidia_smi_inventory() -> list[str] | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def input_artifacts(args, project_root: Path) -> dict:
    """Record checksums for manifests that define an experiment's samples."""

    artifacts = {}
    for argument in ("train_json", "val_json"):
        raw_path = getattr(args, argument, None)
        if not raw_path:
            continue
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = project_root / path
        if path.is_file():
            artifacts[argument] = {
                "path": str(path.resolve()),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
    return artifacts


def seed_everything(seed: int, rank: int = 0, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch with a rank-specific derived seed."""

    process_seed = int(seed) + int(rank)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    return process_seed


def save_run_config(args, path) -> None:
    """Serialize resolved argparse values for an auditable experiment."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    project_root = Path(__file__).resolve().parents[2]

    def git_output(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    git_status = git_output("status", "--porcelain")
    tracked_diff = git_output(
        "diff", "--binary", "HEAD", "--", "scripts", "model", "utils/LISA_4C",
        "requirements.txt", "requirements-flair.txt", "zero2.json",
    )
    payload = dict(vars(args))
    payload["_run_metadata"] = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(sys.argv),
        "hostname": platform.node(),
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": None if git_status is None else bool(git_status),
        "git_status_porcelain": None if git_status is None else git_status.splitlines(),
        "tracked_diff_sha256": (
            None
            if tracked_diff is None
            else hashlib.sha256(tracked_diff.encode("utf-8")).hexdigest()
        ),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "nvidia_smi_inventory": _nvidia_smi_inventory(),
        "package_versions": _installed_versions(),
        "nonsecret_environment": {
            name: os.environ.get(name)
            for name in (
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "OMP_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
                "WORLD_SIZE",
            )
        },
        "source_snapshot": source_snapshot(project_root),
    }
    payload["_input_artifacts"] = input_artifacts(args, project_root)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def save_runtime_summary(log_dir, started_at: float, **metadata) -> None:
    """Persist wall time and peak CUDA allocation for experiment reporting."""

    ended_at = time.time()
    summary = {
        "started_at_utc": datetime.fromtimestamp(
            started_at, tz=timezone.utc
        ).isoformat(),
        "ended_at_utc": datetime.fromtimestamp(
            ended_at, tz=timezone.utc
        ).isoformat(),
        "wall_time_seconds": ended_at - started_at,
        **metadata,
    }
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        summary.update({
            "cuda_device": torch.cuda.get_device_name(device),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        })

    destination = Path(log_dir) / "runtime_summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
