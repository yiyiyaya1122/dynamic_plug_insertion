"""Record where a run came from."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repository_version(root: Path) -> dict:
    def capture(args):
        return subprocess.check_output(args, cwd=root, text=True).strip()

    return {
        "git_commit": capture(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(capture(["git", "status", "--porcelain"])),
    }
