"""Helpers for the command-line jobs in scripts/: records of which code built a file, written safely."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def git_commit(repo_dir: Path) -> str:
    """The commit the repo in repo_dir is at, or "unknown" if git cannot say.

    Ends in "-dirty" when tracked files have uncommitted changes: the code that ran is then not
    exactly that commit. Untracked files do not count.
    """
    try:
        head, status = (subprocess.run(["git", *command], cwd=repo_dir, capture_output=True,
                                       text=True, check=True).stdout.strip()
                        for command in (["rev-parse", "HEAD"],
                                        ["status", "--porcelain", "--untracked-files=no"]))
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + "-dirty" if status else head


def write_json(path: Path, obj) -> None:
    """Write obj as JSON, as .part first so a crash cannot leave half a file under the real name."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(obj, indent=2) + "\n")
    part.replace(path)
