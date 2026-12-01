"""Tests for the job helpers: the commit record and the safe JSON write."""
import json
import subprocess

from stormlattice import jobs


def test_git_commit_marks_a_work_tree_with_changes(monkeypatch, tmp_path):
    def fake_git(status):
        """Stands in for subprocess.run: HEAD is abc123, and `git status --porcelain` prints `status`."""
        def run(command, **kwargs):
            assert kwargs["cwd"] == tmp_path                # git runs in the directory it was given
            printed = "abc123\n" if "rev-parse" in command else status
            return subprocess.CompletedProcess(command, 0, stdout=printed)
        return run

    def no_git(command, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(jobs.subprocess, "run", fake_git(""))
    assert jobs.git_commit(tmp_path) == "abc123"
    monkeypatch.setattr(jobs.subprocess, "run", fake_git(" M scripts/build_labels.py\n"))
    assert jobs.git_commit(tmp_path) == "abc123-dirty"
    monkeypatch.setattr(jobs.subprocess, "run", no_git)
    assert jobs.git_commit(tmp_path) == "unknown"


def test_git_commit_outside_a_repo_is_unknown(tmp_path):
    assert jobs.git_commit(tmp_path) == "unknown"           # the real git, in a folder that is no repo


def test_write_json_replaces_the_file_and_leaves_no_part(tmp_path):
    path = tmp_path / "manifest.json"
    jobs.write_json(path, {"days": {}})
    jobs.write_json(path, {"days": {"20220601": {"rows": 3}}})
    assert json.loads(path.read_text()) == {"days": {"20220601": {"rows": 3}}}
    assert list(tmp_path.iterdir()) == [path]


def test_log_test_opening_adds_a_record_and_keeps_the_earlier_ones(tmp_path):
    path = tmp_path / "test_opened.json"
    jobs.log_test_opening(path, "scripts/build_labels.py", ["--split", "test", "--final"], "labels", "abc123")
    jobs.log_test_opening(path, "scripts/evaluate.py", ["--reason", "final"], "final", "abc123-dirty")
    first, second = json.loads(path.read_text())
    assert set(first) == {"utc", "git_commit", "script", "argv", "reason"}
    assert first["script"] == "scripts/build_labels.py" and first["argv"] == ["--split", "test", "--final"]
    assert first["reason"] == "labels" and first["git_commit"] == "abc123" and first["utc"].endswith("Z")
    assert second["script"] == "scripts/evaluate.py" and second["git_commit"] == "abc123-dirty"
    assert list(tmp_path.iterdir()) == [path]
