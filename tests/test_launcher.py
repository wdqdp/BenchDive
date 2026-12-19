from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mybench.__main__ import dataset_root, native, parser


def test_cargo_mass_trials_select_separate_data_and_replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli = parser()
    trial = cli.parse_args(["collect", "--mass-g", "800"])
    root = Path(dataset_root(trial))
    assert root == Path("data/demos-v3-800g")
    assert trial.mass_g == 800
    sample = root / "audit/train/A/trial.json"
    sample.parent.mkdir(parents=True)
    sample.write_text('{"schema":"mybench.shelf.v3","cargo_mass_g":800}')
    replay = cli.parse_args(["evaluate", "--output", str(root)])
    assert dataset_root(replay) == str(root)
    assert replay.mass_g == 800
    with pytest.raises(ValueError, match="800 g"):
        dataset_root(cli.parse_args(["collect", "--output", str(root), "--mass-g", "85"]))
    with pytest.raises(ValueError, match="positive"):
        dataset_root(cli.parse_args(["collect", "--mass-g", "0"]))
    old = Path("data/demos-v2/audit/train/A/old.json")
    old.parent.mkdir(parents=True)
    old.write_text('{"schema":"mybench.shelf.v2"}')
    baseline = cli.parse_args(["collect"])
    assert dataset_root(baseline) == "data/demos-v3-600g"
    assert baseline.mass_g == 600
    with pytest.raises(ValueError, match="85 g"):
        dataset_root(cli.parse_args(["collect", "--output", "data/demos-v2", "--mass-g", "800"]))
    with pytest.raises(ValueError, match="v2"):
        dataset_root(cli.parse_args(["collect", "--output", "data/demos-v2"]))
    assert dataset_root(cli.parse_args(["collect", "--task", "train104"])) == "data/shelf104"
    with pytest.raises(ValueError, match="600 g"):
        dataset_root(cli.parse_args(["collect", "--task", "train104", "--mass-g", "85"]))


def test_legacy_c_is_only_readable_in_an_explicit_archive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MYBENCH_ARCHIVE_V1", "0")
    archive = Path("data/demos/audit/train/C")
    archive.mkdir(parents=True)
    (archive / "sample.json").write_text('{"schema":"mybench.shelf.v1"}')
    cli = parser()
    assert dataset_root(cli.parse_args(["verify"])) == "data/demos-v3-600g"
    with pytest.raises(SystemExit):
        cli.parse_args(["collect", "--task", "C"])
    with pytest.raises(ValueError, match="v1 archive"):
        dataset_root(cli.parse_args(["verify", "--task", "C"]))
    with pytest.raises(ValueError, match="148 mm"):
        dataset_root(cli.parse_args(["collect", "--output", "data/demos"]))
    args = cli.parse_args(["verify", "--task", "C", "--output", "data/demos"])
    assert dataset_root(args) == "data/demos"


@pytest.mark.parametrize("failures,expected_code,expected_attempts", [(1, 0, 2), (2, 1, 2), (0, 0, 1)])
def test_retry_once_after_native_reset_timeout(monkeypatch, failures, expected_code, expected_attempts):
    attempts = []

    def worker(args):
        path = Path(args[-1])
        attempts.append(path)
        if len(attempts) <= failures:
            (path / "reset-timeout.log").write_text("native reset timeout")
            return SimpleNamespace(returncode=1)
        (path / "status").write_text("0")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("mybench.__main__.subprocess.run", worker)
    assert native(Namespace(command="collect")) == expected_code
    assert len(attempts) == expected_attempts
    assert all(not path.exists() for path in attempts)


def test_missing_worker_completion_cannot_pass(monkeypatch):
    def interrupted_worker(args):
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("mybench.__main__.subprocess.run", interrupted_worker)
    assert native(Namespace(command="collect")) == 1
