import hashlib
import importlib.util
import io
import socket
import zipfile
from pathlib import Path

import pytest


def script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Local setup attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject)


def test_local_archive_import_and_traversal_rejection(tmp_path):
    module = script("download_dataset")
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as data:
        data.writestr("train/class/image.jpg", b"local fixture")
    destination = tmp_path / "dataset"
    module.import_archive(archive, destination)
    assert (destination / "train/class/image.jpg").read_bytes() == b"local fixture"
    with zipfile.ZipFile(archive, "w") as data:
        data.writestr("../escaped.jpg", b"bad")
    with pytest.raises(ValueError, match="Unsafe archive path"):
        module.import_archive(archive, destination)
    assert not (tmp_path / "escaped.jpg").exists()


def test_missing_local_archive_never_falls_back_to_kaggle(tmp_path, monkeypatch):
    module = script("download_dataset")
    monkeypatch.setattr(
        module,
        "load_config",
        lambda: {"root": str(tmp_path), "datasets": {"primary": "toy", "sources": {"toy": {"dir": "raw"}}}},
    )
    with pytest.raises(SystemExit) as error:
        module.main([])
    assert error.value.code == 2


def test_weights_import_verify_and_missing_asset_are_local(tmp_path, monkeypatch):
    module = script("prepare_weights")
    local = tmp_path / "source.pth"
    local.write_bytes(b"local weight fixture")
    cfg = {
        "root": str(tmp_path),
        "deep": {
            "weights_path": "weights/model.pth",
            "weights_sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
        },
    }
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    with pytest.raises(SystemExit) as error:
        module.main([])
    assert error.value.code == 2
    module.main(["--from-file", str(local)])
    module.main([])
    assert (tmp_path / "weights/model.pth").read_bytes() == local.read_bytes()
    calls = []

    def linked_asset(url, **kwargs):
        calls.append(url)
        return io.BytesIO(local.read_bytes())

    monkeypatch.setattr(module.urllib.request, "urlopen", linked_asset)
    module.main(["--download"])
    assert calls == [module.URL]
