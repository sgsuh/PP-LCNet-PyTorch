import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import export_onnx as export_cli  # noqa: E402
import train as train_module  # noqa: E402

from pplcnet.checkpoint import load_checkpoint, model_from_checkpoint  # noqa: E402
from pplcnet.data import IMAGENETTE_TO_IMAGENET  # noqa: E402


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("imagenette")
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for wnid in IMAGENETTE_TO_IMAGENET:
            (root / split / wnid).mkdir(parents=True)
            Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)).save(
                root / split / wnid / "0.png")
    return str(root)


def _args(root, ckpt, *extra):
    return train_module.get_parser().parse_args([
        "--root", root, "--scale", "0.25", "--epochs", "3", "--warmup-epochs", "1",
        "--batch-size", "5", "--image-size", "32", "--workers", "0", "--device", "cpu",
        "--ckpt", str(ckpt), *extra])


def _interrupt_after(monkeypatch, epochs):
    calls = []

    def save_then_stop(path, checkpoint):
        original(path, checkpoint)
        calls.append(path)
        if len(calls) == epochs:
            raise KeyboardInterrupt

    original = train_module.save_checkpoint
    monkeypatch.setattr(train_module, "save_checkpoint", save_then_stop)


def test_resume_matches_uninterrupted_run(root, tmp_path, monkeypatch):
    full = train_module.train(_args(root, tmp_path / "full.pth"))
    with monkeypatch.context() as m:
        _interrupt_after(m, 1)
        with pytest.raises(KeyboardInterrupt):
            train_module.train(_args(root, tmp_path / "part.pth"))
    resumed = train_module.train(_args(root, tmp_path / "part.pth", "--resume"))

    assert resumed["history"] == full["history"]
    a, b = (load_checkpoint(str(tmp_path / n))["model"] for n in ("full.pth", "part.pth"))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_existing_checkpoint_is_protected(root, tmp_path):
    ckpt = tmp_path / "run.pth"
    train_module.train(_args(root, ckpt))
    with pytest.raises(FileExistsError):
        train_module.train(_args(root, ckpt))
    with pytest.raises(ValueError, match="dropout"):
        train_module.train(_args(root, ckpt, "--resume", "--dropout", "0"))


def test_plain_state_dict_is_rejected(tmp_path):
    torch.save({"fc.weight": torch.zeros(1)}, tmp_path / "plain.pth")
    with pytest.raises(ValueError, match="not a training checkpoint"):
        load_checkpoint(str(tmp_path / "plain.pth"))


@pytest.mark.parametrize("flags", [
    [], ["--act", "relu", "--no-5x5", "--no-se", "--no-last-conv", "--dropout", "0"]])
def test_export_trained_checkpoint(root, tmp_path, monkeypatch, capsys, flags):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    ckpt, onnx_path = str(tmp_path / "run.pth"), str(tmp_path / "run.onnx")
    train_module.train(_args(root, ckpt, *flags))
    model, _ = model_from_checkpoint(ckpt)
    assert not model.training and (model.last_conv is None) == ("--no-last-conv" in flags)

    monkeypatch.setattr(sys, "argv", ["export_onnx.py", "--checkpoint", ckpt, "--out", onnx_path])
    export_cli.main()
    assert float(capsys.readouterr().out.split()[-1]) < 1e-4
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[1:] == [3, 32, 32]
    assert session.get_outputs()[0].shape[1] == 10
