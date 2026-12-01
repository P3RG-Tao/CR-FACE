import csv
import json
import math

import pytest
import torch

from crface.io import read_image, save_image
from crface.metrics import evaluate, geometry_distance, json_safe, pixel_metrics, ssim, load_threshold


def test_identical_pixels():
    x = torch.rand(3, 32, 32) * 2 - 1
    result = pixel_metrics(x, x)
    assert result["mae"] == 0 and math.isinf(result["psnr"])
    assert ssim(x, x) == pytest.approx(1, abs=1e-6)
    assert json_safe(result)["psnr"] == "Infinity"


def test_png_quantization(tmp_path):
    x = torch.rand(3, 32, 32) * 2 - 1
    path = tmp_path / "x.png"
    save_image(x, path)
    restored = read_image(path)
    assert (restored - x).abs().max() <= 1 / 255 + 1e-6
    with pytest.raises(FileExistsError):
        save_image(x, path)


def test_missing_detection_is_not_zero_distance():
    assert geometry_distance(None, None)["bbox_distance"] is None


def test_basic_manifest_evaluation(manifest, tmp_path):
    source = json.loads(manifest.read_text())["records"][0]["image"]
    path = tmp_path / "results.csv"
    fields = ["method", "mode", "sample_id", "original", "protected", "recovered"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict(method="fixture", mode="identity", sample_id="0",
                             original=source, protected=source, recovered=source))
    report = evaluate(path, tmp_path / "evaluation")
    assert report["groups"][0]["metrics"]["protected_mae"]["mean"] == 0
    assert report["groups"][0]["metrics"]["protected_psnr"]["mean"] == "Infinity"


def test_missing_recognition_assets_fail(manifest, tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("method,mode,sample_id,original,protected,recovered\nx,identity,0,a,b,c\n")
    with pytest.raises((ValueError, FileNotFoundError, IsADirectoryError)):
        evaluate(path, tmp_path / "eval_missing", requested=["arcface"])


def test_threshold_binds_weights_and_preprocessing(tmp_path):
    from types import SimpleNamespace
    recognizer = SimpleNamespace(backend="arcface", weights_hash="verified-hash", preprocessing="protocol-v1")
    path = tmp_path / "threshold.json"
    record = {"backend": "arcface", "weights_sha256": "verified-hash",
              "preprocessing": "protocol-v1", "accept_rule": "cosine >= threshold", "cosine_threshold": 0.6}
    path.write_text(json.dumps(record))
    assert load_threshold(path, recognizer) == 0.6
    record["weights_sha256"] = "other-model"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="weights"):
        load_threshold(path, recognizer)
