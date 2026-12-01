"""Explicit paired-image metrics. Missing evaluators are errors, not zeros."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .attributes import ATTRIBUTES
from .io import load_weights, read_image, resize, sha256, write_json
from .networks import AttributeEncoder, IdentityEncoder, load_attributes

AVAILABLE = {"mae", "psnr", "ssim", "lpips", "fid", "arcface", "facenet", "attributes", "mtcnn", "dlib"}


def ssim(x, y):
    """Wang SSIM: 11x11 Gaussian sigma=1.5, valid convolution, RGB mean."""
    x, y = (x + 1) / 2, (y + 1) / 2
    if x.ndim == 3:
        x, y = x[None], y[None]
    axis = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    gaussian = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    gaussian /= gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :]).expand(3, 1, 11, 11)
    def smooth(z):
        return F.conv2d(z, kernel, groups=3)
    mx, my = smooth(x), smooth(y)
    vx, vy = smooth(x * x) - mx.square(), smooth(y * y) - my.square()
    cov = smooth(x * y) - mx * my
    score = ((2 * mx * my + 0.01 ** 2) * (2 * cov + 0.03 ** 2)) / (
        (mx.square() + my.square() + 0.01 ** 2) * (vx + vy + 0.03 ** 2)
    )
    return float(score.mean())


def pixel_metrics(original, image):
    difference = (original - image) / 2
    mse = float(difference.square().mean())
    return {"mae": float(difference.abs().mean()),
            "psnr": -10 * math.log10(mse) if mse else math.inf}


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN metric encountered")
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


class Recognition:
    def __init__(self, backend, weights, device):
        self.backend, self.device = backend, device
        self.weights_hash = sha256(weights)
        if backend == "arcface":
            self.model = IdentityEncoder(weights).to(device)
            self.preprocessing = "rgb-256-resize112-minus1-plus1-v1"
        elif backend == "facenet":
            try:
                from facenet_pytorch import InceptionResnetV1
            except ImportError as exc:
                raise RuntimeError("FaceNet requires the separate face-metrics environment") from exc
            self.model = InceptionResnetV1(pretrained=None).to(device)
            self.model.load_state_dict(load_weights(weights), strict=True)
            self.preprocessing = "rgb-256-resize160-fixed-standardization-v1"
        else:
            raise ValueError(backend)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, images):
        images = images.to(self.device)
        if self.backend == "facenet":
            images = resize(images, 160) * (127.5 / 128.0)
        return F.normalize(self.model(images), dim=-1)


def calibrate(pairs_csv, backend, weights, output, far=0.001, device="cpu"):
    if not 0 < far < 1:
        raise ValueError("FAR must be between 0 and 1")
    rows = list(csv.DictReader(Path(pairs_csv).open(encoding="utf-8-sig")))
    if not rows or not {"image1", "image2", "same"} <= set(rows[0]):
        raise ValueError("Pair CSV requires image1,image2,same")
    recognizer = Recognition(backend, weights, device)
    negative, positive = [], []
    parent = Path(pairs_csv).resolve().parent
    cache = {}
    for row in rows:
        embeddings = []
        for key in ("image1", "image2"):
            path = Path(row[key])
            path = path if path.is_absolute() else parent / path
            if str(path) not in cache:
                cache[str(path)] = recognizer.encode(read_image(path, 256)[None]).cpu()[0]
            embeddings.append(cache[str(path)])
        score = float(F.cosine_similarity(embeddings[0][None], embeddings[1][None]))
        if row["same"] not in ("0", "1"):
            raise ValueError("same must be 0 or 1")
        (positive if row["same"] == "1" else negative).append(score)
    if len(negative) < math.ceil(1 / far) or not positive:
        raise ValueError("Insufficient independent positive/negative calibration pairs for requested FAR")
    threshold = float(np.nextafter(np.quantile(negative, 1 - far, method="higher"), math.inf))
    result = {
        "schema": 1, "backend": backend, "cosine_threshold": threshold, "accept_rule": "cosine >= threshold",
        "target_far": far, "measured_far": float(np.mean(np.asarray(negative) >= threshold)),
        "true_accept_rate": float(np.mean(np.asarray(positive) >= threshold)),
        "negative_pairs": len(negative), "positive_pairs": len(positive),
        "weights_sha256": recognizer.weights_hash, "preprocessing": recognizer.preprocessing,
        "pairs_sha256": sha256(pairs_csv),
    }
    write_json(output, result)
    return result


def load_threshold(path, recognizer):
    if not path:
        raise ValueError(f"{recognizer.backend} requires a calibrated threshold JSON")
    raw = json.loads(Path(path).read_text())
    if raw.get("backend") != recognizer.backend or raw.get("weights_sha256") != recognizer.weights_hash:
        raise ValueError("Recognition threshold and model weights do not match")
    if raw.get("preprocessing") != recognizer.preprocessing or raw.get("accept_rule") != "cosine >= threshold":
        raise ValueError("Recognition preprocessing/decision rule mismatch")
    return float(raw["cosine_threshold"])


class Detector:
    def __init__(self, backend, device="cpu", landmark_weights=""):
        self.backend = backend
        if backend == "mtcnn":
            try:
                from facenet_pytorch import MTCNN
            except ImportError as exc:
                raise RuntimeError("MTCNN requires the face-metrics environment") from exc
            self.detector = MTCNN(keep_all=True, device=device)
        else:
            import dlib
            if not Path(landmark_weights).is_file():
                raise FileNotFoundError("Dlib metrics require the 68-landmark predictor")
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(landmark_weights)

    def __call__(self, image):
        array = image.add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        if self.backend == "mtcnn":
            from PIL import Image
            boxes, probabilities, points = self.detector.detect(Image.fromarray(array), landmarks=True)
            if boxes is None:
                return None
            index = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
            return np.asarray(boxes[index]), np.asarray(points[index])
        faces = self.detector(array, 1)
        if not faces:
            return None
        face = max(faces, key=lambda r: r.width() * r.height())
        shape = self.predictor(array, face)
        return np.array([face.left(), face.top(), face.right(), face.bottom()]), np.array(
            [[p.x, p.y] for p in shape.parts()]
        )


def geometry_distance(reference, generated):
    if reference is None or generated is None:
        return {"bbox_distance": None, "landmark_distance": None}
    bbox = float(np.linalg.norm(reference[0].reshape(2, 2) - generated[0].reshape(2, 2), axis=1).mean())
    landmark = float(np.linalg.norm(reference[1] - generated[1], axis=1).mean())
    return {"bbox_distance": bbox, "landmark_distance": landmark}


def fid_for_paths(originals, generated, device):
    if len(originals) < 2:
        raise ValueError("FID requires at least two images per distribution")
    from pytorch_fid.inception import InceptionV3
    from pytorch_fid.fid_score import calculate_frechet_distance
    net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    def activations(paths):
        values = []
        with torch.no_grad():
            for start in range(0, len(paths), 8):
                batch = torch.stack([read_image(p, 256) for p in paths[start:start + 8]]).to(device)
                values.append(net((batch + 1) / 2)[0].flatten(1).cpu().numpy())
        array = np.concatenate(values)
        return array.mean(0), np.cov(array, rowvar=False)
    mu1, sigma1 = activations(originals)
    mu2, sigma2 = activations(generated)
    return float(calculate_frechet_distance(mu1, sigma1, mu2, sigma2))


def evaluate(manifest, output, requested=("mae", "psnr", "ssim"), device="cpu",
             arcface_weights="", facenet_weights="", arcface_threshold="", facenet_threshold="",
             attribute_weights="", dlib_weights=""):
    requested = set(requested)
    if not requested or requested - AVAILABLE:
        raise ValueError(f"Unsupported metrics: {requested - AVAILABLE}")
    manifest, output = Path(manifest).resolve(), Path(output)
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"method", "mode", "sample_id", "original", "protected", "recovered"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"Results manifest requires columns {sorted(required)}")
    keys = [(r["method"], r["mode"], r["sample_id"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate (method, mode, sample_id) records")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("per_image.csv", "summary.json")):
        raise FileExistsError("Evaluation output already exists; choose a new directory")
    recognition = {}
    for backend, weights, threshold in (("arcface", arcface_weights, arcface_threshold),
                                        ("facenet", facenet_weights, facenet_threshold)):
        if backend in requested:
            rec = Recognition(backend, weights, device)
            recognition[backend] = (rec, load_threshold(threshold, rec))
    attr = None
    if "attributes" in requested:
        attr = AttributeEncoder()
        load_attributes(attr, attribute_weights)
        attr.to(device).eval().requires_grad_(False)
    detectors = {b: Detector(b, device, dlib_weights) for b in ("mtcnn", "dlib") if b in requested}
    lpips_net = None
    if "lpips" in requested:
        import lpips
        lpips_net = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    results, groups = [], defaultdict(list)
    with torch.no_grad():
        for row in rows:
            paths = {}
            for key in ("original", "protected", "recovered"):
                if not row[key]:
                    raise ValueError(f"Missing {key} for sample {row['sample_id']}")
                path = Path(row[key])
                paths[key] = path if path.is_absolute() else manifest.parent / path
            images = {k: read_image(p, 256) for k, p in paths.items()}
            record = {k: row[k] for k in ("method", "mode", "sample_id")}
            if row.get("recovery_valid") not in (None, ""):
                if row["recovery_valid"] not in ("0", "1"):
                    raise ValueError("recovery_valid must be a numeric 0/1 flag")
                record["recovered_payload_numeric_valid"] = float(row["recovery_valid"])
            reference_detection = {b: d(images["original"]) for b, d in detectors.items()}
            embeddings = {b: rec.encode(images["original"][None]) for b, (rec, _) in recognition.items()}
            for branch in ("protected", "recovered"):
                original, generated = images["original"], images[branch]
                pixels = pixel_metrics(original, generated)
                for metric in ("mae", "psnr"):
                    if metric in requested:
                        record[f"{branch}_{metric}"] = pixels[metric]
                if "ssim" in requested:
                    record[f"{branch}_ssim"] = ssim(original, generated)
                if lpips_net is not None:
                    record[f"{branch}_lpips"] = float(lpips_net(original[None].to(device), generated[None].to(device)))
                for backend, (recognizer, threshold) in recognition.items():
                    similarity = float(F.cosine_similarity(embeddings[backend], recognizer.encode(generated[None])))
                    record[f"{branch}_{backend}_cosine"] = similarity
                    # ASR: successful re-identification; HIGHER is worse privacy.
                    suffix = "asr" if branch == "protected" else "recognition_rate"
                    record[f"{branch}_{backend}_{suffix}"] = float(similarity >= threshold)
                for backend, detector in detectors.items():
                    detected = detector(generated)
                    record[f"{branch}_{backend}_detected"] = float(detected is not None)
                    for key, value in geometry_distance(reference_detection[backend], detected).items():
                        record[f"{branch}_{backend}_{key}"] = value
                if attr is not None:
                    if not row.get("original_attributes") or not row.get("target_attributes") or not row.get("edit_mask"):
                        raise ValueError("Attribute evaluation requires real original labels, targets and edit_mask")
                    original_labels = torch.tensor(json.loads(row["original_attributes"]), dtype=torch.float32)
                    target = torch.tensor(json.loads(row["target_attributes"]), dtype=torch.float32)
                    mask_values = torch.tensor(json.loads(row["edit_mask"]), dtype=torch.float32)
                    if any(
                        tuple(v.shape) != (40,) or not ((v == 0) | (v == 1)).all()
                        for v in (original_labels, target, mask_values)
                    ):
                        raise ValueError("Attribute evaluation cannot use unknown or pseudo ground truth")
                    mask = mask_values.bool()
                    predicted = (attr(generated[None].to(device))[1][0].cpu() > 0).float()
                    if branch == "protected":
                        record["acc_edit"] = float((predicted[mask] == target[mask]).float().mean()) if mask.any() else None
                        record["acc_keep"] = float((predicted[~mask] == original_labels[~mask]).float().mean()) if (~mask).any() else None
                    else:
                        record["recovered_attribute_accuracy"] = float((predicted == original_labels).float().mean())
            if row.get("bit_errors") or row.get("bit_count"):
                errors, count = int(row["bit_errors"]), int(row["bit_count"])
                if not 0 <= errors <= count or count <= 0:
                    raise ValueError("Invalid bit error measurement")
                record["payload_ber"] = errors / count
            results.append(record)
            groups[(row["method"], row["mode"])].append((record, paths))
    summaries = []
    for (method, mode), group in groups.items():
        metric_keys = sorted(set().union(*(r.keys() for r, _ in group)) - {"method", "mode", "sample_id"})
        summary = {"method": method, "mode": mode, "count": len(group), "metrics": {}}
        for key in metric_keys:
            values = [r[key] for r, _ in group if r.get(key) is not None]
            summary["metrics"][key] = {"mean": sum(values) / len(values) if values else None, "valid_count": len(values)}
        if "fid" in requested:
            original_paths = [paths["original"] for _, paths in group]
            for branch in ("protected", "recovered"):
                summary["metrics"][branch + "_fid"] = {
                    "value": fid_for_paths(original_paths, [paths[branch] for _, paths in group], device),
                    "sample_count": len(group), "small_sample_warning": len(group) < 2048,
                }
        summaries.append(summary)
    columns = ["method", "mode", "sample_id"] + sorted(set().union(*(r.keys() for r in results)) - {"method", "mode", "sample_id"})
    with (output / "per_image.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    report = {
        "schema": 1, "manifest_sha256": sha256(manifest), "requested_metrics": sorted(requested),
        "pixel_range": "[0,1]", "geometry_units": "pixels at 256x256; largest detected face",
        "missing_detections": "Excluded from distances only; detection rates include all images",
        "paper_results_reproduced": False, "groups": summaries,
    }
    write_json(output / "summary.json", json_safe(report))
    return json_safe(report)
