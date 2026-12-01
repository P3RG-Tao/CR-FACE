"""Read-only checks against caller-supplied real assets. No silent fallback."""
import argparse
import json
import platform
from pathlib import Path

import torch
import torchvision

from crface.data import FaceDataset
from crface.io import sha256, write_json
from crface.networks import IdentityEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arcface", required=True)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--probe-diffae", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = IdentityEncoder(args.arcface).eval()
    report = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "device": "cpu",
        "arcface_sha256": sha256(args.arcface), "arcface_strict_load": True,
        "datasets": [], "paper_results_reproduced": False,
    }
    for manifest in args.manifests:
        data = FaceDataset(manifest, 256)
        item = data[0]
        with torch.no_grad():
            identity = model(item["image"][None])
        report["datasets"].append({
            "source": data.metadata["source"], "split": data.metadata["split"],
            "count": len(data), "manifest_sha256": sha256(manifest),
            "sample_shape": list(item["image"].shape), "identity_shape": list(identity.shape),
            "identity_finite": bool(torch.isfinite(identity).all()), "identity_norm": float(identity.norm()),
            "has_40_real_attribute_labels": bool((item["attributes"] >= 0).all()),
        })
    if args.probe_diffae:
        import requests
        url = "https://drive.google.com/drive/folders/1-5zfxT6Gl-GjxM7z9ZO2AHlB70tfmF6V"
        try:
            response = requests.get(url, timeout=(5, 10))
            report["official_diffae_folder"] = {"http_status": response.status_code,
                                                "reachable": response.status_code == 200}
        except requests.RequestException as exc:
            report["official_diffae_folder"] = {"reachable": False, "error_type": type(exc).__name__}
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
