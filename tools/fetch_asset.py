"""Fetch a named public pretrained asset without overwriting any local file."""
import argparse
from pathlib import Path
import urllib.request

from crface.io import sha256, write_json

ASSETS = {
    "vgg16": ("https://download.pytorch.org/models/vgg16-397923af.pth", "vgg16-397923af.pth"),
    "resnet18": ("https://download.pytorch.org/models/resnet18-f37072fd.pth", "resnet18-f37072fd.pth"),
    "facenet": ("https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
                "20180402-114759-vggface2.pt"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", choices=ASSETS)
    parser.add_argument("--output-dir", default="assets")
    args = parser.parse_args()
    url, filename = ASSETS[args.asset]
    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / filename
    partial = folder / (filename + ".partial")
    if target.exists() or partial.exists():
        raise FileExistsError("Existing/partial asset found; inspect it or choose another directory")
    request = urllib.request.Request(url, headers={"User-Agent": "CR-Face-Reproduction"})
    with urllib.request.urlopen(request, timeout=30) as response, partial.open("xb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    # Publication uses an explicitly new path; no existing asset is replaced.
    partial.rename(target)
    write_json(folder / (filename + ".receipt.json"),
               {"source": url, "bytes": target.stat().st_size, "sha256": sha256(target),
                "checksum_note": "Computed receipt; compare with an independently trusted source when available"})
    print(target)


if __name__ == "__main__":
    main()
