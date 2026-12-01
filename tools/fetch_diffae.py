"""Download only the official DiffAE FFHQ256 autoencoder folder.

The directory must be new. Requires gdown (install separately).
No model weights are bundled or redistributed with CR-Face.
"""
import argparse
from pathlib import Path

from crface.io import sha256, write_json

OFFICIAL_FOLDER = "https://drive.google.com/drive/folders/1-5zfxT6Gl-GjxM7z9ZO2AHlB70tfmF6V"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="assets/ffhq256_official")
    args = parser.parse_args()
    target = Path(args.output).resolve()
    if target.exists():
        raise FileExistsError("Use a new output directory; partial downloads are not overwritten")
    import gdown
    files = gdown.download_folder(url=OFFICIAL_FOLDER, output=str(target), quiet=False)
    checkpoints = [Path(p) for p in (files or []) if Path(p).name == "last.ckpt"]
    if len(checkpoints) != 1:
        raise RuntimeError("Expected exactly one last.ckpt in the official folder")
    checkpoint = checkpoints[0]
    write_json(target / "download_receipt.json", {
        "source": OFFICIAL_FOLDER, "filename": checkpoint.name, "bytes": checkpoint.stat().st_size,
        "sha256": sha256(checkpoint),
        "checksum_note": "Computed on download, not an independently published author checksum",
    })
    print(f"Use paths.diffae={checkpoint}")


if __name__ == "__main__":
    main()
