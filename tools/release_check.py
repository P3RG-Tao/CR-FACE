"""Read-only publication audit. Does not add, commit, upload, or delete anything."""
import argparse
import hashlib
import json
from pathlib import Path
import re

EXCLUDED = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache",
            "assets", "data", "runs", "outputs", "checkpoints", "build", "dist"}
PRIVATE_PATTERNS = [
    re.compile(r"-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)(?:password|passwd)\s*[:=]\s*['\"][^'\"]+['\"]"),
]


def public_files(root):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and not any(part in EXCLUDED or part.endswith(".egg-info") for part in relative.parts):
            if path.name.endswith(".local.yaml") or path.name == ".env" or "private" in relative.parts:
                continue
            yield path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--inventory")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    issues, inventory = [], []
    for path in public_files(root):
        relative = path.relative_to(root).as_posix()
        if args.inventory and path.resolve() == Path(args.inventory).resolve():
            continue
        if path.stat().st_size > 10 * 1024 * 1024 or path.suffix.lower() in {".pth", ".pt", ".ckpt", ".zip"}:
            issues.append(f"Unexpected large/binary asset: {relative}")
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            issues.append(f"Non-text public file needs manual review: {relative}")
            continue
        if path.name != "release_check.py" and any(pattern.search(text) for pattern in PRIVATE_PATTERNS):
            issues.append(f"Potential credential: {relative}")
        inventory.append({"path": relative, "bytes": path.stat().st_size,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    report = {"issues": issues, "files": inventory, "note": "Heuristic audit, not a proof of absence of secrets"}
    if args.inventory:
        path = Path(args.inventory)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"public_files": len(inventory), "issues": issues}, ensure_ascii=False, indent=2))
    raise SystemExit(bool(issues))


if __name__ == "__main__":
    main()
