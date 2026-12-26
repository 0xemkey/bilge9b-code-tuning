#!/usr/bin/env python3
"""
Generate and verify a SHA-256 provenance manifest (results/provenance_sha256.json)
covering all scripts, license audits, benchmark raw JSONLs, summaries, and adapter weights.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(root: Path) -> list[Path]:
    patterns = [
        "src/*.py",
        "data/tr_python_eval.jsonl",
        "data/*/license_audit.json",
        "data/*/mix_manifest.json",
        "data/*/*.npy",
        "results/*.json",
        "results/*.jsonl",
        "checkpoints/*/final/adapter_model.safetensors",
        "checkpoints/*/final/adapter_config.json",
        "checkpoints/*/merge_manifest.json",
        "checkpoints/*/adapter_model.safetensors",
        "checkpoints/*/adapter_config.json",
        "checkpoints/*/train_log.jsonl",
    ]
    found = []
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file() and p.name != "provenance_sha256.json":
                found.append(p)
    return sorted(set(found))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/home/ubuntu/repos/bilge9b-code-tuning")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    manifest_path = root / "results" / "provenance_sha256.json"

    if args.verify:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ok = 0
        fail = 0
        for rel, info in manifest["files"].items():
            p = root / rel
            if not p.exists():
                print(f"MISSING: {rel}")
                fail += 1
                continue
            got = sha256_file(p)
            if got != info["sha256"]:
                print(f"MISMATCH: {rel} expected={info['sha256']} got={got}")
                fail += 1
            else:
                ok += 1
        print(f"Verified {ok} files OK, {fail} failed.")
        raise SystemExit(1 if fail else 0)

    files = collect_files(root)
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "file_count": len(files),
        "files": {},
    }
    for p in files:
        rel = str(p.relative_to(root))
        manifest["files"][rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote SHA-256 manifest ({len(files)} files) -> {manifest_path}")


if __name__ == "__main__":
    main()
