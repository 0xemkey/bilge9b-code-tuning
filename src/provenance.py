#!/usr/bin/env python3
"""
Generate and verify a SHA-256 provenance manifest (results/provenance_sha256.json)
split cleanly into:
  - repository_files: files tracked in Git (scripts, audits, benchmark JSONLs/summaries)
  - external_artifacts: non-Git artifacts (checkpoints, LoRA weights, packed .npy blocks,
    local-only audits/manifests)

In default `--verify` mode:
  - Missing or mismatched `repository_files` fail with non-zero exit code.
  - Mismatched `external_artifacts` (corrupted local file) fail with non-zero exit code.
  - Missing `external_artifacts` (expected on a clean clone without downloaded weights/data)
    are reported as informational messages and do NOT fail verification unless `--strict` is set.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(os.environ.get("BILGE_REPO_ROOT", Path(__file__).resolve().parents[1]))

REPO_PATTERNS = [
    "src/*.py",
    "data/tr_python_eval.jsonl",
    "data/*/license_audit.json",
    "data/*/mix_manifest.json",
    "audits/*.json",
    "results/*.json",
    "results/*.jsonl",
]

EXTERNAL_PATTERNS = [
    "data/*/*.npy",
    "checkpoints/*/final/adapter_model.safetensors",
    "checkpoints/*/final/adapter_config.json",
    "checkpoints/*/merge_manifest.json",
    "checkpoints/*/adapter_model.safetensors",
    "checkpoints/*/adapter_config.json",
    "checkpoints/*/train_log.jsonl",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_tracked_files(root: Path) -> set[str] | None:
    """Return set of Git-tracked relative paths (POSIX), or None if not a Git repo."""
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True,
            text=True,
            check=True,
        )
        return {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    except Exception:
        return None


def _glob_patterns(root: Path, patterns: list[str]) -> list[Path]:
    found = []
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file() and p.name != "provenance_sha256.json":
                found.append(p)
    return sorted(set(found))


def collect_files(root: Path) -> dict[str, list[Path]]:
    """Collect and partition files into `repository_files` and `external_artifacts`."""
    repo_candidates = _glob_patterns(root, REPO_PATTERNS)
    external_candidates = _glob_patterns(root, EXTERNAL_PATTERNS)

    tracked = _git_tracked_files(root)
    repo_files: list[Path] = []
    external_files: list[Path] = list(external_candidates)

    for p in repo_candidates:
        rel = p.relative_to(root).as_posix()
        if tracked is not None and rel not in tracked:
            external_files.append(p)
        else:
            repo_files.append(p)

    return {
        "repository_files": sorted(set(repo_files)),
        "external_artifacts": sorted(set(external_files)),
    }


def build_manifest(root: Path) -> dict:
    groups = collect_files(root)
    repo_entries = {}
    for p in groups["repository_files"]:
        rel = p.relative_to(root).as_posix()
        repo_entries[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    ext_entries = {}
    for p in groups["external_artifacts"]:
        rel = p.relative_to(root).as_posix()
        ext_entries[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    return {
        "schema_version": 2,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repository_file_count": len(repo_entries),
        "external_artifact_count": len(ext_entries),
        "repository_files": repo_entries,
        "external_artifacts": ext_entries,
    }


def verify_manifest(root: Path, manifest_path: Path, strict: bool = False) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Backward compatibility for v1 flat manifests
    if "repository_files" in manifest:
        repo_map = manifest.get("repository_files", {})
        ext_map = manifest.get("external_artifacts", {})
    else:
        repo_map = manifest.get("files", {})
        ext_map = {}

    repo_ok = 0
    repo_fail = 0
    for rel, info in repo_map.items():
        p = root / rel
        if not p.exists():
            print(f"MISSING (repo): {rel}")
            repo_fail += 1
            continue
        got = sha256_file(p)
        if got != info["sha256"]:
            print(f"MISMATCH (repo): {rel} expected={info['sha256']} got={got}")
            repo_fail += 1
        else:
            repo_ok += 1

    ext_ok = 0
    ext_missing = 0
    ext_mismatch = 0
    for rel, info in ext_map.items():
        p = root / rel
        if not p.exists():
            ext_missing += 1
            if strict:
                print(f"MISSING (external, --strict): {rel}")
            continue
        got = sha256_file(p)
        if got != info["sha256"]:
            print(f"MISMATCH (external): {rel} expected={info['sha256']} got={got}")
            ext_mismatch += 1
        else:
            ext_ok += 1

    if ext_missing and not strict:
        print(
            f"INFO: {ext_missing} external artifact(s) not present locally "
            "(checkpoints/adapters/packed .npy are outside Git; pass --strict to require them)."
        )

    print(
        f"Verified repository_files: {repo_ok} OK, {repo_fail} failed | "
        f"external_artifacts: {ext_ok} OK, {ext_missing} missing, {ext_mismatch} mismatched."
    )

    failed = repo_fail > 0 or ext_mismatch > 0 or (strict and ext_missing > 0)
    return {
        "repo_ok": repo_ok,
        "repo_fail": repo_fail,
        "ext_ok": ext_ok,
        "ext_missing": ext_missing,
        "ext_mismatch": ext_mismatch,
        "passed": not failed,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate or verify SHA-256 provenance manifest.")
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Repository root directory")
    parser.add_argument("--manifest", type=str, default=None, help="Optional custom manifest path")
    parser.add_argument("--verify", action="store_true", help="Verify existing manifest")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="With --verify, also fail if any external_artifacts are missing locally",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    manifest_path = Path(args.manifest) if args.manifest else (root / "results" / "provenance_sha256.json")

    if args.verify:
        res = verify_manifest(root, manifest_path, strict=args.strict)
        raise SystemExit(0 if res["passed"] else 1)

    manifest = build_manifest(root)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote SHA-256 manifest (repository_files={manifest['repository_file_count']}, "
        f"external_artifacts={manifest['external_artifact_count']}) -> {manifest_path}"
    )


if __name__ == "__main__":
    main()
