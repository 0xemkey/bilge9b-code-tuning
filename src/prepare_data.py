#!/usr/bin/env python3
"""
Permissive-Licensed Dataset Selection, License Audit, and Tokenization Pipeline
for BILGEM-AI/Bilge-9B-base on Common Pile v0.1 (common-pile/stackv2_edu_filtered).

Steps:
1. Streams Python shards (stack-edu-0073.json.gz .. stack-edu-0084.json.gz) from
   common-pile/stackv2_edu_filtered without downloading the full 255 GB dataset.
2. Enforces strict permissive-license allowlist (rejects all copyleft/unknown licenses).
3. Filters out generated/vendored files, enforces educational score (int_score >= 3),
   length bounds, and Python 3 AST syntax validity.
4. Tokenizes using BILGEM-AI/Bilge-9B-base's native 144k BPE tokenizer, concatenates
   with EOS tokens, and packs into fixed-length int32 blocks (seq_len=1024).
5. Saves train/val numpy memmap-friendly arrays and a full license_audit.json report.
"""

import argparse
import ast
import hashlib
import json
import os
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

warnings.filterwarnings("ignore", category=SyntaxWarning)

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
DATASET_ID = "common-pile/stackv2_edu_filtered"
PYTHON_SHARDS = [f"stack-edu-{i:04d}.json.gz" for i in range(73, 85)]

PERMISSIVE_ALLOWLIST = {
    "MIT",
    "MIT-0",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSD-2-Clause-Patent",
    "ISC",
    "CC0-1.0",
    "Unlicense",
    "0BSD",
    "Zlib",
    "BSL-1.0",
    "PSF-2.0",
    "Python-2.0",
    "NCSA",
    "WTFPL",
}


def is_strictly_permissive(meta: dict) -> tuple[bool, str]:
    if meta.get("license_type") != "permissive":
        return False, f"license_type={meta.get('license_type')}"
    detected = meta.get("detected_licenses") or []
    if not detected:
        lic = meta.get("license")
        if lic in PERMISSIVE_ALLOWLIST:
            return True, lic
        return False, "no_detected_licenses"
    for lic in detected:
        if lic not in PERMISSIVE_ALLOWLIST:
            return False, f"non_allowlisted:{lic}"
    return True, "+".join(sorted(set(detected)))


def is_valid_python3(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except Exception:
        return False
    # Require at least one function or class definition for strong coding signal
    has_def = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(tree))
    return has_def


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/packed_py")
    parser.add_argument("--shards", type=str, default="73-84", help="Comma-separated shard indices or ranges, e.g. 73-78 or 20-26,50-56")
    parser.add_argument("--languages", type=str, default="Python", help="Comma-separated allowed metadata.language values")
    parser.add_argument("--target-train-blocks", type=int, default=10000, help="Number of 1024-token train blocks (~10.2M tokens)")
    parser.add_argument("--target-val-blocks", type=int, default=256, help="Number of 1024-token val blocks (~262k tokens)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--min-score", type=int, default=3)
    parser.add_argument("--min-chars", type=int, default=250)
    parser.add_argument("--max-chars", type=int, default=20000)
    args = parser.parse_args()

    shard_indices = []
    for part in args.shards.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            shard_indices.extend(range(int(a), int(b) + 1))
        else:
            shard_indices.append(int(part))
    selected_shards = [f"stack-edu-{i:04d}.json.gz" for i in shard_indices]
    allowed_langs = {x.strip() for x in args.languages.split(",") if x.strip()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Loading tokenizer: {MODEL_ID}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    eos_id = tok.eos_token_id
    assert eos_id is not None, "Tokenizer must have eos_token_id"

    total_needed_blocks = args.target_train_blocks + args.target_val_blocks
    total_needed_tokens = total_needed_blocks * args.seq_len

    print(f"Streaming {len(selected_shards)} shards ({args.shards}) for languages={sorted(allowed_langs)} from {DATASET_ID}")
    print(f"Target: {args.target_train_blocks} train + {args.target_val_blocks} val blocks @ seq_len={args.seq_len} ({total_needed_tokens:,} tokens)")

    ds = load_dataset(
        DATASET_ID,
        data_files={"train": selected_shards},
        split="train",
        streaming=True,
    )

    stats = Counter()
    accepted_licenses = Counter()
    rejected_licenses = Counter()
    score_dist = Counter()
    lang_dist = Counter()
    seen_hashes = set()

    token_buffer = []
    total_chars = 0
    total_tokens = 0
    sample_provenance = []

    for row in ds:
        stats["scanned"] += 1
        meta = row.get("metadata") or {}

        lang = meta.get("language")
        if lang not in allowed_langs:
            stats["reject_language"] += 1
            continue

        if meta.get("is_generated") or meta.get("is_vendor"):
            stats["reject_generated_or_vendor"] += 1
            continue

        ok_lic, lic_tag = is_strictly_permissive(meta)
        if not ok_lic:
            stats["reject_license"] += 1
            rejected_licenses[lic_tag] += 1
            continue

        int_score = row.get("int_score", 0)
        if int_score is None or int_score < args.min_score:
            stats["reject_low_score"] += 1
            continue

        text = row.get("text") or ""
        n_chars = len(text)
        if n_chars < args.min_chars or n_chars > args.max_chars:
            stats["reject_length"] += 1
            continue

        # Exact-content dedup
        h = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()
        if h in seen_hashes:
            stats["reject_duplicate"] += 1
            continue

        if lang == "Python" and not is_valid_python3(text):
            stats["reject_ast_or_no_def"] += 1
            continue

        seen_hashes.add(h)
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < 64:
            stats["reject_short_tokens"] += 1
            continue

        ids.append(eos_id)
        token_buffer.extend(ids)
        total_chars += n_chars
        total_tokens += len(ids)
        stats["accepted_docs"] += 1
        accepted_licenses[lic_tag] += 1
        score_dist[int(int_score)] += 1
        lang_dist[lang] += 1

        if len(sample_provenance) < 20:
            sample_provenance.append({
                "repo_name": meta.get("repo_name"),
                "path": meta.get("path"),
                "licenses": meta.get("detected_licenses"),
                "int_score": int_score,
                "chars": n_chars,
                "tokens": len(ids),
            })

        if stats["accepted_docs"] % 2000 == 0:
            elapsed = time.time() - t0
            pct = min(100.0, 100.0 * len(token_buffer) / total_needed_tokens)
            print(
                f"  scanned={stats['scanned']:,} accepted={stats['accepted_docs']:,} "
                f"tokens={len(token_buffer):,}/{total_needed_tokens:,} ({pct:.1f}%) "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

        if len(token_buffer) >= total_needed_tokens:
            break

    n_blocks = len(token_buffer) // args.seq_len
    arr = np.array(token_buffer[: n_blocks * args.seq_len], dtype=np.int32).reshape(n_blocks, args.seq_len)

    # Deterministic shuffle of packed blocks before train/val split
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_blocks)
    arr = arr[perm]

    val_n = min(args.target_val_blocks, n_blocks // 10)
    val_arr = arr[:val_n]
    train_arr = arr[val_n : val_n + args.target_train_blocks]

    train_path = out_dir / "train_blocks.npy"
    val_path = out_dir / "val_blocks.npy"
    np.save(train_path, train_arr)
    np.save(val_path, val_arr)

    def sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    elapsed = time.time() - t0
    audit = {
        "dataset_id": DATASET_ID,
        "source_shards": selected_shards,
        "allowed_languages": sorted(allowed_langs),
        "accepted_language_distribution": dict(lang_dist.most_common()),
        "tokenizer_id": MODEL_ID,
        "vocab_size": tok.vocab_size,
        "eos_token_id": eos_id,
        "seq_len": args.seq_len,
        "dtype_saved": "int32",
        "min_int_score": args.min_score,
        "permissive_allowlist": sorted(PERMISSIVE_ALLOWLIST),
        "counts": dict(stats),
        "accepted_license_distribution": dict(accepted_licenses.most_common()),
        "rejected_license_top20": dict(rejected_licenses.most_common(20)),
        "accepted_score_distribution": {str(k): v for k, v in sorted(score_dist.items())},
        "total_accepted_chars": total_chars,
        "total_accepted_tokens": total_tokens,
        "chars_per_token": round(total_chars / max(1, total_tokens), 4),
        "train_blocks": int(train_arr.shape[0]),
        "train_tokens": int(train_arr.size),
        "val_blocks": int(val_arr.shape[0]),
        "val_tokens": int(val_arr.size),
        "sha256": {
            "train_blocks.npy": sha256_file(train_path),
            "val_blocks.npy": sha256_file(val_path),
        },
        "elapsed_seconds": round(elapsed, 2),
        "sample_provenance": sample_provenance,
    }
    with open(out_dir / "license_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    print(f"DONE in {elapsed:.1f}s -> train={train_arr.shape} ({train_arr.size:,} toks), val={val_arr.shape} ({val_arr.size:,} toks)")
    print(f"Chars/token fertility: {audit['chars_per_token']}")
    print("Top accepted licenses:", accepted_licenses.most_common(10))


if __name__ == "__main__":
    main()
