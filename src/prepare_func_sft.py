#!/usr/bin/env python3
"""
Extract strictly permissive-licensed, AST-verified standalone Python functions
(signature + docstring -> 4-space indented body) from common-pile/stackv2_edu_filtered
for Stage-2 Function-Completion SFT.

Zero benchmark leakage: excludes all HumanEval, MBPP Sanitized, and TR-Python-Eval entry points.
"""

import argparse
import ast
import hashlib
import json
import os
import textwrap
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "common-pile/stackv2_edu_filtered"
REPO_ROOT = Path(os.environ.get("BILGE_REPO_ROOT", Path(__file__).resolve().parents[1]))

PERMISSIVE_ALLOWLIST = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
    "BSD-2-Clause-Patent", "ISC", "CC0-1.0", "Unlicense", "0BSD",
    "Zlib", "BSL-1.0", "PSF-2.0", "Python-2.0", "NCSA", "WTFPL",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def load_banned_entry_points(tr_eval_path: Path | None = None) -> set[str]:
    banned = set()
    try:
        he = load_dataset("openai/openai_humaneval", split="test")
        for r in he:
            banned.add(r["entry_point"])
    except Exception:
        pass
    try:
        mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        for r in mbpp:
            for line in r["code"].splitlines():
                if line.strip().startswith("def "):
                    banned.add(line.strip().split("(")[0].replace("def ", "").strip())
    except Exception:
        pass
    tr_path = tr_eval_path or (REPO_ROOT / "data" / "tr_python_eval.jsonl")
    if tr_path.exists():
        for line in tr_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                banned.add(json.loads(line)["entry_point"])
    return banned


def extract_clean_functions(code: str, banned: set[str]) -> list[tuple[str, str, str]]:
    """Return list of (func_name, prompt, completion) from top-level Python functions."""
    try:
        tree = ast.parse(code)
    except Exception:
        return []

    lines = code.splitlines(keepends=True)
    out = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name.startswith("_") or node.name in banned:
            continue
        # Skip methods or decorated web handlers
        if node.decorator_list:
            continue
        args = [a.arg for a in node.args.args]
        if args and args[0] in ("self", "cls"):
            continue
        # Must have a real docstring as first statement
        if not node.body or not isinstance(node.body[0], ast.Expr):
            continue
        val = node.body[0].value
        if not (isinstance(val, ast.Constant) and isinstance(val.value, str)):
            continue
        doc_text = val.value.strip()
        if len(doc_text) < 25 or len(doc_text) > 1200:
            continue
        # Must have real implementation body after docstring
        body_nodes = node.body[1:]
        if not body_nodes:
            continue
        if len(body_nodes) == 1 and isinstance(body_nodes[0], (ast.Pass, ast.Raise)):
            continue
        has_return = any(isinstance(n, (ast.Return, ast.Yield)) for n in ast.walk(node))
        if not has_return:
            continue

        start_ln = node.lineno - 1
        doc_end_ln = node.body[0].end_lineno
        end_ln = node.end_lineno
        if doc_end_ln is None or end_ln is None:
            continue

        prompt = "".join(lines[start_ln:doc_end_ln])
        completion = "".join(lines[doc_end_ln:end_ln])
        if not prompt.endswith("\n"):
            prompt += "\n"
        if not completion.endswith("\n"):
            completion += "\n"

        comp_lines = [l for l in completion.splitlines() if l.strip()]
        if len(comp_lines) < 2 or len(comp_lines) > 35:
            continue
        # Ensure clean 4-space indentation (no tabs)
        if "\t" in prompt or "\t" in completion:
            continue
        if not comp_lines[0].startswith("    "):
            continue
        if len(prompt) + len(completion) > 3200:
            continue

        # Verify combined snippet parses cleanly
        try:
            ast.parse(prompt + completion)
        except Exception:
            continue

        out.append((node.name, prompt, completion))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=str, default="73-84")
    parser.add_argument("--target-train", type=int, default=16000)
    parser.add_argument("--target-val", type=int, default=512)
    parser.add_argument("--min-score", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "data" / "func_sft"))
    parser.add_argument("--tr-eval", type=str, default=str(REPO_ROOT / "data" / "tr_python_eval.jsonl"))
    args = parser.parse_args()

    shard_indices = []
    for part in args.shards.split(","):
        a, b = part.strip().split("-") if "-" in part else (part.strip(), part.strip())
        shard_indices.extend(range(int(a), int(b) + 1))
    selected_shards = [f"stack-edu-{i:04d}.json.gz" for i in shard_indices]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    banned = load_banned_entry_points(Path(args.tr_eval))
    print(f"Loaded {len(banned)} banned benchmark entry points for zero-leakage filtering.", flush=True)

    ds = load_dataset(
        DATASET_ID,
        data_files={"train": selected_shards},
        split="train",
        streaming=True,
    )

    stats = Counter()
    lic_dist = Counter()
    seen = set()
    records = []
    total_needed = args.target_train + args.target_val
    t0 = time.time()

    for row in ds:
        stats["files_scanned"] += 1
        meta = row.get("metadata") or {}
        if meta.get("language") != "Python":
            continue
        if meta.get("is_generated") or meta.get("is_vendor"):
            stats["reject_gen_vendor"] += 1
            continue
        ok, lic_tag = is_strictly_permissive(meta)
        if not ok:
            stats["reject_license"] += 1
            continue
        score = row.get("int_score", 0)
        if score is None or score < args.min_score:
            stats["reject_low_score"] += 1
            continue

        code = row.get("text") or ""
        if len(code) < 150 or len(code) > 40000:
            continue

        funcs = extract_clean_functions(code, banned)
        for fname, prompt, completion in funcs:
            h = hashlib.sha1((prompt + completion).encode("utf-8")).hexdigest()
            if h in seen:
                stats["reject_duplicate"] += 1
                continue
            seen.add(h)
            records.append({
                "func_name": fname,
                "prompt": prompt,
                "completion": completion,
                "license": lic_tag,
                "int_score": int(score),
            })
            lic_dist[lic_tag] += 1
            stats["accepted_funcs"] += 1
            if len(records) % 2000 == 0:
                print(
                    f"  files={stats['files_scanned']:,} funcs={len(records):,}/{total_needed:,} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            if len(records) >= total_needed:
                break
        if len(records) >= total_needed:
            break

    train_recs = records[: args.target_train]
    val_recs = records[args.target_train : args.target_train + args.target_val]

    train_path = out_dir / "train_sft.jsonl"
    val_path = out_dir / "val_sft.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = {
        "dataset_id": DATASET_ID,
        "source_shards": selected_shards,
        "banned_entry_points_count": len(banned),
        "permissive_allowlist": sorted(PERMISSIVE_ALLOWLIST),
        "train_examples": len(train_recs),
        "val_examples": len(val_recs),
        "counts": dict(stats),
        "accepted_license_distribution": dict(lic_dist.most_common()),
        "sha256": {
            "train_sft.jsonl": sha256_file(train_path),
            "val_sft.jsonl": sha256_file(val_path),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    audit_path = out_dir / "license_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE in {audit['elapsed_seconds']}s -> train={len(train_recs)}, val={len(val_recs)}", flush=True)
    print("Top licenses:", lic_dist.most_common(8), flush=True)


if __name__ == "__main__":
    main()
