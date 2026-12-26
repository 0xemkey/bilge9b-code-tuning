#!/usr/bin/env python3
"""
Merge multiple PEFT LoRA adapters trained on disjoint permissive Common Pile
Python shards (Branch-Train-Merge / Model Soups / TIES-Merging) for
BILGEM-AI/Bilge-9B-base, with SHA-256 provenance logging.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "BILGEM-AI/Bilge-9B-base"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapters", nargs="+", required=True, help="Paths to LoRA adapter directories")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Adapter weights (defaults to equal)")
    parser.add_argument("--method", type=str, default="linear", choices=["linear", "ties", "dare_linear", "dare_ties"])
    parser.add_argument("--density", type=float, default=0.7, help="Density for ties/dare methods")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    n = len(args.adapters)
    weights = args.weights if args.weights else [1.0 / n] * n
    assert len(weights) == n, "weights length must match adapters length"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
    names = [f"adapter_{i}" for i in range(n)]
    model = PeftModel.from_pretrained(base, args.adapters[0], adapter_name=names[0])
    for name, path in zip(names[1:], args.adapters[1:]):
        model.load_adapter(path, adapter_name=name)

    kwargs = {"combination_type": args.method}
    if args.method != "linear":
        kwargs["density"] = args.density

    model.add_weighted_adapter(adapters=names, weights=weights, adapter_name="merged", **kwargs)
    model.set_adapter("merged")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, selected_adapters=["merged"])

    # Flatten nested merged/ dir produced by selected_adapters if present
    nested = out_dir / "merged"
    if nested.is_dir():
        for p in nested.iterdir():
            p.replace(out_dir / p.name)
        nested.rmdir()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.save_pretrained(out_dir)

    meta = {
        "base_model": MODEL_ID,
        "merge_method": args.method,
        "weights": weights,
        "source_adapters": args.adapters,
        "sha256": {p.name: sha256_file(p) for p in sorted(out_dir.iterdir()) if p.is_file()},
    }
    with open(out_dir / "merge_manifest.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("MERGED ADAPTER SAVED:", out_dir, flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
