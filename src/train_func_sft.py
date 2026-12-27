#!/usr/bin/env python3
"""
Stage-2 Function-Completion QLoRA SFT on strictly permissive AST-extracted
(signature + docstring -> 4-space indented body) Python functions.

Computes cross-entropy loss ONLY on completion (function body + EOS) tokens
by masking prompt tokens with -100. Can initialize from an existing Stage-1
LoRA adapter (e.g., checkpoints/lora_py1/final) or fresh LoRA.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import bitsandbytes as bnb
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
REPO_ROOT = Path(os.environ.get("BILGE_REPO_ROOT", Path(__file__).resolve().parents[1]))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sft_examples(path: Path, tok, max_len: int = 1024):
    eos_id = tok.eos_token_id
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        c_ids = tok.encode(r["completion"], add_special_tokens=False) + [eos_id]
        if len(p_ids) + len(c_ids) > max_len or len(c_ids) < 8:
            continue
        input_ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + c_ids
        items.append((input_ids, labels))
    return items


@torch.no_grad()
def eval_sft_loss(model, val_items, max_n: int = 128) -> float:
    model.eval()
    losses = []
    for inp, lbl in val_items[:max_n]:
        x = torch.tensor([inp], dtype=torch.long, device="cuda")
        y = torch.tensor([lbl], dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=x, labels=y)
        losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def get_lr(step: int, total: int, warmup: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    p = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data" / "func_sft"))
    parser.add_argument("--init-adapter", type=str, default=None, help="Optional Stage-1 LoRA adapter to continue from")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "checkpoints" / "lora_func_sft"))
    parser.add_argument("--log-file", type=str, default=str(REPO_ROOT / "results" / "train_func_sft.jsonl"))
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    train_items = load_sft_examples(data_dir / "train_sft.jsonl", tok)
    val_items = load_sft_examples(data_dir / "val_sft.jsonl", tok)
    random.shuffle(train_items)
    print(f"Loaded SFT train={len(train_items):,}, val={len(val_items):,} examples", flush=True)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_cfg, device_map={"": 0})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    if args.init_adapter:
        print(f"Continuing from Stage-1 adapter: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda")

    init_vl = eval_sft_loss(model, val_items)
    print(f"Step 0 | val_loss={init_vl:.4f} | val_ppl={math.exp(min(20, init_vl)):.2f}", flush=True)
    with open(log_path, "w") as lf:
        lf.write(json.dumps({"step": 0, "val_loss": round(init_vl, 5), "val_ppl": round(math.exp(min(20, init_vl)), 3)}) + "\n")

    model.train()
    t0 = time.time()
    cursor = 0
    for step in range(1, args.max_steps + 1):
        t_step = time.time()
        lr = get_lr(step - 1, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            if cursor >= len(train_items):
                random.shuffle(train_items)
                cursor = 0
            inp, lbl = train_items[cursor]
            cursor += 1
            x = torch.tensor([inp], dtype=torch.long, device="cuda")
            y = torch.tensor([lbl], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=x, labels=y)
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            accum_loss += float(loss.item())

        scaler.unscale_(optimizer)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        scaler.step(optimizer)
        scaler.update()

        elapsed = time.time() - t0
        eta_min = (elapsed / step) * (args.max_steps - step) / 60.0
        rec = {"step": step, "train_loss": round(accum_loss, 5), "grad_norm": round(gnorm, 4), "lr": round(lr, 8), "elapsed_sec": round(elapsed, 1)}

        if step % 10 == 0 or step == 1:
            print(f"Step {step:4d}/{args.max_steps} | loss={accum_loss:.4f} | gnorm={gnorm:.2f} | lr={lr:.2e} | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m", flush=True)

        if step % args.eval_every == 0 or step == args.max_steps:
            vl = eval_sft_loss(model, val_items)
            rec["val_loss"] = round(vl, 5)
            rec["val_ppl"] = round(math.exp(min(20, vl)), 3)
            print(f"  >>> EVAL Step {step} | val_loss={vl:.4f} | val_ppl={rec['val_ppl']:.2f}", flush=True)

        with open(log_path, "a") as lf:
            lf.write(json.dumps(rec) + "\n")

    final_dir = out_dir / "final"
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    hashes = {p.name: sha256_file(p) for p in sorted(final_dir.iterdir()) if p.is_file()}
    (final_dir / "adapter_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"SFT COMPLETE in {(time.time()-t0)/60:.1f} min -> {final_dir}", flush=True)
    print("Adapter SHA-256:", json.dumps(hashes, indent=2), flush=True)


if __name__ == "__main__":
    main()
