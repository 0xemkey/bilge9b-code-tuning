#!/usr/bin/env python3
"""
4-Bit NF4 QLoRA Continued Pretraining for BILGEM-AI/Bilge-9B-base
on Permissive-Licensed Common Pile v0.1 Python Code (stackv2_edu_filtered).

Designed for a single NVIDIA Tesla T4 (15 GB VRAM):
- 4-bit NF4 double-quantized base weights + FP16 compute
- LoRA (r=32, alpha=64, dropout=0.05) on all 7 linear projection layers
- Gradient checkpointing + paged_adamw_8bit optimizer
- Cosine LR schedule with warmup
- Periodic validation perplexity evaluation + checkpointing + JSONL telemetry
- SHA-256 provenance hashing on saved adapter artifacts
"""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import bitsandbytes as bnb

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
REPO_ROOT = Path(os.environ.get("BILGE_REPO_ROOT", Path(__file__).resolve().parents[1]))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def evaluate_val_loss(model, val_blocks: np.ndarray, max_batches: int = 64) -> float:
    model.eval()
    losses = []
    n = min(len(val_blocks), max_batches)
    for i in range(n):
        ids = torch.tensor(val_blocks[i : i + 1], dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, labels=ids)
        losses.append(float(out.loss.item()))
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data" / "packed_py"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "checkpoints" / "bilge9b_code_qlora"))
    parser.add_argument("--log-file", type=str, default=str(REPO_ROOT / "results" / "training_log.jsonl"))
    parser.add_argument("--max-steps", type=int, default=600, help="Optimizer steps (600 steps * 8192 tok = ~4.9M tokens)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Micro-batches per step (micro_batch=1 @ seq_len=1024 -> 8192 tok/step)")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min-lr", type=float, default=1.5e-5)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    train_blocks = np.load(data_dir / "train_blocks.npy")
    val_blocks = np.load(data_dir / "val_blocks.npy")
    seq_len = train_blocks.shape[1]
    tokens_per_step = args.grad_accum * seq_len
    print(f"Loaded train={train_blocks.shape}, val={val_blocks.shape} | tokens/step={tokens_per_step:,} | total_tokens={args.max_steps * tokens_per_step:,}", flush=True)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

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

    # Initial validation loss before any gradient update
    init_val_loss = evaluate_val_loss(model, val_blocks, max_batches=64)
    print(f"Step 0 | val_loss={init_val_loss:.4f} | val_ppl={math.exp(min(20, init_val_loss)):.2f} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    with open(log_path, "w") as lf:
        lf.write(json.dumps({"step": 0, "val_loss": round(init_val_loss, 5), "val_ppl": round(math.exp(min(20, init_val_loss)), 3), "tokens_seen": 0}) + "\n")

    model.train()
    t_start = time.time()
    n_train = len(train_blocks)
    cursor = 0

    for step in range(1, args.max_steps + 1):
        t_step = time.time()
        lr = get_lr(step - 1, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            if cursor >= n_train:
                cursor = 0
            ids = torch.tensor(train_blocks[cursor : cursor + 1], dtype=torch.long, device="cuda")
            cursor += 1
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, labels=ids)
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            accum_loss += float(loss.item())

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        scaler.step(optimizer)
        scaler.update()

        dt = time.time() - t_step
        tok_s = tokens_per_step / max(1e-6, dt)
        elapsed = time.time() - t_start
        eta_min = (elapsed / step) * (args.max_steps - step) / 60.0

        rec = {
            "step": step,
            "train_loss": round(accum_loss, 5),
            "grad_norm": round(grad_norm, 4),
            "lr": round(lr, 8),
            "tok_per_sec": round(tok_s, 1),
            "tokens_seen": step * tokens_per_step,
            "elapsed_sec": round(elapsed, 1),
        }

        if step % 10 == 0 or step == 1:
            print(
                f"Step {step:4d}/{args.max_steps} | loss={accum_loss:.4f} | gnorm={grad_norm:.2f} | "
                f"lr={lr:.2e} | {tok_s:.0f} tok/s | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss = evaluate_val_loss(model, val_blocks, max_batches=64)
            rec["val_loss"] = round(val_loss, 5)
            rec["val_ppl"] = round(math.exp(min(20, val_loss)), 3)
            print(f"  >>> EVAL Step {step} | val_loss={val_loss:.4f} | val_ppl={rec['val_ppl']:.2f}", flush=True)

        with open(log_path, "a") as lf:
            lf.write(json.dumps(rec) + "\n")

        if step % args.save_every == 0 and step < args.max_steps:
            ckpt_dir = out_dir / f"step_{step}"
            model.save_pretrained(ckpt_dir)
            print(f"  >>> SAVED checkpoint: {ckpt_dir}", flush=True)

    # Save final adapter + tokenizer config + SHA-256 manifest
    final_dir = out_dir / "final"
    model.save_pretrained(final_dir)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.save_pretrained(final_dir)

    hashes = {}
    for p in sorted(final_dir.iterdir()):
        if p.is_file():
            hashes[p.name] = sha256_file(p)
    with open(final_dir / "adapter_sha256.json", "w") as hf:
        json.dump(hashes, hf, indent=2)

    print(f"TRAINING COMPLETE in {(time.time() - t_start)/60:.1f} min -> {final_dir}", flush=True)
    print("Adapter SHA-256:", json.dumps(hashes, indent=2), flush=True)


if __name__ == "__main__":
    main()
