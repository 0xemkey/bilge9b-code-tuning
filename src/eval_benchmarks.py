#!/usr/bin/env python3
"""
Deterministic, Execution-Based Benchmark Harness for BILGEM-AI/Bilge-9B-base
(Base vs QLoRA Tuned) with SHA-256 Artifact Provenance.

Benchmarks:
1. HumanEval (openai/openai_humaneval, 164 tasks, pass@1 greedy, sandboxed exec)
2. MBPP Sanitized (google-research-datasets/mbpp, 257 test tasks, 3-shot completion, pass@1 greedy)
3. TR-Python-Eval (data/tr_python_eval.jsonl, 30 Turkish-docstring Python tasks, pass@1 greedy)
4. ARC Challenge TR (malhajar/arc-tr, 1171 test tasks, log-likelihood acc & acc_norm)
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
REPO_ROOT = Path(os.environ.get("BILGE_REPO_ROOT", Path(__file__).resolve().parents[1]))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model_and_tokenizer(adapter_path: str | None = None):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        device_map={"": 0},
    )
    if adapter_path:
        print(f"Loading LoRA adapter from: {adapter_path}", flush=True)
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tok


def truncate_function_completion(text: str) -> str:
    """Truncate raw base-model completion after the target function body ends."""
    stop_markers = [
        "\ndef ",
        "\nclass ",
        "\nif __name__",
        "\nprint(",
        "\nassert ",
        "\n# Test",
        "\n# Example",
        "\n```",
    ]
    cut = len(text)
    for m in stop_markers:
        idx = text.find(m)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut]


def truncate_mbpp_completion(text: str) -> str:
    stop_markers = ['\n"""', "\n'''", "\n# Test", "\nassert ", "\n```", "\nprint("]
    cut = len(text)
    for m in stop_markers:
        idx = text.find(m)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut]


def run_python_code(code: str, timeout: float = 5.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip()
        return False, err[-300:]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as e:
        return False, str(e)[:300]
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def generate_batched(model, tok, prompts: list[str], batch_size: int = 8, max_new_tokens: int = 320) -> list[str]:
    outputs = []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
        input_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for row in gen:
            comp = tok.decode(row[input_len:], skip_special_tokens=True)
            outputs.append(comp)
        done = min(start + batch_size, len(prompts))
        if done % (batch_size * 4) == 0 or done == len(prompts):
            elapsed = time.time() - t0
            print(f"  generated {done}/{len(prompts)} ({elapsed:.1f}s)", flush=True)
    return outputs


def eval_humaneval(model, tok, out_dir: Path, tag: str, batch_size: int) -> dict:
    print(f"\n[HumanEval] Starting ({tag})...", flush=True)
    t0 = time.time()
    ds = load_dataset("openai/openai_humaneval", split="test")
    prompts = [row["prompt"] for row in ds]
    raw_comps = generate_batched(model, tok, prompts, batch_size=batch_size, max_new_tokens=320)

    passed = 0
    out_jsonl = out_dir / f"{tag}_humaneval.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row, raw in zip(ds, raw_comps):
            comp = truncate_function_completion(raw)
            full_code = row["prompt"] + comp + "\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
            ok, msg = run_python_code(full_code, timeout=5.0)
            if ok:
                passed += 1
            f.write(json.dumps({
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
                "passed": ok,
                "error": "" if ok else msg,
                "completion": comp,
            }, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    res = {
        "benchmark": "HumanEval",
        "total": len(ds),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / len(ds), 2),
        "elapsed_seconds": round(elapsed, 1),
        "jsonl": str(out_jsonl),
        "sha256": sha256_file(out_jsonl),
    }
    print(f"[HumanEval] {passed}/{len(ds)} = {res['pass_at_1']:.2f}% ({elapsed:.1f}s)", flush=True)
    return res


def eval_mbpp(model, tok, out_dir: Path, tag: str, batch_size: int) -> dict:
    print(f"\n[MBPP Sanitized] Starting ({tag})...", flush=True)
    t0 = time.time()
    ds_test = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    ds_prompt = load_dataset("google-research-datasets/mbpp", "sanitized", split="prompt")

    # Build deterministic 3-shot prefix from official prompt split (zero leakage with test)
    few_shot_parts = []
    for i in range(3):
        ex = ds_prompt[i]
        t0_assert = ex["test_list"][0] if ex["test_list"] else ""
        few_shot_parts.append(f'"""\n{ex["prompt"]}\n{t0_assert}\n"""\n{ex["code"].strip()}\n')
    prefix = "\n".join(few_shot_parts) + "\n"

    prompts = []
    for row in ds_test:
        t0_assert = row["test_list"][0] if row["test_list"] else ""
        prompts.append(prefix + f'"""\n{row["prompt"]}\n{t0_assert}\n"""\n')

    raw_comps = generate_batched(model, tok, prompts, batch_size=batch_size, max_new_tokens=320)

    passed = 0
    out_jsonl = out_dir / f"{tag}_mbpp.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row, raw in zip(ds_test, raw_comps):
            comp = truncate_mbpp_completion(raw)
            imports = "\n".join(row["test_imports"]) if row["test_imports"] else ""
            tests = "\n".join(row["test_list"])
            full_code = f"{imports}\n{comp}\n\n{tests}\n"
            ok, msg = run_python_code(full_code, timeout=5.0)
            if ok:
                passed += 1
            f.write(json.dumps({
                "task_id": row["task_id"],
                "passed": ok,
                "error": "" if ok else msg,
                "completion": comp,
            }, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    res = {
        "benchmark": "MBPP-Sanitized-3shot",
        "total": len(ds_test),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / len(ds_test), 2),
        "elapsed_seconds": round(elapsed, 1),
        "jsonl": str(out_jsonl),
        "sha256": sha256_file(out_jsonl),
    }
    print(f"[MBPP Sanitized] {passed}/{len(ds_test)} = {res['pass_at_1']:.2f}% ({elapsed:.1f}s)", flush=True)
    return res


def eval_tr_python(model, tok, out_dir: Path, tag: str, batch_size: int, tr_eval_path: Path) -> dict:
    print(f"\n[TR-Python-Eval] Starting ({tag})...", flush=True)
    t0 = time.time()
    tasks = [json.loads(line) for line in open(tr_eval_path, encoding="utf-8") if line.strip()]
    prompts = [t["prompt"] for t in tasks]
    raw_comps = generate_batched(model, tok, prompts, batch_size=batch_size, max_new_tokens=256)

    passed = 0
    out_jsonl = out_dir / f"{tag}_tr_python.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row, raw in zip(tasks, raw_comps):
            comp = truncate_function_completion(raw)
            full_code = row["prompt"] + comp + "\n" + row["test"] + "\n"
            ok, msg = run_python_code(full_code, timeout=5.0)
            if ok:
                passed += 1
            f.write(json.dumps({
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
                "passed": ok,
                "error": "" if ok else msg,
                "completion": comp,
            }, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    res = {
        "benchmark": "TR-Python-Eval",
        "total": len(tasks),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / len(tasks), 2),
        "elapsed_seconds": round(elapsed, 1),
        "jsonl": str(out_jsonl),
        "sha256": sha256_file(out_jsonl),
    }
    print(f"[TR-Python-Eval] {passed}/{len(tasks)} = {res['pass_at_1']:.2f}% ({elapsed:.1f}s)", flush=True)
    return res


def eval_arc_tr(model, tok, out_dir: Path, tag: str, batch_size: int = 4) -> dict:
    """Multiple-choice log-likelihood accuracy on malhajar/arc-tr (ARC-Challenge test, 1171 items)."""
    print(f"\n[ARC-Challenge-TR] Starting ({tag})...", flush=True)
    t0 = time.time()
    ds = load_dataset("malhajar/arc-tr", "ARC-Challenge", split="test")

    orig_side = tok.padding_side
    tok.padding_side = "right"

    pairs = []
    q_slices = []
    for idx, row in enumerate(ds):
        prefix = f"Soru: {row['question']}\nCevap:"
        prefix_ids = tok.encode(prefix, add_special_tokens=False)
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        start = len(pairs)
        for lbl, txt in zip(labels, texts):
            cont = " " + txt
            cont_ids = tok.encode(cont, add_special_tokens=False)
            if not cont_ids:
                cont_ids = [tok.eos_token_id]
            pairs.append((prefix_ids, cont_ids, len(cont.encode("utf-8"))))
        q_slices.append((idx, row["id"], row["answerKey"], labels, start, len(pairs)))

    scores_raw = []
    scores_norm = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        seqs = [p + c for p, c, _ in chunk]
        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_len), tok.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[i, : len(s)] = 1
        input_ids = input_ids.to("cuda")
        attn_mask = attn_mask.to("cuda")

        with torch.inference_mode():
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            for i, (p_ids, c_ids, byte_len) in enumerate(chunk):
                p_len = len(p_ids)
                c_len = len(c_ids)
                target = input_ids[i, p_len : p_len + c_len]
                sub_logits = logits[i, p_len - 1 : p_len - 1 + c_len].float()
                ll = -F.cross_entropy(sub_logits, target, reduction="sum").item()
                scores_raw.append(ll)
                scores_norm.append(ll / max(1, byte_len))
        del logits, input_ids, attn_mask

    tok.padding_side = orig_side

    correct_raw = 0
    correct_norm = 0
    out_jsonl = out_dir / f"{tag}_arc_tr.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for idx, qid, ans, labels, s, e in q_slices:
            r_slice = scores_raw[s:e]
            n_slice = scores_norm[s:e]
            pred_raw = labels[int(max(range(len(r_slice)), key=lambda k: r_slice[k]))]
            pred_norm = labels[int(max(range(len(n_slice)), key=lambda k: n_slice[k]))]
            ok_raw = pred_raw == ans
            ok_norm = pred_norm == ans
            correct_raw += int(ok_raw)
            correct_norm += int(ok_norm)
            f.write(json.dumps({
                "id": qid,
                "answerKey": ans,
                "pred_raw": pred_raw,
                "pred_norm": pred_norm,
                "correct_raw": ok_raw,
                "correct_norm": ok_norm,
            }, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    res = {
        "benchmark": "ARC-Challenge-TR",
        "total": len(ds),
        "correct_raw": correct_raw,
        "correct_norm": correct_norm,
        "acc": round(100.0 * correct_raw / len(ds), 2),
        "acc_norm": round(100.0 * correct_norm / len(ds), 2),
        "elapsed_seconds": round(elapsed, 1),
        "jsonl": str(out_jsonl),
        "sha256": sha256_file(out_jsonl),
    }
    print(f"[ARC-Challenge-TR] acc={res['acc']:.2f}% | acc_norm={res['acc_norm']:.2f}% ({elapsed:.1f}s)", flush=True)
    return res


def truncate_by_stops(text: str, stop_tokens: list[str]) -> str:
    cut = len(text)
    for m in stop_tokens:
        if not m:
            continue
        idx = text.find(m)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut]


def run_js_code(code: str, timeout: float = 5.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tf_path = tf.name
    try:
        proc = subprocess.run(["node", tf_path], capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip()
        return False, err[-300:]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as e:
        return False, str(e)[:300]
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def run_cpp_code(code: str, timeout: float = 8.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "main.cpp"
        exe = Path(td) / "main"
        src.write_text(code, encoding="utf-8")
        try:
            comp = subprocess.run(
                ["g++", "-std=c++17", "-O1", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            if comp.returncode != 0:
                return False, ("COMPILE: " + (comp.stderr or comp.stdout).strip())[-300:]
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
            if run.returncode == 0:
                return True, "ok"
            return False, ("RUN: " + (run.stderr or run.stdout or f"exit_{run.returncode}").strip())[-300:]
        except subprocess.TimeoutExpired:
            return False, "TimeoutExpired"
        except Exception as e:
            return False, str(e)[:300]


def eval_multiple(model, tok, out_dir: Path, tag: str, batch_size: int, lang: str) -> dict:
    cfg = f"humaneval-{lang}"
    print(f"\n[MultiPL-E {cfg}] Starting ({tag})...", flush=True)
    t0 = time.time()
    ds = load_dataset("nuprl/MultiPL-E", cfg, split="test")
    prompts = [row["prompt"] for row in ds]
    raw_comps = generate_batched(model, tok, prompts, batch_size=batch_size, max_new_tokens=320)

    passed = 0
    out_jsonl = out_dir / f"{tag}_multiple_{lang}.jsonl"
    runner = run_js_code if lang == "js" else run_cpp_code
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row, raw in zip(ds, raw_comps):
            comp = truncate_by_stops(raw, row["stop_tokens"])
            full_code = row["prompt"] + comp + "\n" + row["tests"] + "\n"
            ok, msg = runner(full_code)
            if ok:
                passed += 1
            f.write(json.dumps({
                "name": row["name"],
                "language": lang,
                "passed": ok,
                "error": "" if ok else msg,
                "completion": comp,
            }, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    res = {
        "benchmark": f"MultiPL-E-{cfg}",
        "total": len(ds),
        "passed": passed,
        "pass_at_1": round(100.0 * passed / len(ds), 2),
        "elapsed_seconds": round(elapsed, 1),
        "jsonl": str(out_jsonl),
        "sha256": sha256_file(out_jsonl),
    }
    print(f"[MultiPL-E {cfg}] {passed}/{len(ds)} = {res['pass_at_1']:.2f}% ({elapsed:.1f}s)", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, required=True, help="e.g. base or tuned_step1000")
    parser.add_argument("--adapter", type=str, default=None, help="Path to PEFT LoRA adapter dir")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--tr-eval", type=str, default=str(REPO_ROOT / "data" / "tr_python_eval.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--only", type=str, default="all", help="Comma-separated: humaneval,mbpp,tr_python,multiple_js,multiple_cpp,arc_tr or all")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_suites = ["humaneval", "mbpp", "tr_python", "multiple_js", "multiple_cpp", "arc_tr"]
    suites = set(all_suites if args.only == "all" else args.only.split(","))

    model, tok = load_model_and_tokenizer(args.adapter)
    summary_path = out_dir / f"{args.tag}_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "tag": args.tag,
            "model_id": MODEL_ID,
            "adapter": args.adapter,
            "quantization": "4bit-nf4-doublequant-fp16",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "benchmarks": {},
        }

    if "tr_python" in suites:
        summary["benchmarks"]["tr_python"] = eval_tr_python(model, tok, out_dir, args.tag, args.batch_size, Path(args.tr_eval))
    if "humaneval" in suites:
        summary["benchmarks"]["humaneval"] = eval_humaneval(model, tok, out_dir, args.tag, args.batch_size)
    if "mbpp" in suites:
        summary["benchmarks"]["mbpp"] = eval_mbpp(model, tok, out_dir, args.tag, args.batch_size)
    if "multiple_js" in suites:
        summary["benchmarks"]["multiple_js"] = eval_multiple(model, tok, out_dir, args.tag, args.batch_size, "js")
    if "multiple_cpp" in suites:
        summary["benchmarks"]["multiple_cpp"] = eval_multiple(model, tok, out_dir, args.tag, args.batch_size, "cpp")
    if "arc_tr" in suites:
        summary["benchmarks"]["arc_tr"] = eval_arc_tr(model, tok, out_dir, args.tag, batch_size=4)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSUMMARY SAVED: {summary_path} | sha256={sha256_file(summary_path)}", flush=True)


if __name__ == "__main__":
    main()
