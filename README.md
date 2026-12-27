# Bilge-9B-Code-QLoRA — Transparent Coding Adaptation of `BILGEM-AI/Bilge-9B-base`

> **Private Research Release** — All training data filters, license audits, raw execution-based benchmark logs, and SHA-256 provenance manifests are included with zero synthetic or mocked scores. Given access to the gated base model (`BILGEM-AI/Bilge-9B-base`), the upstream dataset (`common-pile/stackv2_edu_filtered`), the generated training artifacts, and compatible CUDA hardware, the training and evaluation pipeline is reproducible end-to-end.

---

## Özet (Türkçe Abstract)

Bu proje, Türkçe odaklı sıfırdan eğitilmiş açık kaynaklı temel dil modeli **`BILGEM-AI/Bilge-9B-base`** (`Qwen3ForCausalLM`, ~9B parametre, 144k Türkçe-uyumlu BPE sözlüğü) üzerinde, modelin Türkçe muhakeme yeteneğini bozmadan çoklu dil kodlama performansını artırmaya yönelik şeffaf bir **6× Tesla T4 paralel QLoRA + LoRA Merging** deneyini sunar (gated temel model, kaynak veri seti, üretilen eğitim artefact'leri ve uyumlu CUDA donanımı sağlandığında eğitim ve değerlendirme pipeline'ı tekrarlanabilir). Eğitim verisi yalnızca **`common-pile/stackv2_edu_filtered`** içinden, katı permissive lisans beyaz listesi (MIT, Apache-2.0, BSD, ISC, CC0, Unlicense vb.; sıfır copyleft, sıfır üretilmiş/vendor dosya) ve AST/yapısal doğrulama ile süzülmüş **32.77M benzersiz Stage-1 kod tokenı** (Python, C++, JavaScript, Go, TypeScript) ve **30,400** benchmark-sızıntısız Stage-2 fonksiyon tamamlama örneğinden oluşur.

Ayrıca, `BILGEM-AI/Bilge-9B-base`'in varsayılan `generation_config.json` dosyasında gömülü gelen **`repetition_penalty=1.1`** ayarının kod üretiminde girinti (`    `) ve parametre isimlerini cezalandırarak üretimi bozduğu tespit edilmiş; tüm çalıştırmalı değerlendirmeler gerçek deterministik greedy decoding (**`repetition_penalty=1.0`**) altında yeniden doğrulanmıştır. 6× T4 birleşik adaptörü (**`lora_merged_6t4`**, SHA-256: `5ec8d55974987a92...`), taban modele kıyasla **HumanEval'da `+3.05` puan** (`25.61% → 28.66%`), **MBPP Sanitized'da `+5.45` puan** (`35.41% → 40.86%`), **MultiPL-E JavaScript'te `+1.24` puan** (`21.12% → 22.36%`), **MultiPL-E C++'ta `+3.73` puan** (`19.25% → 22.98%`) ve Türkçe muhakeme testi **ARC-Challenge-TR'de `+1.97` puan** (`38.51% → 40.48%` `acc_norm`) artış sağlamış; ayrıca çoklu dil Stage-2 adaptörü (`lora_sft_poly_jscpp`) Türkçe→Python (`TR-Python-Eval`) testinde **`73.33% → 83.33%` (`+10.00` puan)** ve HumanEval'da **`29.88%` (`+4.27` puan)** skoruna ulaşmıştır. Tüm veri blokları, lisans denetimleri, ham benchmark çıktıları ve LoRA ağırlıkları SHA-256 manifestosu ile doğrulanabilir.

---

## Abstract (English)

This project presents a transparent **6× Tesla T4 parallel QLoRA + LoRA Merging** coding adaptation of **`BILGEM-AI/Bilge-9B-base`** (`Qwen3ForCausalLM`, ~9B parameters, 144,000-token Turkish-optimized BPE vocabulary), targeting measurable execution-based coding gains across Python, JavaScript, C++, and Turkish-prompted Python while preserving Turkish reasoning (`ARC-Challenge-TR`). The training and evaluation pipeline is reproducible given access to the gated base model, the upstream dataset, the generated training artifacts, and compatible CUDA hardware. All training data is streamed exclusively from **`common-pile/stackv2_edu_filtered`** under a strict 16-license permissive allowlist (MIT, Apache-2.0, BSD, ISC, CC0, Unlicense, etc.; zero copyleft, zero generated/vendor files) with SHA-1 deduplication and zero-leakage benchmark entry-point filtering, comprising **32.77M unique Stage-1 continued-pretraining tokens** across 4× T4 workers (Python, C++, JS, Go, TypeScript) and **30,400 Stage-2 function-completion SFT examples** across 3 runs.

During evaluation, we uncovered a critical reproducibility artifact: `BILGEM-AI/Bilge-9B-base` ships with `repetition_penalty=1.1` in its Hugging Face `generation_config.json`, which penalizes 4-space Python indentation and parameter name reuse during code generation. Overriding to true deterministic greedy decoding (`repetition_penalty=1.0`) restores coherent generation for both base and tuned models. On the complete 6-benchmark execution-based suite, our 6-T4 merged adapter (**`lora_merged_6t4`**, SHA-256: `5ec8d55974987a92...`) improves over the base model on **5 of 6 benchmarks simultaneously**: **HumanEval `+3.05 pp`** (`25.61% → 28.66%`), **MBPP Sanitized `+5.45 pp`** (`35.41% → 40.86%`), **MultiPL-E JavaScript `+1.24 pp`** (`21.12% → 22.36%`), **MultiPL-E C++ `+3.73 pp`** (`19.25% → 22.98%`), and **ARC-Challenge-TR `+1.97 pp` `acc_norm`** (`38.51% → 40.48%`, confirming zero catastrophic forgetting). Furthermore, our polyglot Stage-2 adapter (`lora_sft_poly_jscpp`) achieves **`83.33%` (`+10.00 pp`)** on `TR-Python-Eval` and **`29.88%` (`+4.27 pp`)** on `HumanEval`. Every dataset audit, raw JSONL completion log, summary, and adapter weight is cryptographically verifiable via `results/provenance_sha256.json`.

---

## 1. Experimental Results & Comparison Table

All generation benchmarks below were evaluated with deterministic greedy decoding (`do_sample=False`, `repetition_penalty=1.0`, `temperature=None`, `top_p=None`) in 4-bit NF4 (`bnb_4bit_compute_dtype=float16`) with isolated subprocess execution and timeouts (`python -I`, `node`, `g++ -std=c++17`). `ARC-Challenge-TR` uses log-likelihood scoring (`batch_size=4`).

| Model / Adapter | HumanEval (Py, 164) | MBPP Sanitized (Py, 257) | TR-Python-Eval (TR→Py, 30) | MultiPL-E JS (161) | MultiPL-E C++ (161) | ARC-Challenge-TR (1,171) `acc` / `acc_norm` |
|---|---:|---:|---:|---:|---:|---:|
| **Base (`Bilge-9B-base`, 4-bit NF4)** | `25.61%` (42/164) | `35.41%` (91/257) | `73.33%` (22/30) | `21.12%` (34/161) | `19.25%` (31/161) | `34.93%` / `38.51%` |
| **Stage-1 `lora_py1`** (8.19M Py CPT) | `26.22%` (43/164) | `38.91%` (100/257) | `73.33%` (22/30) | **`23.60%`** (38/161) | `22.36%` (36/161) | `34.93%` / `38.34%` |
| **Stage-2 `lora_py1_sft`** (8k Py SFT) | `25.00%` (41/164) | `38.91%` (100/257) | `76.67%` (23/30) | `19.25%` (31/161) | `20.50%` (33/161) | `34.84%` / `39.45%` |
| **Stage-2 `lora_sft_py_deep`** (12.8k Py SFT) | `26.83%` (44/164) | `38.13%` (98/257) | `70.00%` (21/30) | — | — | `34.59%` / `39.97%` |
| **Stage-2 `lora_sft_poly_jscpp`** (9.6k JS+C++ SFT) | **`29.88%`** (49/164) | — | **`83.33%`** (25/30) | `21.12%` (34/161) | `19.25%` (31/161) | `35.18%` / `39.37%` |
| **`lora_merged_6t4` (6× T4 Merged)** | **`28.66%`** (47/164) | **`40.86%`** (105/257) | `70.00%` (21/30) | **`22.36%`** (36/161) | **`22.98%`** (37/161) | **`35.10%` / `40.48%`** |
| **Delta (`lora_merged_6t4` − Base)** | **`+3.05 pp`** (`+11.9%` rel) | **`+5.45 pp`** (`+15.4%` rel) | `-3.33 pp` (−1 task) | **`+1.24 pp`** (`+5.9%` rel) | **`+3.73 pp`** (`+19.4%` rel) | **`+0.17` / `+1.97 pp`** |

### Key Finding: `Bilge-9B-base` Default `repetition_penalty=1.1`

`BILGEM-AI/Bilge-9B-base` ships with `"repetition_penalty": 1.1` in its Hugging Face `generation_config.json`. During initial evaluation without overriding `repetition_penalty`, both base and tuned models scored `0.00%` on Python benchmarks because `repetition_penalty=1.1` penalizes reusing prompt tokens—specifically 4-space indentation (`    `) and function parameter identifiers. Setting `repetition_penalty=1.0` in `src/eval_benchmarks.py` (commit `c1c9aea`) resolved this cleanly across all models. Both pre-fix (`results/base_*.jsonl`) and post-fix (`results/base_greedy_*.jsonl`) logs are preserved for full transparency.

---

## 2. Parallel 6× T4 Training Architecture & Adapters

All adapters use 4-bit NF4 QLoRA (`double_quant=True`, FP16 compute, gradient checkpointing, `PagedAdamW8bit`, cosine LR schedule, `r=32`, `alpha=64`, `dropout=0.05`, all 7 linear projections `q/k/v/o/gate/up/down`, 94,371,840 trainable parameters = `1.034%` of 9.13B) on the native `Bilge-9B-base` tokenizer (no vocabulary resizing, preserving Turkish morphology).

| Worker | Adapter | Stage & Data (100% Permissive Common Pile) | Steps / Volume | Val PPL (`Step 0 → Final`) | `adapter_model.safetensors` SHA-256 |
|---|---|---|---|---|---|
| T4 #1 | `lora_py1` | Stage-1 CPT: Python shards `73–78` | 1,000 steps (8.19M tok) | `4.49 → 3.95` (`-12.0%`) | `7333c3e7c681ebf3...` |
| T4 #2 | `lora_py2` | Stage-1 CPT: Python shards `79–84` (disjoint) | 1,000 steps (8.19M tok) | `4.31 → 3.80` (`-11.9%`) | `64b49c8f401c9752...` |
| T4 #3 | `lora_poly` | Stage-1 CPT: C++ `20–27` + JS `50–57` | 1,000 steps (8.19M tok) | `4.20 → 3.60` (`-14.3%`) | `3d6ba1d5eee71734...` |
| T4 #4 | `lora_poly2` | Stage-1 CPT: Go `34–37` + TS `91–94` + JS `58–64` | 1,000 steps (8.19M tok) | `4.25 → 3.58` (`-15.8%`) | `fd396805cd247024...` |
| T4 #1 | `lora_py1_sft` | Stage-2 SFT (from `lora_py1`): Python functions | 500 steps (8,000 funcs) | `3.78 → 3.43` (`-9.3%`) | `692ef56912504e3e...` |
| T4 #5 | `lora_sft_py_deep` | Stage-2 SFT (from `lora_py1`): Python functions | 800 steps (12,800 funcs) | `3.47 → 3.24` (`-6.6%`) | `e9181d7fe492df9d...` |
| T4 #6 | `lora_sft_poly_jscpp` | Stage-2 SFT: JS `50–64` + C++ `20–27` functions | 600 steps (9,600 funcs) | `3.76 → 3.04` (`-19.1%`) | `5b99192535dfdca5...` |
| **Merged** | **`lora_merged_6t4`** | **Linear LoRA Merge** (`0.35` py_deep + `0.25` poly_sft + `0.15` py2 + `0.15` poly + `0.10` poly2) | **~40M total tokens** | **Evaluated on 6/6 suites** | **`5ec8d55974987a92...`** |

All 8 adapters and their audit/training logs are hosted privately at [0xemkey/Bilge-9B-Code-QLoRA](https://huggingface.co/0xemkey/Bilge-9B-Code-QLoRA).

---

## 3. Dataset Selection, Strict Licensing & Tokenization Pipeline

1. **Source**: `common-pile/stackv2_edu_filtered` streamed directly via Hugging Face `datasets` (`streaming=True`).
2. **Strict Permissive Allowlist** (`src/prepare_data.py`, `src/prepare_func_sft.py`):
   - `metadata.license_type == "permissive"`
   - Every license in `metadata.detected_licenses` must be in: `{MIT, MIT-0, Apache-2.0, BSD-2-Clause, BSD-3-Clause, BSD-2-Clause-Patent, ISC, CC0-1.0, Unlicense, 0BSD, Zlib, BSL-1.0, PSF-2.0, Python-2.0, NCSA, WTFPL}`
   - Rejects all copyleft (GPL/LGPL/AGPL), unknown/unlicensed, `is_generated == True`, and `is_vendor == True` files.
3. **Quality, Zero-Leakage & Deduplication**:
   - Exact SHA-1 content deduplication.
   - Python Stage-1 requires valid Python 3 AST with at least one `def`/`class`.
   - Python Stage-2 extracts top-level documented functions with 4-space indented bodies and excludes all **447** HumanEval, MBPP, and TR-Python-Eval entry points.
   - JS/C++ Stage-2 excludes all **172** MultiPL-E `humaneval-js` and `humaneval-cpp` entry points.
4. **Native Tokenization & Packing**:
   - Uses `BILGEM-AI/Bilge-9B-base` native BPE tokenizer (`vocab=144,000`, `eos_token_id=1`).
   - Stage-1 packs tokenized files + `<|im_end|>` into contiguous `int32` `[N, 1024]` blocks (`~3.93 chars/token`).
   - Stage-2 masks prompt tokens with `-100` so cross-entropy loss is computed strictly on executable function body tokens + `<|im_end|>`.

---

## 4. CPU Sanity Check (Clean Clone, No GPU Required) & Full Reproduction

### CPU Sanity Check (No GPU, No Model Download)

On any fresh clone, you can verify syntax, unit tests, and repository SHA-256 provenance entirely on CPU without a GPU, Hugging Face token, or downloaded model weights:

```bash
# Minimal CPU-only setup (CI default — no CUDA/PyTorch install required):
python -m pip install -r requirements-dev.txt
python -m compileall -q src tests
pytest -q
python src/provenance.py --verify
```

If you are setting up the full environment (including training/eval dependencies):

```bash
python -m compileall -q src
python -m pip install -r requirements.txt pytest
pytest -q
python src/provenance.py --verify
```

**Important distinctions:**
- **CPU checks do not run model training or inference** — `tests/test_core.py` exercises license filtering, AST extraction, benchmark leakage exclusion, SFT prompt masking, completion truncation, path portability, provenance verification, and a mocked evaluator.
- **Full QLoRA training and benchmark reproduction require a CUDA GPU** (tested on 6× NVIDIA Tesla T4 15 GB VRAM).
- **External artifacts outside Git**: Checkpoints, LoRA adapter weights, and packed `.npy` dataset blocks are not stored in Git. `results/provenance_sha256.json` separates **`repository_files`** (strictly checked; missing/mismatched files exit non-zero) from **`external_artifacts`** (reported as an informational message when absent on a clean clone).
- **`--strict` provenance mode**: Run `python src/provenance.py --verify --strict` to require every external artifact (checkpoints, adapters, packed `.npy` blocks) to also be present locally and match its SHA-256 hash.

### Evaluator Execution Safety Notice

`src/eval_benchmarks.py` executes model-generated code via local subprocesses (`python -I`, `node`, `g++ -std=c++17`) with wall-clock timeouts. **This is not a hardened security sandbox** and does not isolate filesystem, network, or host resources against arbitrary untrusted code. Always run execution-based evaluation inside an isolated container or ephemeral VM without sensitive credentials mounted.

*Optional Linux hardening design note*: When running untrusted completions on Linux, you can pass a `preexec_fn` to `subprocess.run` using Python's `resource.setrlimit` to cap CPU time (`RLIMIT_CPU`), virtual address space (`RLIMIT_AS`), file size (`RLIMIT_FSIZE`), and child process count (`RLIMIT_NPROC`), combined with `--network=none` and read-only rootfs in Docker.

### Where Weights Live & Full Pipeline Reproduction

Base model weights, trained LoRA adapter weights, and packed `.npy` data blocks are **not stored in this Git repository**:

- **Base model**: Accept the gated license at [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) and export `HF_TOKEN`.
- **Trained LoRA adapters**: Download from the private Hugging Face repo [0xemkey/Bilge-9B-Code-QLoRA](https://huggingface.co/0xemkey/Bilge-9B-Code-QLoRA) (e.g., `adapters/lora_merged_6t4/`), or regenerate them from `common-pile/stackv2_edu_filtered` using `src/prepare_data.py`, `src/train_qlora.py`, `src/prepare_func_sft.py`, `src/train_func_sft.py`, and `src/merge_adapters.py`.
- **Dependencies**:
  - `requirements-dev.txt`: CPU-only test dependency (`pytest>=8.0.0`) used by GitHub Actions CI.
  - `requirements.txt`: Minimum compatible training/evaluation bounds.
  - `requirements-lock.txt`: Exact tested versions from the 6× T4 environment.
  - `Dockerfile` & `configs/accelerate_1gpu.yaml`: Container and single-GPU FP16 Accelerate reference config.

```bash
# Re-run deterministic greedy evaluation (requires GPU + downloaded adapter + HF_TOKEN)
python3 src/eval_benchmarks.py \
  --tag lora_merged_6t4 \
  --adapter checkpoints/lora_merged_6t4 \
  --only tr_python,humaneval,mbpp,multiple_js,multiple_cpp,arc_tr \
  --batch-size 8

# Reproduce the 6-T4 LoRA merge (requires all 5 component adapters under checkpoints/)
python3 src/merge_adapters.py \
  --adapters checkpoints/lora_sft_py_deep/final checkpoints/lora_sft_poly_jscpp/final \
             checkpoints/lora_py2/final checkpoints/lora_poly/final checkpoints/lora_poly2/final \
  --weights 0.35 0.25 0.15 0.15 0.10 \
  --method linear \
  --out-dir checkpoints/lora_merged_6t4
```

---

## 5. Repository Structure

```text
bilge9b-code-tuning/
├── README.md                    # Bilingual abstract + full technical report & results
├── HF_MODEL_CARD.md             # Bilingual Hugging Face model/data card
├── LICENSE                      # MIT Non-Commercial License (MIT-NC)
├── Dockerfile                   # Reproducible CUDA + Python 3.11 + Node/g++ container
├── requirements.txt             # Minimum dependency bounds
├── requirements-dev.txt         # CPU-only test dependencies (pytest)
├── requirements-lock.txt        # Exact pinned versions verified on 6x Tesla T4
├── configs/
│   └── accelerate_1gpu.yaml     # Reference single-GPU FP16 Accelerate configuration
├── .github/workflows/ci.yml     # CPU CI (compileall + pytest + provenance --verify)
├── src/
│   ├── prepare_data.py          # Streaming permissive license filter + native tokenizer packing
│   ├── prepare_func_sft.py      # Zero-leakage AST function-completion SFT extractor
│   ├── build_tr_eval.py         # Deterministic 30-task TR-Python-Eval generator
│   ├── train_qlora.py           # 4-bit NF4 QLoRA Stage-1 trainer
│   ├── train_func_sft.py        # 4-bit NF4 QLoRA Stage-2 function-body SFT trainer
│   ├── merge_adapters.py        # Multi-adapter linear/TIES LoRA merger with manifest
│   ├── eval_benchmarks.py       # 6-suite execution-based evaluator (repetition_penalty=1.0)
│   └── provenance.py            # Split repo/external SHA-256 manifest builder & verifier
├── tests/
│   └── test_core.py             # CPU-only unit tests (license, AST, SFT mask, truncate, provenance, mock eval)
├── audits/                      # Per-shard permissive license audit JSONs
├── data/                        # License audits & TR-Python-Eval benchmark (no .npy in Git)
└── results/                     # Raw JSONL outputs, summaries, training logs & SHA-256 manifest
```

---

## 6. Licensing & Usage Notice

- **Code & LoRA Adapters in this Repository**: **MIT Non-Commercial License (`MIT-NC`)** — see [`LICENSE`](LICENSE). Permitted for **non-commercial research and educational purposes only**; commercial use of the code, trained LoRA adapters, or derivative works is prohibited without prior written permission from the copyright holder.
- **Base Model (`BILGEM-AI/Bilge-9B-base`)**: Base model weights are **not** included or redistributed in this repository. They remain governed separately by the **TÜBİTAK Bilge Community License Agreement (`bilge-community-1.0`)** at [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base).
- **Training Data Subsets (`common-pile/stackv2_edu_filtered`)**: Remain subject to their respective permissive SPDX licenses (`MIT`, `Apache-2.0`, `BSD-*`, `ISC`, `CC0-1.0`, `Unlicense`, etc.), as recorded in `audits/*_license_audit.json`.
