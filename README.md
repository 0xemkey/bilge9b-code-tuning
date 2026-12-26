# Bilge-9B-Code-QLoRA: Transparent Permissive-Licensed Code Adaptation of BILGEM-AI/Bilge-9B-base

---

## Özet (Turkish Abstract)

Bu çalışma, TÜBİTAK BİLGEM tarafından özel Türkçe tokenizer ve sıfırdan ön-eğitim (pretraining) ile geliştirilen `BILGEM-AI/Bilge-9B-base` (9.0B parametre, `Qwen3ForCausalLM`) temel dil modelinin yazılım geliştirme ve algoritmik kodlama yeteneklerini **doğrudan ağırlık güncellemesi (4-bit NF4 QLoRA + paralel çoklu-T4 LoRA birleştirme)** ile artırmayı amaçlayan şeffaf ve tekrarlanabilir bir deneydir. Eğitim verisi olarak `common-pile/stackv2_edu_filtered` veri setinden **yalnızca izin verici (permissive) açık lisanslara** (MIT, Apache-2.0, BSD-2/3-Clause, ISC, CC0-1.0, Unlicense vb.) sahip, üretilmiş/vendor dosyaları elenmiş, Python tarafında AST doğrulamasından geçmiş ve SHA-1 ile tekilleştirilmiş kaynak kodları akış (streaming) yoluyla seçilerek Bilge-9B'nin yerel tokenizer'ı ile paketlenmiştir. Değerlendirme, harici bir RAG katmanı veya yapay/mock skor olmaksızın gerçek kod çalıştırmalı (execution-based `pass@1`) **HumanEval (Python)**, **MBPP Sanitized (Python)**, **TR-Python-Eval (Türkçe docstring → Python)**, **MultiPL-E (JavaScript & C++)** benchmarkları ve Türkçe genel muhakemede unutma (catastrophic forgetting) kontrolü için **ARC-Challenge-TR** üzerinde yapılmaktadır. Tüm veri blokları, lisans denetim raporları, ham soru-bazlı çıktılar ve LoRA ağırlıkları **SHA-256 doğrulama manifestosu** (`results/provenance_sha256.json`) ile kamuya açık biçimde doğrulanabilir kılınmıştır.

---

## Abstract (English)

This project is a transparent, reproducible coding-adaptation study of `BILGEM-AI/Bilge-9B-base` (9.0B parameters, `Qwen3ForCausalLM`, custom 144k Turkish-centric BPE tokenizer). Rather than adding an external retrieval/RAG layer, we directly update model weights across all 36 transformer layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) using 4-bit NF4 QLoRA continued pretraining and multi-T4 parallel LoRA adapter merging (Model Soup / TIES-Merging). Training data is streamed exclusively from `common-pile/stackv2_edu_filtered` under a strict permissive license allowlist (MIT, Apache-2.0, BSD-2/3-Clause, ISC, CC0-1.0, Unlicense, etc.), rejecting copyleft, unknown, generated, and vendor files, enforcing Python 3 AST validation, exact SHA-1 deduplication, and native Bilge-9B tokenization into fixed 1024-token `int32` blocks. Evaluation measures real execution-based `pass@1` across **HumanEval (Python)**, **MBPP Sanitized (Python)**, **TR-Python-Eval (Turkish docstring → Python)**, **MultiPL-E JavaScript (Node.js)**, and **MultiPL-E C++ (`g++ -std=c++17`)**, alongside **ARC-Challenge-TR** log-likelihood accuracy to monitor Turkish reasoning retention. Every dataset artifact, license audit, per-task benchmark output JSONL, and LoRA weight file is tracked via SHA-256 in `results/provenance_sha256.json`.

---

## 1. Experimental Proposal & Measured Abilities

| Ability | Benchmark | Tasks | Evaluation Protocol |
|---|---|---:|---|
| Python algorithmic reasoning & syntax | HumanEval (`openai/openai_humaneval`) | 164 | Sandboxed Python unit-test execution (`pass@1`, greedy) |
| Python problem solving & edge cases | MBPP Sanitized (`google-research-datasets/mbpp`) | 257 | Sandboxed Python assertion execution (`pass@1`, greedy) |
| Bilingual Turkish → Python coding | TR-Python-Eval (`data/tr_python_eval.jsonl`) | 30 | Turkish docstring → Python unit-test execution (`pass@1`, greedy) |
| Polyglot Web/JS coding | MultiPL-E (`nuprl/MultiPL-E`, `humaneval-js`) | 161 | `node` runtime test execution (`pass@1`, greedy) |
| Polyglot Systems/C++ coding | MultiPL-E (`nuprl/MultiPL-E`, `humaneval-cpp`) | 161 | `g++ -std=c++17 -O1` compile + test execution (`pass@1`, greedy) |
| Turkish general reasoning (forgetting check) | ARC-Challenge-TR (`malhajar/arc-tr`) | 1,171 | Zero-shot log-likelihood `acc` and byte-normalized `acc_norm` |

---

## 2. Dataset Selection, License Audit & Tokenization Pipeline

All data preparation is implemented in `src/prepare_data.py` with full reproducibility and zero copyleft/ambiguous licenses:

1. **Source**: `common-pile/stackv2_edu_filtered` (Common Pile v0.1 educational code subset, 95 gzipped JSONL shards).
   - Shard map verified via HTTP Range inspection:
     - `Python`: shards `73–84` (12 shards)
     - `JavaScript`: shards `50–64` (15 shards)
     - `C++`: shards `20–27` (8 shards)
     - `Go`: shards `34–37` (4 shards)
2. **Strict Permissive License Allowlist**:
   - Every record must satisfy `metadata.license_type == "permissive"` AND every entry in `metadata.detected_licenses` must belong to:
     `{MIT, MIT-0, Apache-2.0, BSD-2-Clause, BSD-3-Clause, BSD-2-Clause-Patent, ISC, CC0-1.0, Unlicense, 0BSD, Zlib, BSL-1.0, PSF-2.0, Python-2.0, NCSA, WTFPL}`.
   - All copyleft (GPL/LGPL/AGPL/MPL), unknown, or non-allowlisted licenses are rejected and logged in `license_audit.json`.
3. **Quality & Hygiene Filters**:
   - Reject `is_generated == True` and `is_vendor == True`.
   - Require educational score `int_score >= 3` and length `250 <= len(text) <= 20,000` chars.
   - Exact content SHA-1 deduplication.
   - For Python files: require valid Python 3 AST parsing (`ast.parse`) containing at least one function or class definition.
4. **Native Tokenization & Packing**:
   - Uses `BILGEM-AI/Bilge-9B-base` native tokenizer (`vocab_size = 144,000`, `eos_token_id = 1`, `<|im_end|>`).
   - Encodes raw source with `add_special_tokens=False`, appends `eos_token_id`, packs into contiguous `seq_len = 1024` blocks, and serializes as `int32` NumPy arrays (`train_blocks.npy`, `val_blocks.npy`).
   - Observed fertility on `data/py1` (`shards 73–78`, 15.36M train + 262k val tokens): **3.9261 chars/token** across 17,299 accepted files (MIT: 12,169; Apache-2.0: 2,816; BSD-3-Clause: 1,134; BSD-2-Clause: 406; Unlicense: 225; CC0-1.0: 111; etc.).

---

## 3. Tuning Method & Parallel Multi-T4 Architecture

Training is implemented in `src/train_qlora.py` and adapter merging in `src/merge_adapters.py`:

- **Base Quantization**: 4-bit NF4 with double quantization and FP16 compute (`BitsAndBytesConfig`), gradient checkpointing enabled.
- **LoRA Configuration**: rank `r = 32`, `alpha = 64`, `dropout = 0.05`, applied to all 7 linear projections per layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Optimizer & Schedule**: `bitsandbytes.optim.PagedAdamW8bit`, cosine LR schedule with warmup, effective batch size `8,192` tokens/step (`seq_len = 1024`, `grad_accum = 8`).
- **Multi-T4 Adapter Specialization & Merging**: Independent LoRA adapters trained on disjoint permissive shards (`Python Core`, `Python Extended`, `Polyglot C++/JS/Go`) are combined via `peft` weighted adapter merging (`linear` / `ties` / `dare_ties`) and compared individually and merged against the base model.

---

## 4. Benchmark Results (Base vs Tuned)

> All metrics below are directly measured on NVIDIA Tesla T4 (15 GiB) with deterministic greedy decoding (`do_sample=False`). Unfinished cells are explicitly marked and will be updated as runs complete.

| Model / Adapter | HumanEval (Py, 164) | MBPP Sanitized (Py, 257) | TR-Python-Eval (TR→Py, 30) | MultiPL-E JS (161) | MultiPL-E C++ (161) | ARC-Challenge-TR (1,171 `acc` / `acc_norm`) |
|---|---:|---:|---:|---:|---:|---:|
| **Base (`Bilge-9B-base`, 4-bit NF4)** | `0.00%` (0/164) | *Running* | `0.00%` (0/30) | *Queued* | *Queued* | `34.93%` / `38.51%` |
| **LoRA-Py1 (T4 #1)** | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| **LoRA-Py2 (T4 #2)** | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| **LoRA-Poly (T4 #3)** | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| **Merged LoRA** | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

*Note on Base Coding Diagnostic*: Independent single-sample (`batch_size=1`) verification in both 4-bit FP16 and 4-bit FP32 confirmed that `Bilge-9B-base` genuinely struggles with raw Python function completion out of the box (indentation/syntax drift) while retaining strong Turkish reasoning (`38.51%` `acc_norm` on ARC-Challenge-TR).

---

## 5. Cryptographic Provenance (SHA-256)

To guarantee zero mocked results and full auditability, `src/provenance.py` hashes all source scripts, evaluation tasks, license audits, packed token arrays, per-task benchmark JSONL files, and adapter weights into `results/provenance_sha256.json`.

Verify locally:
```bash
python src/provenance.py --verify
```

---

## 6. Repository Structure

```text
├── README.md                  # Bilingual abstract + full experiment documentation
├── HF_MODEL_CARD.md           # Hugging Face Model & Data Card (0xemkey/Bilge-9B-Code-QLoRA)
├── LICENSE                    # Project code license (respecting upstream Bilge & Common Pile licenses)
├── requirements.txt           # Reproducible Python dependencies
├── data/
│   ├── tr_python_eval.jsonl   # Deterministic 30-task Turkish docstring → Python benchmark
│   └── py1/license_audit.json # Full license & filter provenance for shards 73–78
├── results/
│   ├── base_summary.json      # Measured baseline metrics
│   ├── base_*.jsonl           # Raw per-task generations & execution verdicts
│   └── provenance_sha256.json # Cryptographic SHA-256 manifest
└── src/
    ├── prepare_data.py        # Streaming permissive filter, AST check, native tokenizer & int32 packer
    ├── build_tr_eval.py       # Generator + verifier for TR-Python-Eval
    ├── eval_benchmarks.py     # Execution-based evaluator (HumanEval, MBPP, TR-Python, MultiPL-E JS/C++, ARC-TR)
    ├── train_qlora.py         # 4-bit NF4 QLoRA trainer with per-step telemetry & validation PPL
    ├── merge_adapters.py      # Linear / TIES / DARE-TIES LoRA adapter merger
    └── provenance.py          # SHA-256 manifest generator & verifier
```

---

## 7. Licensing & Attribution

- **Base Model**: `BILGEM-AI/Bilge-9B-base` is governed by the TÜBİTAK BİLGEM Bilge Community License. Base weights are not redistributed in this repository.
- **Training Data**: Streamed exclusively from `common-pile/stackv2_edu_filtered` under verified permissive open-source licenses (MIT, Apache-2.0, BSD-2/3-Clause, ISC, CC0-1.0, Unlicense, etc.); per-shard license distributions and sample provenance are recorded in `license_audit.json`.
- **Project Code & Adapters**: Provided under this repository's `LICENSE`.
