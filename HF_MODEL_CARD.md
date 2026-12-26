---
language:
- tr
- en
library_name: peft
base_model: BILGEM-AI/Bilge-9B-base
datasets:
- common-pile/stackv2_edu_filtered
tags:
- code
- qlora
- turkish
- qwen3
- bilge-9b
- common-pile
- reproducible
license: other
---

# Bilge-9B-Code-QLoRA (Model & Data Card)

## Özet (Turkish Abstract)

`0xemkey/Bilge-9B-Code-QLoRA`, TÜBİTAK BİLGEM'in `BILGEM-AI/Bilge-9B-base` (9.0B, `Qwen3ForCausalLM`) modeli üzerinde **yalnızca izin verici (permissive) açık lisanslı** `common-pile/stackv2_edu_filtered` kaynak kodlarıyla gerçekleştirilen 4-bit NF4 QLoRA kodlama adaptasyon çalışmasının model ve veri kartıdır. Veri seçimi, lisans denetimi, AST doğrulaması, SHA-1 tekilleştirme, yerel Bilge-9B tokenizasyonu ve gerçek kod çalıştırmalı (`pass@1`) ön/son benchmark ölçüm süreci tamamen şeffaf olup tüm çıktılar **SHA-256** özetleriyle doğrulanabilir durumdadır.

## Abstract (English)

`0xemkey/Bilge-9B-Code-QLoRA` is a transparent 4-bit NF4 QLoRA code-adaptation of `BILGEM-AI/Bilge-9B-base` (9.0B, `Qwen3ForCausalLM`) trained exclusively on strictly permissive-licensed source code streamed from `common-pile/stackv2_edu_filtered`. This card documents the dataset selection, license verification pipeline, native tokenization/packing procedure, pre-tuning baseline benchmarks, and post-tuning execution-based `pass@1` results, with full SHA-256 provenance across all artifacts.

---

## 1. Dataset Selection, License Verification & Tokenization Pipeline

- **Source Dataset**: [`common-pile/stackv2_edu_filtered`](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered) (Common Pile v0.1, Kandpal et al. 2025).
- **Strict Permissive License Allowlist**:
  - Enforced `metadata.license_type == "permissive"` AND every element of `metadata.detected_licenses` in:
    `MIT`, `MIT-0`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `BSD-2-Clause-Patent`, `ISC`, `CC0-1.0`, `Unlicense`, `0BSD`, `Zlib`, `BSL-1.0`, `PSF-2.0`, `Python-2.0`, `NCSA`, `WTFPL`.
  - Copyleft (GPL/LGPL/AGPL/MPL), unknown, generated (`is_generated=True`), and vendored (`is_vendor=True`) files are deterministically excluded.
- **Quality & Deduplication**:
  - Educational score `int_score >= 3`, character length `[250, 20000]`.
  - Exact SHA-1 content deduplication.
  - Python 3 AST validation (`ast.parse`) requiring at least one function or class definition.
- **Tokenization & Type Conversion**:
  - Native `BILGEM-AI/Bilge-9B-base` tokenizer (`vocab_size=144,000`, `eos_token_id=1`).
  - Encoded with `add_special_tokens=False` + appended `eos_token_id`, concatenated into fixed `seq_len=1024` blocks, and stored as `int32` NumPy arrays (`train_blocks.npy`, `val_blocks.npy`).
  - Audited `py1` split (`shards 73–78`): 42,041 scanned → 17,299 accepted Python files → **15,360,000 train tokens + 262,144 validation tokens** (`3.9261 chars/token`).

---

## 2. Pre-Tuning Baseline Benchmarks (`BILGEM-AI/Bilge-9B-base`, 4-bit NF4)

| Benchmark | Tasks | Metric | Base Score | Raw Output SHA-256 (first 16 hex) |
|---|---:|---|---:|---|
| HumanEval (Python) | 164 | `pass@1` | `0.00%` (0/164) | `9b667a3f092259fa` |
| MBPP Sanitized (Python) | 257 | `pass@1` | `0.00%` (0/257) | `e49f160f8f5869d1` |
| TR-Python-Eval (TR→Python) | 30 | `pass@1` | `0.00%` (0/30) | `bcd11887a4c46951` |
| MultiPL-E JavaScript | 161 | `pass@1` | `0.62%` (1/161) | `1a1f89d9a9a893e1` |
| MultiPL-E C++ | 161 | `pass@1` | `1.24%` (2/161) | `043a0d40c10e94c0` |
| ARC-Challenge-TR (Turkish) | 1,171 | `acc` / `acc_norm` | `34.93%` / `38.51%` | `5b7fa187a71b14c3` |

---

## 3. Post-Tuning Results

*Training has not yet completed. This section will be populated with actual measured post-tuning `pass@1` and `ARC-Challenge-TR` scores along with SHA-256 hashes of every adapter and raw JSONL file upon completion.*

---

## 4. Reproducibility & Source Code

- Full training, data-auditing, evaluation, merging, and SHA-256 verification scripts live in the companion repository: [`0xemkey/bilge9b-code-tuning`](https://github.com/0xemkey/bilge9b-code-tuning).
- Base model weights remain subject to the TÜBİTAK BİLGEM Bilge Community License.
