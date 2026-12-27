---
base_model: BILGEM-AI/Bilge-9B-base
library_name: peft
tags:
  - qlora
  - lora
  - code
  - turkish
  - bilge-9b
  - qwen3
  - common-pile
  - model-merging
language:
  - tr
  - en
license: other
license_name: mit-nc
license_link: LICENSE
datasets:
  - common-pile/stackv2_edu_filtered
---

# 0xemkey-Code-Bilge-9B-QLoRA

**Transparent, License-Audited Coding Adaptation of [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) via 6× Tesla T4 Parallel QLoRA & LoRA Merging**

**Built with Bilge** (*Bilge ile geliştirilmiştir*) — [https://bilge.gov.tr/license](https://bilge.gov.tr/license). Independent community fine-tuning project; not affiliated with, endorsed, or certified by TÜBİTAK or TÜBİTAK BİLGEM.

---

## Özet (Türkçe Abstract)

Bu Hugging Face projesi, Türkçe odaklı açık kaynaklı **`BILGEM-AI/Bilge-9B-base`** temel modelinin Türkçe muhakeme yeteneğini koruyarak farklı dillerde kod yazma performansını artırmak amacıyla **6× Tesla T4** GPU üzerinde paralel eğittiğim 4-bit NF4 QLoRA adaptörlerini ve bunların birleşimi olan **`adapters/lora_merged_6t4/`** ağırlıklarını barındırır. Eğitim verisinin tamamını yalnızca `common-pile/stackv2_edu_filtered` içinden katı izin verici (permissive) lisans beyaz listesi (MIT, Apache-2.0, BSD, ISC, CC0, Unlicense vb.; sıfır copyleft, sıfır otomatik üretilmiş veya vendor dosya) ile süzerek **32,77 milyon benzersiz Stage-1 kod tokenı** ve test setlerine sızıntı içermeyen **30.400** Stage-2 fonksiyon tamamlama örneği oluşturdum.

Deterministik greedy decoding (**`repetition_penalty=1.0`**; temel modelin varsayılan `repetition_penalty=1.1` ayarının kod üretimindeki girinti ve parametre tekrarı bozulmasını engellemek için gereklidir) altında, 6× T4 birleşik adaptörüm (**`lora_merged_6t4`**) taban modele kıyasla **6 testin 5'inde aynı anda artış** sağladı: **HumanEval `+3,05` puan** (`%25,61 → %28,66`), **MBPP Sanitized `+5,45` puan** (`%35,41 → %40,86`), **MultiPL-E JavaScript `+1,24` puan** (`%21,12 → %22,36`), **MultiPL-E C++ `+3,73` puan** (`%19,25 → %22,98`) ve **ARC-Challenge-TR `+1,97` puan** (`%38,51 → %40,48` `acc_norm`). Çoklu dil Stage-2 adaptörüm (`adapters/lora_sft_poly_jscpp/`) ise **TR-Python-Eval** testinde **`%83,33` (`+10,00` puan)** ve **HumanEval**'da **`%29,88` (`+4,27` puan)** skoruna ulaştı. Tüm adaptörler, lisans denetimleri ve ham benchmark çıktıları `provenance_sha256.json` üzerinden SHA-256 ile doğrulanabilir.

---

## Abstract (English)

This repository hosts a transparent collection of 4-bit NF4 QLoRA coding adapters—and their 6× T4 merged master adapter (`adapters/lora_merged_6t4/`)—trained on top of **`BILGEM-AI/Bilge-9B-base`** (`Qwen3ForCausalLM`, ~9B parameters, native 144k Turkish BPE tokenizer). Training data is streamed strictly from **`common-pile/stackv2_edu_filtered`** under a 16-license permissive allowlist (zero copyleft, zero generated/vendor files, SHA-1 deduplicated, benchmark entry-points excluded), totaling **32.77M unique Stage-1 code tokens** (Python, C++, JS, Go, TypeScript) plus **30,400 Stage-2 function-completion SFT examples**.

Under deterministic greedy decoding (`do_sample=False`, `repetition_penalty=1.0`, overriding `Bilge-9B-base`'s default `repetition_penalty=1.1` which degrades code indentation), **`lora_merged_6t4`** improves over the base model on **5 of 6 benchmarks simultaneously**: **HumanEval `+3.05 pp`** (`25.61% → 28.66%`), **MBPP Sanitized `+5.45 pp`** (`35.41% → 40.86%`), **MultiPL-E JS `+1.24 pp`** (`21.12% → 22.36%`), **MultiPL-E C++ `+3.73 pp`** (`19.25% → 22.98%`), and **ARC-Challenge-TR `+1.97 pp` `acc_norm`** (`38.51% → 40.48%`). Additionally, **`lora_sft_poly_jscpp`** reaches **`83.33%` (`+10.00 pp`)** on `TR-Python-Eval` and **`29.88%` (`+4.27 pp`)** on `HumanEval`. Every file is SHA-256 hashed in `provenance_sha256.json`. Full training and evaluation code is maintained at [`0xemkey/bilge9b-code-tuning`](https://github.com/0xemkey/bilge9b-code-tuning).

---

## Pre-Tune vs Post-Tune Benchmark Results

All generation benchmarks use deterministic greedy decoding (`do_sample=False`, `repetition_penalty=1.0`) in 4-bit NF4 (`float16` compute), verified via subprocess execution with wall-clock timeouts (`python -I`, `node`, `g++ -std=c++17`).

| Benchmark | Tasks | Metric | Base (`Bilge-9B-base`) | Stage-1 `lora_py1` | `lora_py1_sft` | `lora_sft_py_deep` | `lora_sft_poly_jscpp` | **`lora_merged_6t4`** | Delta (`Merged − Base`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **HumanEval (Python)** | 164 | `pass@1` | `25.61%` (42/164) | `26.22%` (43/164) | `25.00%` (41/164) | `26.83%` (44/164) | **`29.88%`** (49/164) | **`28.66%`** (47/164) | **`+3.05 pp`** |
| **MBPP Sanitized (Python)** | 257 | `pass@1` | `35.41%` (91/257) | `38.91%` (100/257) | `38.91%` (100/257) | `38.13%` (98/257) | — | **`40.86%`** (105/257) | **`+5.45 pp`** |
| **TR-Python-Eval (TR→Py)** | 30 | `pass@1` | `73.33%` (22/30) | `73.33%` (22/30) | `76.67%` (23/30) | `70.00%` (21/30) | **`83.33%`** (25/30) | `70.00%` (21/30) | `-3.33 pp` |
| **MultiPL-E JavaScript** | 161 | `pass@1` | `21.12%` (34/161) | **`23.60%`** (38/161) | `19.25%` (31/161) | — | `21.12%` (34/161) | **`22.36%`** (36/161) | **`+1.24 pp`** |
| **MultiPL-E C++** | 161 | `pass@1` | `19.25%` (31/161) | `22.36%` (36/161) | `20.50%` (33/161) | — | `19.25%` (31/161) | **`22.98%`** (37/161) | **`+3.73 pp`** |
| **ARC-Challenge-TR (TR)** | 1,171 | `acc` / `acc_norm` | `34.93%` / `38.51%` | `34.93%` / `38.34%` | `34.84%` / `39.45%` | `34.59%` / `39.97%` | `35.18%` / `39.37%` | **`35.10%` / `40.48%`** | **`+1.97 pp`** (`acc_norm`) |

> **Important Inference Note**: Always pass `repetition_penalty=1.0` when generating code with `BILGEM-AI/Bilge-9B-base` or these adapters. The base model's default `generation_config.json` sets `repetition_penalty=1.1`, which penalizes indentation spaces and repeated variable names.

---

## Dataset Selection, License Verification & Tokenization

- **Source**: `common-pile/stackv2_edu_filtered` (streamed; zero copyleft, zero generated/vendor files).
- **Allowlist**: `MIT`, `MIT-0`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `BSD-2-Clause-Patent`, `ISC`, `CC0-1.0`, `Unlicense`, `0BSD`, `Zlib`, `BSL-1.0`, `PSF-2.0`, `Python-2.0`, `NCSA`, `WTFPL` (`license_type == "permissive"`).
- **Zero-Leakage Filtering**: All 447 Python benchmark entry points (HumanEval, MBPP, TR-Python-Eval) and 172 MultiPL-E JS/C++ entry points were excluded during Stage-2 SFT extraction.
- **Native Tokenization**: Retained `BILGEM-AI/Bilge-9B-base` tokenizer (`vocab=144,000`, `eos_token_id=1`, `~3.93 chars/token`) with zero embedding resizing.
- **Audits**: Full per-shard license distributions and rejection counts are stored in `audits/*_license_audit.json` and `adapters/*/license_audit.json`.

---

## Available Adapters & SHA-256 Hashes

| Subfolder | Description | Val PPL (`0 → Final`) | `adapter_model.safetensors` SHA-256 |
|---|---|---|---|
| `adapters/lora_merged_6t4/` | **Recommended**: 6-T4 merged adapter (`0.35 lora_sft_py_deep` + `0.25 lora_sft_poly_jscpp` + `0.15 lora_py2` + `0.15 lora_poly` + `0.10 lora_poly2`) | Evaluated 6/6 suites | `5ec8d55974987a92e9ac509d02a0c12ee4977002ae3567c003904e246dee7bb9` |
| `adapters/lora_sft_poly_jscpp/` | Stage-2 JS+C++ SFT (12k funcs, 600 steps) — best HumanEval (`29.88%`) & TR-Python (`83.33%`) | `3.76 → 3.04` | `5b99192535dfdca5e8ea8b597732ecc3dc5707cb993b9066e7a101deea5210ef` |
| `adapters/lora_sft_py_deep/` | Stage-2 Python SFT (from `lora_py1`, 24k pool, 800 steps) | `3.47 → 3.24` | `e9181d7fe492df9dd8ad72fd6ee1738cccd02a823cdd80dd8fb05d76da7be7a8` |
| `adapters/lora_py1_sft/` | Stage-2 Python SFT (from `lora_py1`, 16k pool, 500 steps) | `3.78 → 3.43` | `692ef56912504e3e241dec0ea3bfb2cfc9c777facbab8de4cfdc53e83de09b77` |
| `adapters/lora_py1/` | Stage-1 Python CPT (shards `73–78`, 8.19M tok) | `4.49 → 3.95` | `7333c3e7c681ebf3939902f56eded5bb8eefea4d0e45d92f58b16b887ce9a9be` |
| `adapters/lora_py2/` | Stage-1 Python CPT (shards `79–84`, 8.19M tok) | `4.31 → 3.80` | `64b49c8f401c9752a5bb0d02b537bea25fbfe16763b92c000322d0583eafa976` |
| `adapters/lora_poly/` | Stage-1 C++ + JS CPT (8.19M tok) | `4.20 → 3.60` | `3d6ba1d5eee71734ad75fc41c34147e8f36312f7664a8876b41c67903a35f4f5` |
| `adapters/lora_poly2/` | Stage-1 Go + TS + JS CPT (8.19M tok) | `4.25 → 3.58` | `fd396805cd247024fc52ecc9b7375e5131e4ecfaf118b2f38af2252d7d1bff6e` |

---

## Quick Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base_id = "BILGEM-AI/Bilge-9B-base"
tok = AutoTokenizer.from_pretrained(base_id)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map={"": 0})
model = PeftModel.from_pretrained(base, "0xemkey/0xemkey-Code-Bilge-9B-QLoRA", subfolder="adapters/lora_merged_6t4")

prompt = 'def is_prime(n: int) -> bool:\n    """Return True if n is prime, else False."""\n'
inputs = tok(prompt, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=160, do_sample=False, repetition_penalty=1.0)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Licensing & Base Model Notice

- **LoRA Adapters, Audits & Artifacts in this Repository**: **MIT Non-Commercial License (`MIT-NC`)** — permitted for **non-commercial research and educational purposes only**; commercial use is prohibited without prior written permission from the copyright holder (see `LICENSE` in [`0xemkey/bilge9b-code-tuning`](https://github.com/0xemkey/bilge9b-code-tuning)).
- **Base Model Weights (`BILGEM-AI/Bilge-9B-base`)**: **Built with Bilge** (*Bilge ile geliştirilmiştir*) — [https://bilge.gov.tr/license](https://bilge.gov.tr/license). Base weights are **not** redistributed here and remain subject to the **TÜBİTAK Bilge Community License Agreement (`bilge-community-1.0`)** (see `NOTICE`). This is an independent community fine-tuning project and is not endorsed, certified, or affiliated with TÜBİTAK or TÜBİTAK BİLGEM.
- **Training Data (`common-pile/stackv2_edu_filtered`)**: Filtered strictly to permissive SPDX licenses as documented in `audits/*_license_audit.json`.
