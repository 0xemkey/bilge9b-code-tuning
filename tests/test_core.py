"""
CPU-only unit tests for core Bilge-9B-Code-QLoRA pipeline logic.
Runs without GPU, model weights, or network access.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _ensure_optional_ml_stubs() -> None:
    """Provide lightweight stubs only when heavy GPU/ML packages are absent (e.g., CPU CI)."""
    if importlib.util.find_spec("numpy") is None and "numpy" not in sys.modules:
        np_stub = types.ModuleType("numpy")
        np_stub.ndarray = list
        sys.modules["numpy"] = np_stub

    if importlib.util.find_spec("datasets") is None and "datasets" not in sys.modules:
        ds_stub = types.ModuleType("datasets")
        ds_stub.load_dataset = lambda *a, **kw: []
        sys.modules["datasets"] = ds_stub

    if importlib.util.find_spec("torch") is None and "torch" not in sys.modules:
        torch_stub = types.ModuleType("torch")
        torch_stub.no_grad = lambda: (lambda fn: fn)
        torch_stub.inference_mode = lambda: (lambda fn: fn)
        torch_stub.float16 = "float16"
        torch_stub.long = "long"
        nn_stub = types.ModuleType("torch.nn")
        nn_f_stub = types.ModuleType("torch.nn.functional")
        nn_stub.functional = nn_f_stub
        torch_stub.nn = nn_stub
        sys.modules["torch"] = torch_stub
        sys.modules["torch.nn"] = nn_stub
        sys.modules["torch.nn.functional"] = nn_f_stub

    if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
        tr_stub = types.ModuleType("transformers")
        tr_stub.AutoModelForCausalLM = object
        tr_stub.AutoTokenizer = object
        tr_stub.BitsAndBytesConfig = object
        sys.modules["transformers"] = tr_stub

    if importlib.util.find_spec("peft") is None and "peft" not in sys.modules:
        peft_stub = types.ModuleType("peft")
        peft_stub.LoraConfig = object
        peft_stub.PeftModel = object
        peft_stub.get_peft_model = lambda *a, **kw: None
        peft_stub.prepare_model_for_kbit_training = lambda *a, **kw: None
        sys.modules["peft"] = peft_stub

    if importlib.util.find_spec("bitsandbytes") is None and "bitsandbytes" not in sys.modules:
        bnb_stub = types.ModuleType("bitsandbytes")
        sys.modules["bitsandbytes"] = bnb_stub


_ensure_optional_ml_stubs()

import eval_benchmarks  # noqa: E402
import prepare_data  # noqa: E402
import prepare_func_sft  # noqa: E402
import provenance  # noqa: E402
import train_func_sft  # noqa: E402


# ---------------------------------------------------------------------------
# 1. License filtering: is_strictly_permissive()
# ---------------------------------------------------------------------------

def test_is_strictly_permissive_accepts_allowlisted():
    ok, tag = prepare_data.is_strictly_permissive(
        {"license_type": "permissive", "detected_licenses": ["MIT", "Apache-2.0"]}
    )
    assert ok is True
    assert tag == "Apache-2.0+MIT"

    ok2, tag2 = prepare_func_sft.is_strictly_permissive(
        {"license_type": "permissive", "detected_licenses": [], "license": "BSD-3-Clause"}
    )
    assert ok2 is True
    assert tag2 == "BSD-3-Clause"


@pytest.mark.parametrize(
    "meta",
    [
        {"license_type": "copyleft", "detected_licenses": ["GPL-3.0"]},
        {"license_type": "permissive", "detected_licenses": ["MIT", "GPL-3.0-only"]},
        {"license_type": "permissive", "detected_licenses": ["AGPL-3.0"]},
        {"license_type": "permissive", "detected_licenses": []},
        {"license_type": None, "detected_licenses": ["MIT"]},
    ],
)
def test_is_strictly_permissive_rejects_non_permissive(meta):
    ok, _ = prepare_data.is_strictly_permissive(meta)
    assert ok is False
    ok2, _ = prepare_func_sft.is_strictly_permissive(meta)
    assert ok2 is False


# ---------------------------------------------------------------------------
# 2. AST-based Python function extraction: extract_clean_functions()
# ---------------------------------------------------------------------------

def test_extract_clean_functions_filters_and_splits_prompt_completion():
    sample_code = '''
def banned_func(x: int) -> int:
    """This function name is in the banned benchmark entry-point set."""
    y = x + 1
    return y

def _private_helper(x: int) -> int:
    """Private helpers starting with underscore must be excluded."""
    y = x * 2
    return y

def method_like(self, x: int) -> int:
    """Methods taking self as first argument must be excluded."""
    y = x + 1
    return y

def stub_only(x: int) -> int:
    """Stubs with only pass or raise must be excluded from SFT."""
    pass

def compute_moving_average(values: list[float], window: int) -> list[float]:
    """Compute a simple moving average over a list of floats with given window."""
    if window <= 0 or window > len(values):
        return []
    out = []
    for i in range(len(values) - window + 1):
        out.append(sum(values[i : i + window]) / window)
    return out
'''
    extracted = prepare_func_sft.extract_clean_functions(sample_code, banned={"banned_func"})
    assert len(extracted) == 1
    fname, prompt, completion = extracted[0]
    assert fname == "compute_moving_average"
    assert '"""Compute a simple moving average' in prompt
    assert completion.startswith("    if window <= 0")
    assert "return out" in completion


def test_extract_clean_functions_rejects_tabs_and_invalid_syntax():
    tabbed = 'def f(x):\n\t"""Valid length docstring with tab indentation inside body."""\n\ty = x + 1\n\treturn y\n'
    assert prepare_func_sft.extract_clean_functions(tabbed, banned=set()) == []
    assert prepare_func_sft.extract_clean_functions("def broken(:\n", banned=set()) == []


# ---------------------------------------------------------------------------
# 3. SFT prompt token masking: load_sft_examples()
# ---------------------------------------------------------------------------

class _DummyTokenizer:
    eos_token_id = 999

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) % 200 + 1 for ch in text]


def test_load_sft_examples_masks_prompt_and_keeps_completion_plus_eos(tmp_path: Path):
    sft_file = tmp_path / "train_sft.jsonl"
    rec = {
        "prompt": "def add(a, b):\n    \"\"\"Add two ints.\"\"\"\n",
        "completion": "    res = a + b\n    return res\n",
    }
    short_rec = {"prompt": "def f():\n", "completion": "pass"}
    sft_file.write_text(
        json.dumps(rec) + "\n" + json.dumps(short_rec) + "\n",
        encoding="utf-8",
    )

    tok = _DummyTokenizer()
    items = train_func_sft.load_sft_examples(sft_file, tok, max_len=512)
    assert len(items) == 1  # short_rec filtered out (<8 completion tokens)

    input_ids, labels = items[0]
    p_len = len(tok.encode(rec["prompt"], add_special_tokens=False))
    c_ids = tok.encode(rec["completion"], add_special_tokens=False) + [tok.eos_token_id]

    assert input_ids == tok.encode(rec["prompt"]) + c_ids
    assert labels[:p_len] == [-100] * p_len
    assert labels[p_len:] == c_ids
    assert labels[-1] == tok.eos_token_id


# ---------------------------------------------------------------------------
# 4. Truncation helpers: truncate_function_completion / mbpp / by_stops
# ---------------------------------------------------------------------------

def test_truncate_helpers():
    raw_fn = "    return a + b\n\ndef extra_fn():\n    return 0\n"
    assert eval_benchmarks.truncate_function_completion(raw_fn) == "    return a + b\n"

    raw_mbpp = 'def sq(x):\n    return x * x\n"""\nNext prompt\n"""\n'
    assert eval_benchmarks.truncate_mbpp_completion(raw_mbpp) == "def sq(x):\n    return x * x"

    raw_js = "  return x + 1;\n}\nfunction another() {}"
    assert eval_benchmarks.truncate_by_stops(raw_js, ["\nfunction ", "\n//"]) == "  return x + 1;\n}"


# ---------------------------------------------------------------------------
# 5. Provenance collect / verify round-trip (repository_files + external_artifacts)
# ---------------------------------------------------------------------------

def test_provenance_roundtrip_and_strict_mode(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "checkpoints" / "demo" / "final").mkdir(parents=True)

    repo_script = tmp_path / "src" / "demo.py"
    repo_script.write_text("print('ok')\n", encoding="utf-8")

    ext_weight = tmp_path / "checkpoints" / "demo" / "final" / "adapter_model.safetensors"
    ext_weight.write_bytes(b"fake-adapter-bytes")

    manifest = provenance.build_manifest(tmp_path)
    assert "src/demo.py" in manifest["repository_files"]
    assert "checkpoints/demo/final/adapter_model.safetensors" in manifest["external_artifacts"]

    manifest_path = tmp_path / "results" / "provenance_sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Both present -> passes default and strict
    res_all = provenance.verify_manifest(tmp_path, manifest_path, strict=True)
    assert res_all["passed"] is True
    assert res_all["repo_ok"] == 1
    assert res_all["ext_ok"] == 1

    # Remove external artifact -> default passes with info, strict fails
    ext_weight.unlink()
    res_default = provenance.verify_manifest(tmp_path, manifest_path, strict=False)
    assert res_default["passed"] is True
    assert res_default["ext_missing"] == 1

    res_strict = provenance.verify_manifest(tmp_path, manifest_path, strict=True)
    assert res_strict["passed"] is False

    # Corrupt repository file -> fails even in default mode
    repo_script.write_text("print('tampered')\n", encoding="utf-8")
    res_corrupt = provenance.verify_manifest(tmp_path, manifest_path, strict=False)
    assert res_corrupt["passed"] is False
    assert res_corrupt["repo_fail"] == 1


# ---------------------------------------------------------------------------
# 6. Mock execution-based benchmark evaluator test (eval_tr_python)
# ---------------------------------------------------------------------------

def test_eval_tr_python_with_mocked_generation(tmp_path: Path, monkeypatch):
    tr_file = tmp_path / "mini_tr_eval.jsonl"
    tasks = [
        {
            "task_id": "TRPy/0",
            "entry_point": "iki_kati",
            "prompt": 'def iki_kati(x: int) -> int:\n    """Sayinin iki katini dondur."""\n',
            "test": "assert iki_kati(3) == 6\nassert iki_kati(0) == 0\n",
        },
        {
            "task_id": "TRPy/1",
            "entry_point": "kare_al",
            "prompt": 'def kare_al(x: int) -> int:\n    """Sayinin karesini dondur."""\n',
            "test": "assert kare_al(4) == 16\n",
        },
    ]
    tr_file.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    # Task 0 passes, Task 1 returns wrong value -> 1/2 = 50.0%
    monkeypatch.setattr(
        eval_benchmarks,
        "generate_batched",
        lambda model, tok, prompts, batch_size=8, max_new_tokens=256: [
            "    return x * 2\n\ndef ignored():\n    pass\n",
            "    return x + 1\n",
        ],
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    res = eval_benchmarks.eval_tr_python(
        model=None,
        tok=None,
        out_dir=out_dir,
        tag="mock_run",
        batch_size=2,
        tr_eval_path=tr_file,
    )
    assert res["total"] == 2
    assert res["passed"] == 1
    assert res["pass_at_1"] == 50.0
    out_jsonl = out_dir / "mock_run_tr_python.jsonl"
    assert out_jsonl.exists()
    assert res["sha256"] == eval_benchmarks.sha256_file(out_jsonl)
