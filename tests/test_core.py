"""
CPU-only unit tests for core Bilge-9B-Code-QLoRA pipeline logic.
Runs without GPU, model weights, or network access.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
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


def test_is_strictly_permissive_deduplicates_and_matches_allowlist_parity():
    assert prepare_data.PERMISSIVE_ALLOWLIST == prepare_func_sft.PERMISSIVE_ALLOWLIST
    ok, tag = prepare_data.is_strictly_permissive(
        {"license_type": "permissive", "detected_licenses": ["MIT", "MIT", "ISC"]}
    )
    assert ok is True
    assert tag == "ISC+MIT"


@pytest.mark.parametrize(
    "meta",
    [
        {"license_type": "copyleft", "detected_licenses": ["GPL-3.0"]},
        {"license_type": "permissive", "detected_licenses": ["MIT", "GPL-3.0-only"]},
        {"license_type": "permissive", "detected_licenses": ["AGPL-3.0"]},
        {"license_type": "permissive", "detected_licenses": ["LGPL-2.1"]},
        {"license_type": "permissive", "detected_licenses": ["UNKNOWN-CUSTOM-1.0"]},
        {"license_type": "permissive", "detected_licenses": [], "license": "GPL-2.0"},
        {"license_type": "permissive", "detected_licenses": []},
        {"license_type": "unknown", "detected_licenses": ["MIT"]},
        {"license_type": None, "detected_licenses": ["MIT"]},
        {},
    ],
)
def test_is_strictly_permissive_rejects_non_permissive(meta):
    ok, _ = prepare_data.is_strictly_permissive(meta)
    assert ok is False
    ok2, _ = prepare_func_sft.is_strictly_permissive(meta)
    assert ok2 is False


# ---------------------------------------------------------------------------
# 2. AST-based Python function extraction & validation
# ---------------------------------------------------------------------------

def test_is_valid_python3_requires_syntax_and_def_or_class():
    assert prepare_data.is_valid_python3("def foo(x):\n    return x + 1\n") is True
    assert prepare_data.is_valid_python3("class Bar:\n    pass\n") is True
    assert prepare_data.is_valid_python3("x = 1\ny = x + 2\n") is False
    assert prepare_data.is_valid_python3("def broken(:\n") is False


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

def classmethod_like(cls, x: int) -> int:
    """Class methods taking cls as first argument must be excluded."""
    y = x + 1
    return y

@some_decorator
def decorated_handler(x: int) -> int:
    """Decorated functions must be excluded from standalone SFT."""
    y = x + 1
    return y

def stub_only(x: int) -> int:
    """Stubs with only pass or raise must be excluded from SFT."""
    pass

def raise_only(x: int) -> int:
    """Stubs with only a raise statement must be excluded from SFT."""
    raise NotImplementedError()

def no_return_func(x: int) -> None:
    """Functions without a return or yield statement must be excluded."""
    y = x + 1
    print(y)

def short_doc(x: int) -> int:
    """Too short."""
    y = x + 1
    return y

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


def test_extract_clean_functions_accepts_generator_and_rejects_bad_indent():
    gen_code = '''
def iter_evens(limit: int):
    """Yield all even non-negative integers strictly below the given limit."""
    for n in range(limit):
        if n % 2 == 0:
            yield n
'''
    extracted = prepare_func_sft.extract_clean_functions(gen_code, banned=set())
    assert len(extracted) == 1
    assert extracted[0][0] == "iter_evens"

    two_space = (
        'def two_sp(x: int) -> int:\n'
        '  """Docstring long enough to pass length bounds for indentation check."""\n'
        '  y = x + 1\n'
        '  return y\n'
    )
    assert prepare_func_sft.extract_clean_functions(two_space, banned=set()) == []


def test_extract_clean_functions_rejects_tabs_and_invalid_syntax():
    tabbed = 'def f(x):\n\t"""Valid length docstring with tab indentation inside body."""\n\ty = x + 1\n\treturn y\n'
    assert prepare_func_sft.extract_clean_functions(tabbed, banned=set()) == []
    assert prepare_func_sft.extract_clean_functions("def broken(:\n", banned=set()) == []


def test_load_banned_entry_points_excludes_tr_eval_without_network(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(prepare_func_sft, "load_dataset", lambda *a, **kw: [])
    tr_jsonl = tmp_path / "tr_eval.jsonl"
    tr_jsonl.write_text(
        json.dumps({"task_id": "TR/0", "entry_point": "ozel_fonksiyon"}) + "\n",
        encoding="utf-8",
    )
    banned = prepare_func_sft.load_banned_entry_points(tr_eval_path=tr_jsonl)
    assert "ozel_fonksiyon" in banned

    code = '''
def ozel_fonksiyon(x: int) -> int:
    """Bu fonksiyon benchmark sizintisi kontrolu icin yasakli listededir."""
    y = x * 2
    return y
'''
    assert prepare_func_sft.extract_clean_functions(code, banned=banned) == []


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
    too_long_rec = {"prompt": "def g():\n", "completion": "    " + "x" * 600}
    sft_file.write_text(
        "\n" + json.dumps(rec) + "\n" + json.dumps(short_rec) + "\n" + json.dumps(too_long_rec) + "\n",
        encoding="utf-8",
    )

    tok = _DummyTokenizer()
    items = train_func_sft.load_sft_examples(sft_file, tok, max_len=512)
    assert len(items) == 1  # short_rec (<8 toks) and too_long_rec (>512 toks) filtered out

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


def test_truncate_edge_cases_earliest_marker_and_noop():
    multi = "    x = 1\nassert x == 1\ndef later():\n    pass\n"
    assert eval_benchmarks.truncate_function_completion(multi) == "    x = 1"

    clean = "    return x * 2\n"
    assert eval_benchmarks.truncate_function_completion(clean) == clean
    assert eval_benchmarks.truncate_by_stops(clean, ["", "\n//"]) == clean


# ---------------------------------------------------------------------------
# 5. Path & portability checks
# ---------------------------------------------------------------------------

def test_repo_root_resolution_and_no_hardcoded_user_paths():
    assert provenance.REPO_ROOT == REPO_ROOT
    assert eval_benchmarks.REPO_ROOT == REPO_ROOT
    assert prepare_func_sft.REPO_ROOT == REPO_ROOT
    assert train_func_sft.REPO_ROOT == REPO_ROOT

    home_prefix = "/home/" + "ubuntu"
    forbidden = (f"{home_prefix}/repos", f"{home_prefix}/bilge9b")
    for folder in ("src", "tests", "configs", ".github"):
        base = REPO_ROOT / folder
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".yml", ".yaml"} and p.name != "test_core.py":
                text = p.read_text(encoding="utf-8")
                for bad in forbidden:
                    assert bad not in text, f"Hardcoded path {bad!r} found in {p}"


# ---------------------------------------------------------------------------
# 6. Provenance collect / verify round-trip & CLI exit codes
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
    assert manifest["schema_version"] == 2
    assert "src/demo.py" in manifest["repository_files"]
    assert "checkpoints/demo/final/adapter_model.safetensors" in manifest["external_artifacts"]

    manifest_path = tmp_path / "results" / "provenance_sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Both present -> passes default and strict
    res_all = provenance.verify_manifest(tmp_path, manifest_path, strict=True)
    assert res_all["passed"] is True
    assert res_all["repo_ok"] == 1
    assert res_all["ext_ok"] == 1

    # Corrupted external artifact -> fails even in default mode
    ext_weight.write_bytes(b"corrupted-bytes")
    res_ext_bad = provenance.verify_manifest(tmp_path, manifest_path, strict=False)
    assert res_ext_bad["passed"] is False
    assert res_ext_bad["ext_mismatch"] == 1

    # Remove external artifact -> default passes with info, strict fails
    ext_weight.unlink()
    res_default = provenance.verify_manifest(tmp_path, manifest_path, strict=False)
    assert res_default["passed"] is True
    assert res_default["ext_missing"] == 1

    res_strict = provenance.verify_manifest(tmp_path, manifest_path, strict=True)
    assert res_strict["passed"] is False

    # Missing repository file -> fails in default mode
    repo_script.unlink()
    res_missing_repo = provenance.verify_manifest(tmp_path, manifest_path, strict=False)
    assert res_missing_repo["passed"] is False
    assert res_missing_repo["repo_fail"] == 1

    # Corrupted repository file -> fails in default mode
    repo_script.write_text("print('tampered')\n", encoding="utf-8")
    res_corrupt = provenance.verify_manifest(tmp_path, manifest_path, strict=False)
    assert res_corrupt["passed"] is False
    assert res_corrupt["repo_fail"] == 1


def test_provenance_cli_exit_codes_on_clean_clone(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "data" / "py1").mkdir(parents=True)

    (tmp_path / "src" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    npy_file = tmp_path / "data" / "py1" / "train_blocks.npy"
    npy_file.write_bytes(b"\x93NUMPYfake")

    script = str(REPO_ROOT / "src" / "provenance.py")
    gen = subprocess.run([sys.executable, script, "--root", str(tmp_path)], capture_output=True, text=True)
    assert gen.returncode == 0

    # Simulate clean clone: remove external .npy artifact
    npy_file.unlink()

    ver_default = subprocess.run(
        [sys.executable, script, "--root", str(tmp_path), "--verify"],
        capture_output=True,
        text=True,
    )
    assert ver_default.returncode == 0
    assert "INFO:" in ver_default.stdout

    ver_strict = subprocess.run(
        [sys.executable, script, "--root", str(tmp_path), "--verify", "--strict"],
        capture_output=True,
        text=True,
    )
    assert ver_strict.returncode == 1
    assert "MISSING (external, --strict)" in ver_strict.stdout


# ---------------------------------------------------------------------------
# 7. Mock execution-based benchmark evaluator test (eval_tr_python)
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
