"""Tiny input/checkpoint tests; never open production panels or require CUDA."""
import copy
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from src.data import run_resume
from src.data.result_store import ResultStore


FACTORS = ("alpha01", "alpha30", "alpha101")


class DummyBackend:
    def __init__(self, name="cpu", requested=None, device=None):
        self.name = name
        self.requested = requested or name
        self.device = device

    def describe(self):
        return {"requested": self.requested, "backend": self.name,
                "device": self.device, "fallbacks": []}


def _stats():
    return {f"{segment}_h{horizon}": {
        "ic_mean": 0.1, "ic_std": 0.2, "ic_ir": 0.5,
        "t_value": 2.0, "win_rate": 0.6, "n": 20,
    } for segment in ("2015-2020", "2021-2026", "full") for horizon in (5, 10)}


def _metadata():
    return {"fingerprint": "test-matching-fingerprint", "identity": {
        "stage": "step2", "horizons": [5, 10],
        "core_code_sha256": "current-formulas",
        "inputs": [{"name": "panel.npz", "size": 20, "mtime_ns": 10,
                    "members": [{"name": "close.npy", "size": 2, "crc32": 17}]},
                   {"name": "dates.npy", "size": 10, "mtime_ns": 12,
                    "sha256": "current-dates"}],
    }}


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _checkpoint_run(tmp_path, records=(), metadata=None):
    run_dir = tmp_path / "checkpoint-run"
    (run_dir / "factors").mkdir(parents=True)
    _write_json(run_dir / "run.json", {
        "schema_version": 1, "stage": "step2", "complete": False,
        "metadata": metadata if metadata is not None else _metadata(),
    })
    for filename, record in records:
        _write_json(run_dir / "factors" / filename, record)
    return run_dir


def _record(name="alpha01", status="ok", stats=None):
    return {"name": name, "status": status,
            "stats": _stats() if stats is None else stats, "error": None}


def test_no_resume_is_empty():
    assert run_resume.load_resume(None, _metadata(), FACTORS) == {}


def test_result_store_records_restore_ok_and_invalid_but_retry_error(tmp_path):
    """Use the producer's actual manifest/record format and real alpha names."""
    metadata = _metadata()
    store = ResultStore(tmp_path / "output", "step2", metadata)
    store.save_factor("alpha01", _stats(), status="ok")
    store.save_factor("alpha30", {}, status="invalid", error="all NaN")
    store.save_factor("alpha101", {}, status="error", error="temporary calculation error")
    restored = run_resume.load_resume(store.run_dir, metadata, FACTORS)
    assert set(restored) == {"alpha01", "alpha30"}
    assert restored["alpha01"]["stats"] == _stats()
    assert restored["alpha30"]["status"] == "invalid"
    assert restored["alpha30"]["stats"] == {}


def test_mismatched_fingerprint_rejects_recovery(tmp_path):
    run_dir = _checkpoint_run(tmp_path, [("alpha01.json", _record())])
    changed = _metadata()
    changed["fingerprint"] = "another-data-or-code-version"
    with pytest.raises(ValueError, match="恢复失败"):
        run_resume.load_resume(run_dir, changed, FACTORS)


@pytest.mark.parametrize("filename,record", [
    ("alpha01.json", _record(name="alpha101")),
    ("alpha999.json", _record(name="alpha999")),
    ("alpha01.json", _record(stats={})),
    ("alpha01.json", {**_record(), "stats": []}),
    ("alpha01.json", {**_record(status="invalid"), "stats": None}),
    ("alpha01.json", {**_record(), "status": "pending"}),
    ("alpha01.json", ["not", "a", "record"]),
])
def test_malformed_factor_records_are_rejected(tmp_path, filename, record):
    run_dir = _checkpoint_run(tmp_path, [(filename, record)])
    with pytest.raises(ValueError):
        run_resume.load_resume(run_dir, _metadata(), FACTORS)


def _make_raw_run(output, label, metadata, *, complete=True, stage="step2", age=1):
    run_dir = output / "runs" / ("step2_" + label)
    result = run_dir / "ic_results_3x3.json"
    _write_json(result, {"alpha01": _stats()})
    _write_json(run_dir / "run.json", {
        "schema_version": 1, "stage": stage, "complete": complete,
        "metadata": metadata,
    })
    moment = 1_700_000_000_000_000_000 + age * 1_000_000_000
    os.utime(result, ns=(moment, moment))
    return result


def test_newest_raw_ic_ignores_incomplete_and_incompatible_runs(tmp_path):
    metadata = _metadata()
    default = tmp_path / "ic_results_3x3.json"
    chosen = _make_raw_run(tmp_path, "matching", metadata, age=2)
    _make_raw_run(tmp_path, "incomplete", metadata, complete=False, age=10)
    for index, field in enumerate(("panel", "dates", "code", "horizons"), 11):
        changed = copy.deepcopy(metadata)
        identity = changed["identity"]
        if field == "panel":
            identity["inputs"][0]["members"][0]["crc32"] += 1
        elif field == "dates":
            identity["inputs"][1]["sha256"] = "different-calendar"
        elif field == "code":
            identity["core_code_sha256"] = "different-formula-code"
        else:
            identity["horizons"] = [2, 5, 10]
        _make_raw_run(tmp_path, field, changed, age=index)
    assert run_resume.newest_raw_ic(tmp_path, default, metadata) == chosen


def test_newest_raw_ic_requires_step2_even_if_directory_name_matches(tmp_path):
    metadata = _metadata()
    default = tmp_path / "ic_results_3x3.json"
    chosen = _make_raw_run(tmp_path, "valid", metadata, age=1)
    _make_raw_run(tmp_path, "wrong-stage", metadata, stage="step3", age=10)
    assert run_resume.newest_raw_ic(tmp_path, default, metadata) == chosen


def test_matching_canonical_run_wins_over_unverified_flat_file(tmp_path):
    metadata = _metadata()
    default = tmp_path / "ic_results_3x3.json"
    _write_json(default, {"old": "flat result has no input fingerprint"})
    chosen = _make_raw_run(tmp_path, "matching", metadata, age=1)
    # An editor/copy can touch an old flat file after the canonical run.
    moment = 1_700_000_000_000_000_000 + 50_000_000_000
    os.utime(default, ns=(moment, moment))
    assert run_resume.newest_raw_ic(tmp_path, default, metadata) == chosen


def test_newest_raw_ic_metadata_none_does_not_filter_input_identity(tmp_path):
    default = tmp_path / "ic_results_3x3.json"
    metadata = _metadata()
    _make_raw_run(tmp_path, "first", metadata, age=1)
    metadata["identity"]["horizons"] = [123]
    chosen = _make_raw_run(tmp_path, "newest", metadata, age=2)
    _make_raw_run(tmp_path, "incomplete", metadata, complete=False, age=3)
    assert run_resume.newest_raw_ic(tmp_path, default, None) == chosen


def test_newest_raw_ic_skips_corrupt_manifest_and_missing_result(tmp_path):
    metadata = _metadata()
    default = tmp_path / "ic_results_3x3.json"
    chosen = _make_raw_run(tmp_path, "valid", metadata)
    missing = _make_raw_run(tmp_path, "missing", metadata, age=10)
    missing.unlink()
    corrupt = _make_raw_run(tmp_path, "corrupt", metadata, age=20)
    (corrupt.parent / "run.json").write_text("{", encoding="utf-8")
    assert run_resume.newest_raw_ic(tmp_path, default, metadata) == chosen


def test_newest_raw_ic_keeps_default_only_when_no_eligible_run(tmp_path):
    default = tmp_path / "ic_results_3x3.json"
    assert run_resume.newest_raw_ic(tmp_path, default, _metadata()) == default


def _tiny_project(folder):
    """Only enough files to exercise signatures, with no imported fake code."""
    sources = {
        "config/settings.py": "HORIZONS = (5, 10)\n",
        "src/execution.py": "BACKEND = 'float64'\n",
        "src/data/panel_utils.py": "ENDPOINT = 'open1-closeh'\n",
        "src/data/run_resume.py": "# fixture location only\n",
        "src/data/raw_cache.py": "RAW_CACHE = 1\n",
        "src/data/neutral_cache.py": "NEUTRAL_CACHE = 1\n",
        "src/data/ic_reporting.py": "IC_REPORT = 1\n",
        "src/lib/ts_operators.py": "VALUE = 1\n",
        "src/factors/alpha.py": "VALUE = 1\n",
        "src/factors/registry.py": "REGISTRY = 1\n",
        "src/cuda/ts_operators.py": "VALUE = 1\n",
        "scripts/step2_compute_and_evaluate.py": "STAGE = 2\n",
        "scripts/step3_neutralize_ic.py": "STAGE = 3\n",
    }
    for relative, content in sources.items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    processed = folder / "data" / "processed"
    processed.mkdir(parents=True)
    np.savez(processed / "panel.npz", close=np.arange(12.0).reshape(4, 3),
             panel_schema_version=np.array(2))
    np.save(processed / "dates.npy", np.arange(4, dtype="int64"))
    np.save(processed / "stocks.npy", np.array(["A", "B", "C"]))
    return processed


def _signature(monkeypatch, project, stage="step2", horizons=(5, 10), backend=None,
               factors=FACTORS, extra_inputs=(), raw_cache_fingerprint=None):
    monkeypatch.setattr(run_resume, "__file__", str(project / "src/data/run_resume.py"))
    return run_resume.run_signature(stage, project / "data/processed", horizons,
                                    backend or DummyBackend(), factors, extra_inputs,
                                    raw_cache_fingerprint=raw_cache_fingerprint)


def test_signature_survives_project_relocation_and_code_timestamp_changes(tmp_path, monkeypatch):
    first = tmp_path / "drive_E" / "gtja191"
    second = tmp_path / "drive_G" / "gtja191"
    _tiny_project(first)
    original = _signature(monkeypatch, first)
    shutil.copytree(first, second, copy_function=shutil.copy2)
    source = second / "src/lib/ts_operators.py"
    os.utime(source, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    relocated = _signature(monkeypatch, second)
    assert original == relocated
    text = json.dumps(relocated)
    assert str(first) not in text and str(second) not in text


def test_signature_detects_code_content_even_with_same_size_and_timestamp(tmp_path, monkeypatch):
    project = tmp_path / "project"
    _tiny_project(project)
    original = _signature(monkeypatch, project)
    source = project / "src/lib/ts_operators.py"
    before = source.stat()
    source.write_text("VALUE = 2\n", encoding="utf-8")
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed = _signature(monkeypatch, project)
    assert changed["identity"]["core_code_sha256"] != original["identity"]["core_code_sha256"]
    assert changed["fingerprint"] != original["fingerprint"]


def test_signature_panel_crc_detects_changed_values_with_same_stat(tmp_path, monkeypatch):
    project = tmp_path / "project"
    processed = _tiny_project(project)
    original = _signature(monkeypatch, project)
    panel = processed / "panel.npz"
    before = panel.stat()
    np.savez(panel, close=np.arange(12.0).reshape(4, 3) + 1,
             panel_schema_version=np.array(2))
    os.utime(panel, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert panel.stat().st_size == before.st_size
    changed = _signature(monkeypatch, project)
    old_input, new_input = original["identity"]["inputs"][0], changed["identity"]["inputs"][0]
    assert (old_input["size"], old_input["mtime_ns"]) == (new_input["size"], new_input["mtime_ns"])
    assert old_input["members"] != new_input["members"]
    assert original["fingerprint"] != changed["fingerprint"]


def test_signature_hashes_calendar_content_with_same_stat(tmp_path, monkeypatch):
    project = tmp_path / "project"
    processed = _tiny_project(project)
    original = _signature(monkeypatch, project)
    dates = processed / "dates.npy"
    before = dates.stat()
    np.save(dates, np.array([0, 1, 2, 4], dtype="int64"))
    os.utime(dates, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert dates.stat().st_size == before.st_size
    changed = _signature(monkeypatch, project)
    assert original["fingerprint"] != changed["fingerprint"]
    assert original["identity"]["inputs"][1]["sha256"] != changed["identity"]["inputs"][1]["sha256"]


def test_signature_tracks_horizons_backend_and_factor_set(tmp_path, monkeypatch):
    project = tmp_path / "project"
    _tiny_project(project)
    original = _signature(monkeypatch, project)
    assert original == _signature(monkeypatch, project, factors=reversed(FACTORS))
    assert original["fingerprint"] != _signature(monkeypatch, project, horizons=(5,))["fingerprint"]
    assert original["fingerprint"] != _signature(monkeypatch, project, factors=FACTORS[:2])["fingerprint"]
    assert original["fingerprint"] != _signature(
        monkeypatch, project, backend=DummyBackend(requested="auto"))["fingerprint"]
    assert original["fingerprint"] != _signature(
        monkeypatch, project, backend=DummyBackend("cuda", device={"name": "test GPU"}))["fingerprint"]


def test_step3_signature_includes_stock_order_and_extra_input_contents(tmp_path, monkeypatch):
    project = tmp_path / "project"
    processed = _tiny_project(project)
    industry = project / "industry.csv"
    industry.write_text("stock,industry\nA,X\n", encoding="utf-8")
    original = _signature(monkeypatch, project, stage="step3", extra_inputs=(industry,))
    assert {item["name"] for item in original["identity"]["inputs"]} == {
        "panel.npz", "dates.npy", "stocks.npy", "industry.csv"}
    stock_file = processed / "stocks.npy"
    before = stock_file.stat()
    np.save(stock_file, np.array(["B", "A", "C"]))
    os.utime(stock_file, ns=(before.st_atime_ns, before.st_mtime_ns))
    reordered = _signature(monkeypatch, project, stage="step3", extra_inputs=(industry,))
    assert reordered["fingerprint"] != original["fingerprint"]
    before = industry.stat()
    industry.write_text("stock,industry\nA,Y\n", encoding="utf-8")
    os.utime(industry, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed = _signature(monkeypatch, project, stage="step3", extra_inputs=(industry,))
    assert changed["fingerprint"] != reordered["fingerprint"]


def test_core_signature_shared_but_entrypoint_signature_stage_specific(tmp_path, monkeypatch):
    project = tmp_path / "project"
    _tiny_project(project)
    step2 = _signature(monkeypatch, project)
    step3 = _signature(monkeypatch, project, stage="step3")
    assert step2["identity"]["core_code_sha256"] == step3["identity"]["core_code_sha256"]
    assert step2["identity"]["code_sha256"] != step3["identity"]["code_sha256"]
    assert step2["fingerprint"] != step3["fingerprint"]


@pytest.mark.parametrize('relative', ['src/data/neutral_cache.py', 'scripts/step3_neutralize_ic.py'])
def test_neutral_pipeline_cache_signature_tracks_implementation(tmp_path, monkeypatch, relative):
    project = tmp_path / 'project'
    _tiny_project(project)
    source = project / relative
    source.write_text('VALUE = 1\n', encoding='utf-8')
    original = _signature(monkeypatch, project, stage='step3')
    raw_before = _signature(monkeypatch, project, stage='step2')
    before = source.stat()
    source.write_text('VALUE = 2\n', encoding='utf-8')
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert source.stat().st_size == before.st_size
    assert _signature(monkeypatch, project, stage='step3')['fingerprint'] != original['fingerprint']
    assert _signature(monkeypatch, project, stage='step2') == raw_before


def test_raw_signature_includes_stock_order(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    processed = _tiny_project(project)
    original = _signature(monkeypatch, project, stage='step2')
    assert 'stocks.npy' in {entry['name'] for entry in original['identity']['inputs']}
    stocks = processed / 'stocks.npy'
    before = stocks.stat()
    np.save(stocks, np.array(['B', 'A', 'C']))
    os.utime(stocks, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert _signature(monkeypatch, project, stage='step2')['fingerprint'] != original['fingerprint']


@pytest.mark.parametrize('relative', ['src/data/raw_cache.py', 'src/data/ic_reporting.py', 'src/factors/registry.py'])
def test_raw_signature_tracks_raw_computation_dependencies(tmp_path, monkeypatch, relative):
    project = tmp_path / 'project'
    _tiny_project(project)
    source = project / relative
    source.write_text('VALUE = 1\n', encoding='utf-8')
    original = _signature(monkeypatch, project, stage='step2')
    before = source.stat()
    source.write_text('VALUE = 2\n', encoding='utf-8')
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert _signature(monkeypatch, project, stage='step2')['fingerprint'] != original['fingerprint']


def test_industry_change_invalidates_neutral_signature_but_keeps_raw_cache(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    _tiny_project(project)
    industry = project / 'industry.csv'
    industry.write_text('A,X\n', encoding='utf-8')
    raw = _signature(monkeypatch, project, stage='step2')
    neutral = _signature(monkeypatch, project, stage='step3', extra_inputs=(industry,),
                         raw_cache_fingerprint=raw['fingerprint'])
    before = industry.stat()
    industry.write_text('A,Y\n', encoding='utf-8')
    os.utime(industry, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert _signature(monkeypatch, project, stage='step2') == raw
    assert _signature(monkeypatch, project, stage='step3', extra_inputs=(industry,),
                      raw_cache_fingerprint=raw['fingerprint'])['fingerprint'] != neutral['fingerprint']


def test_neutral_signature_tracks_the_exact_raw_cache_version(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    _tiny_project(project)
    original = _signature(monkeypatch, project, stage='step3', raw_cache_fingerprint='a' * 64)
    assert original['identity']['raw_cache_fingerprint'] == 'a' * 64
    changed = _signature(monkeypatch, project, stage='step3', raw_cache_fingerprint='b' * 64)
    assert changed['fingerprint'] != original['fingerprint']
