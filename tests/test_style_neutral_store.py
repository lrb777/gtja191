"""Storage contracts: atomic publication, verified resume and bounded artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.strategy import style_neutral_store as store


@pytest.fixture
def output_root():
    # Workspace-local scratch also works in Windows restricted-file sandboxes.
    parent = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix=".store-test-", dir=parent) as temporary:
        root = Path(temporary).resolve()
        assert root.is_relative_to(parent)
        yield root


def test_roundtrip_complete_readonly_and_single_file_paths(output_root):
    output = output_root / "stage"
    identity = {"cache_fingerprint": "abc", "axes": "def", "parameters": [1, 0.1]}
    upstream = {"factors": "0123"}
    state = store.begin_stage(output, "scores", identity, upstream=upstream)
    values = np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2]
    state.write_npz("days/20200101.npz", values=values, labels=np.array(["甲", "乙"]))
    state.write_npy("values.npy", values)
    state.write_csv("summary.csv", [{"factor": "x,y", "score": 0.5}], ["factor", "score"])
    state.write_json("metadata.json", {"language": "中文"})
    manifest = state.mark_complete({"n_days": 1})

    assert manifest["complete"] and manifest["extra"] == {"n_days": 1}
    assert manifest == store.load_stage(output, "scores")
    assert state.fingerprint == manifest["fingerprint"]
    reused = store.begin_stage(output, "scores", identity, upstream=upstream)
    assert reused.complete and reused.read_only and reused.reused
    with pytest.raises(store.StoreError, match="read-only"):
        reused.write_json("new.json", {})
    np.testing.assert_array_equal(store.read_npy(reused, "values.npy"), values)
    np.testing.assert_array_equal(store.read_npz(reused, "days/20200101.npz")["values"], values)
    with reused.path_for("summary.csv").open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == [{"factor": "x,y", "score": "0.5"}]


def test_partial_stage_requires_resume_and_skips_verified_artifacts(output_root):
    state = store.begin_stage(output_root, "factors", {"cache": "abc"})
    state.write_npy("done.npy", np.array([1, 2]))
    with pytest.raises(store.StoreError, match="incomplete"):
        store.load_stage(output_root)
    with pytest.raises(store.StoreError, match="--resume"):
        store.begin_stage(output_root, "factors", {"cache": "abc"})
    resumed = store.begin_stage(output_root, "factors", {"cache": "abc"}, resume=True)
    resumed.write_npy("done.npy", np.array([999]))
    np.testing.assert_array_equal(resumed.read_npy("done.npy"), [1, 2])
    resumed.write_npy("next.npy", np.array([3]))
    resumed.mark_complete()
    assert len(store.load_stage(output_root)["files"]) == 2


@pytest.mark.parametrize("new_identity,new_upstream", [
    ({"number": True}, {"previous": "a"}),
    ({"number": 2}, {"previous": "a"}),
    ({"number": 1}, {"previous": "b"}),
])
def test_identity_and_upstream_mismatches_never_overwrite(output_root, new_identity, new_upstream):
    state = store.begin_stage(output_root, "weights", {"number": 1}, upstream={"previous": "a"})
    state.write_json("keep.json", {"keep": "original"})
    state.mark_complete()
    before = (output_root / "manifest.json").read_bytes()
    with pytest.raises(store.StoreError, match="mismatch"):
        store.begin_stage(output_root, "weights", new_identity, resume=True, upstream=new_upstream)
    assert (output_root / "manifest.json").read_bytes() == before
    assert json.loads((output_root / "keep.json").read_text()) == {"keep": "original"}


@pytest.mark.parametrize("relative", [
    "../escape", "a/../escape", "/absolute", "C:/absolute", "a//b", "a/./b",
    "a:stream", "manifest.json", "NUL.txt", "a.", "a/b ", "a/*",
])
def test_unsafe_artifact_paths_are_rejected(output_root, relative):
    state = store.begin_stage(output_root, "factors", {})
    with pytest.raises(store.StoreError, match="[Uu]nsafe|reserved"):
        state.write_json(relative, {})


def test_nonempty_unknown_output_is_not_initialized(output_root):
    existing = output_root / "keep.txt"
    existing.write_text("existing", encoding="utf-8")
    with pytest.raises(store.StoreError, match="nonempty"):
        store.begin_stage(output_root, "factors", {})
    assert existing.read_text() == "existing"
    assert not (output_root / "manifest.json").exists()


@pytest.mark.parametrize("complete", [False, True])
def test_corrupt_artifact_is_rejected_on_open_and_resume(output_root, complete):
    state = store.begin_stage(output_root, "factors", {})
    state.write_npy("values.npy", np.arange(4))
    if complete:
        state.mark_complete()
    (output_root / "values.npy").write_bytes(b"corrupt")
    with pytest.raises(store.StoreError, match="checksum/size"):
        store.begin_stage(output_root, "factors", {}, resume=True)
    with pytest.raises(store.StoreError):
        store.load_stage(output_root)


def test_manifest_fingerprint_and_stage_are_verified(output_root):
    state = store.begin_stage(output_root, "factors", {})
    state.mark_complete()
    with pytest.raises(store.StoreError, match="Expected stage"):
        store.load_stage(output_root, "weights")
    path = output_root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["extra"] = {"tampered": True}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(store.StoreError, match="fingerprint"):
        store.load_stage(output_root)


def test_failed_manifest_commit_is_resumable_and_preserves_existing_bytes(output_root, monkeypatch):
    state = store.begin_stage(output_root, "factors", {})
    atomic_write = store._atomic_write

    def fail_manifest(path, writer, **kwargs):
        if kwargs.get("replace_manifest"):
            raise OSError("injected manifest publication failure")
        return atomic_write(path, writer, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_atomic_write", fail_manifest)
        with pytest.raises(OSError, match="injected"):
            state.write_npy("orphan.npy", np.arange(5))
        assert "orphan.npy" not in state.manifest["files"]
        with pytest.raises(OSError, match="injected"):
            state.mark_complete()
        assert not state.complete

    resumed = store.begin_stage(output_root, "factors", {}, resume=True)
    original_bytes = (output_root / "orphan.npy").read_bytes()
    with pytest.raises(store.StoreError, match="overwrite"):
        resumed.write_npy("orphan.npy", np.arange(6))
    assert (output_root / "orphan.npy").read_bytes() == original_bytes
    resumed.write_npy("orphan.npy", np.arange(5))
    resumed.mark_complete()
    np.testing.assert_array_equal(store.read_npy(output_root, "orphan.npy"), np.arange(5))


def test_large_arrays_and_csv_are_bounded_and_reconstructed(output_root, monkeypatch):
    monkeypatch.setattr(store, "MAX_FILE_BYTES", 16384)
    monkeypatch.setattr(store, "_HEADER_ALLOWANCE", 1024)
    state = store.begin_stage(output_root, "factors", {})
    values = np.arange(8000, dtype=np.float64).reshape(100, 80)[:, ::2]
    state.write_npy("large.npy", values)
    state.write_npz("large.npz", values=values, empty=np.empty((0, 3)), scalar=np.array(7))
    state.write_csv("large.csv", ({"i": i, "text": str(i) * 100} for i in range(150)), ["i", "text"])
    state.mark_complete()

    stage = store.open_stage(output_root, "factors")
    np.testing.assert_array_equal(stage.read_npy("large.npy"), values)
    arrays = stage.read_npz("large.npz")
    np.testing.assert_array_equal(arrays["values"], values)
    assert arrays["empty"].shape == (0, 3)
    assert arrays["scalar"].shape == () and arrays["scalar"] == 7
    with pytest.raises(store.StoreError, match="sharded"):
        stage.path_for("large.csv")
    rows = []
    for entry in stage.manifest["files"]["large.csv"]["files"]:
        with (output_root / entry["path"]).open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    assert [int(row["i"]) for row in rows] == list(range(150))
    assert all(path.stat().st_size <= store.MAX_FILE_BYTES for path in output_root.rglob("*") if path.is_file())


def test_open_handle_reads_only_target_and_caches_unchanged_checksums(output_root, monkeypatch):
    state = store.begin_stage(output_root, "factors", {})
    state.write_npy("a.npy", np.arange(3))
    state.write_npy("b.npy", np.arange(4))
    state.mark_complete()
    handle = store.open_stage(output_root)
    original = store.sha256_file
    hashed = []

    def tracked(path):
        hashed.append(Path(path).name)
        return original(path)

    monkeypatch.setattr(store, "sha256_file", tracked)
    handle.read_npy("a.npy")
    handle.read_npy("a.npy")
    assert hashed == ["a.npy"]
    (output_root / "a.npy").write_bytes(b"modified")
    with pytest.raises(store.StoreError, match="checksum/size"):
        handle.read_npy("a.npy")
    assert hashed == ["a.npy", "a.npy"]


def test_atomic_writes_fsync_before_replace(output_root, monkeypatch):
    state = store.begin_stage(output_root, "factors", {})
    original_fsync, original_replace = store.os.fsync, store.os.replace
    events = []

    def fsync(fd):
        events.append("fsync")
        return original_fsync(fd)

    def replace(source, destination):
        assert events[-1] == "fsync"
        events.append("replace")
        return original_replace(source, destination)

    monkeypatch.setattr(store.os, "fsync", fsync)
    monkeypatch.setattr(store.os, "replace", replace)
    state.write_json("small.json", {"x": 1})
    assert events == ["fsync", "replace", "fsync", "replace"]
    assert not list(output_root.rglob(".stage-tmp-*"))


def test_strict_canonical_json_rejects_arrays_nonfinite_and_object_arrays(output_root):
    assert store.canonical_fingerprint({"b": 2, "a": [1]}) == store.canonical_fingerprint({"a": (1,), "b": 2})
    state = store.begin_stage(output_root, "factors", {})
    with pytest.raises(TypeError, match="ndarray"):
        state.write_json("bad.json", {"array": np.arange(3)})
    with pytest.raises(TypeError, match="Object arrays"):
        state.write_npy("bad.npy", np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        state.mark_complete({"value": float("nan")})
    assert not state.complete
    assert not store._read_manifest(output_root, require_complete=False)["complete"]
