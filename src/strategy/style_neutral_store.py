"""Verified, resumable storage for the independent style-neutral stages.

The manifest is the commit record.  A stage is reusable only after
``mark_complete``; a partial directory requires ``resume=True``.  The identity
should contain parameters and input-content/axis hashes, not machine paths.
Completed stages are read-only and all recorded files are checked on opening.

Typical use::

    state = begin_stage(out, "scores", identity, upstream={"factors": previous_fp})
    if not state.reused:
        state.write_npz("batches/00000.npz", values=values, dates=dates)
        state.mark_complete({"n_batches": 1})
    arrays = read_npz(out, "batches/00000.npz")

All physical files, including temporary files, are limited to 256 MiB by
default.  Large arrays are flattened in bounded chunks and represented by
manifest descriptors; use ``read_npy``/``read_npz`` rather than assuming that a
large logical artifact is a single physical file.  Those convenience readers
reconstruct the whole array in memory, so callers should also batch large
research datasets by time/factor.  Only one writer may use a stage directory
at a time.  No existing artifact with different bytes is overwritten.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence
import zipfile

import numpy as np


SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
MAX_FILE_BYTES = 256 * 1024 * 1024
# Leave ample room for NPY headers, ZIP directory records and dtype descriptors.
_HEADER_ALLOWANCE = 1024 * 1024
_HASH_BLOCK_BYTES = 8 * 1024 * 1024
_RESERVED = {"stage", "schema_version", "identity", "fingerprint", "upstream", "complete", "files"}


class StoreError(RuntimeError):
    """An existing stage, manifest or artifact cannot be safely reused."""


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        raise TypeError("ndarray values belong in NPY/NPZ artifacts, not JSON")
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("JSON mappings require string keys")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return strict, deterministic UTF-8-ready JSON (no NaN or arrays)."""
    return json.dumps(_json_value(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def canonical_fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


fingerprint_json = canonical_fingerprint


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(relative: str | os.PathLike[str]) -> str:
    raw = os.fspath(relative).replace("\\", "/")
    parts = raw.split("/")
    if (not raw or "\x00" in raw or ":" in raw or raw.startswith("/")
            or any(part in {"", ".", ".."} for part in parts)
            or PurePosixPath(raw).is_absolute()):
        raise StoreError(f"Unsafe relative artifact path: {relative!r}")
    reserved_names = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    reserved_names.update(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10))
    if any(part.endswith((".", " ")) or any(char in part for char in '<>"|?*')
           or part.split(".", 1)[0].upper() in reserved_names for part in parts):
        raise StoreError(f"Unsafe Windows artifact path: {relative!r}")
    if raw == MANIFEST_NAME:
        raise StoreError(f"{MANIFEST_NAME} is reserved for the stage manifest")
    return raw


def _artifact_path(root: Path, relative: str) -> Path:
    relative = _relative(relative)
    current = root
    for part in relative.split("/"):
        current = current / part
        if current.is_symlink():
            raise StoreError(f"Symlink artifact paths are forbidden: {current}")
    # Also rejects Windows junctions that resolve outside the selected root.
    try:
        current.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise StoreError(f"Artifact escapes its stage directory: {relative}") from exc
    return current


def _stage_root(path: str | os.PathLike[str]) -> Path:
    result = Path(path).expanduser()
    if result.name == MANIFEST_NAME and result.is_file():
        result = result.parent
    return result.resolve()


def verify_file(root_or_path: str | os.PathLike[str],
                entry: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verify a manifest file entry; without ``entry``, describe a single file."""
    if entry is None:
        path = Path(root_or_path)
    else:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str):
            raise StoreError("Malformed artifact file entry")
        path = _artifact_path(_stage_root(root_or_path), entry["path"])
    if not path.is_file() or path.is_symlink():
        raise StoreError(f"Missing or unsafe artifact: {path}")
    actual = {"path": entry["path"] if entry is not None else str(path),
              "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if actual["size_bytes"] > MAX_FILE_BYTES:
        raise StoreError(f"Artifact exceeds the {MAX_FILE_BYTES}-byte limit: {path}")
    if entry is not None:
        if (not isinstance(entry.get("size_bytes"), int)
                or actual["size_bytes"] != entry["size_bytes"]
                or actual["sha256"] != entry.get("sha256")):
            raise StoreError(f"Artifact checksum/size mismatch: {path}")
    return actual


def _manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    return canonical_fingerprint({key: value for key, value in manifest.items()
                                  if key != "fingerprint"})


def _read_manifest(root: Path, expected_stage: str | None = None,
                   require_complete: bool = True) -> dict[str, Any]:
    path = root / MANIFEST_NAME
    if path.is_symlink() or not path.is_file():
        raise StoreError(f"Missing or unsafe stage manifest: {path}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise StoreError(f"Oversized stage manifest: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"Cannot read stage manifest: {path}") from exc
    if (not isinstance(manifest, dict) or not _RESERVED.issubset(manifest)
            or manifest.get("schema_version") != SCHEMA_VERSION
            or not isinstance(manifest.get("stage"), str)
            or not isinstance(manifest.get("identity"), dict)
            or not isinstance(manifest.get("upstream"), dict)
            or not isinstance(manifest.get("files"), dict)
            or not isinstance(manifest.get("complete"), bool)):
        raise StoreError(f"Invalid or unsupported stage manifest: {path}")
    if expected_stage is not None and manifest["stage"] != expected_stage:
        raise StoreError(f"Expected stage {expected_stage!r}, found {manifest['stage']!r}")
    try:
        expected = _manifest_fingerprint(manifest)
    except (TypeError, ValueError) as exc:
        raise StoreError(f"Invalid JSON values in stage manifest: {path}") from exc
    if manifest["fingerprint"] != expected:
        raise StoreError(f"Stage manifest fingerprint mismatch: {path}")
    if require_complete and not manifest["complete"]:
        raise StoreError(f"Stage is incomplete; resume it before consuming: {root}")
    seen: set[str] = set()
    for logical, artifact in manifest["files"].items():
        _relative(logical)
        if (not isinstance(artifact, dict) or not isinstance(artifact.get("kind"), str)
                or not isinstance(artifact.get("files"), list) or not artifact["files"]):
            raise StoreError(f"Malformed artifact descriptor: {logical}")
        for entry in artifact["files"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise StoreError(f"Malformed physical file descriptor: {logical}")
            normal = _relative(entry["path"]).casefold()
            if normal in seen:
                raise StoreError(f"Duplicate physical artifact path: {entry['path']}")
            seen.add(normal)
            verify_file(root, entry)
    return manifest


def load_stage(path: str | os.PathLike[str],
               expected_stage: str | None = None) -> dict[str, Any]:
    """Load a complete stage after checking its manifest and every artifact."""
    return _read_manifest(_stage_root(path), expected_stage, require_complete=True)


class _LimitedWriter:
    """Keep NPY/ZIP writes bounded, including during temporary-file creation."""

    def __init__(self, raw: Any, limit: int):
        self.raw, self.limit = raw, limit

    def write(self, value: Any) -> int:
        if self.raw.tell() + len(value) > self.limit:
            raise StoreError(f"Physical artifact would exceed {self.limit} bytes")
        return self.raw.write(value)

    def seek(self, offset: int, whence: int = 0) -> int:
        result = self.raw.seek(offset, whence)
        if result < 0 or result > self.limit:
            raise StoreError("Artifact seek exceeds its size limit")
        return result

    def tell(self) -> int:
        return self.raw.tell()

    def flush(self) -> None:
        self.raw.flush()


def _atomic_write(path: Path, writer: Callable[[Any], Any],
                  *, replace_manifest: bool = False) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".stage-tmp-", dir=path.parent)
    temporary = Path(temp_name)
    try:
        with os.fdopen(fd, "w+b") as raw:
            writer(_LimitedWriter(raw, MAX_FILE_BYTES))
            raw.flush()
            os.fsync(raw.fileno())
        result = {"size_bytes": temporary.stat().st_size,
                  "sha256": sha256_file(temporary)}
        if path.exists() and not replace_manifest:
            if path.is_symlink() or not path.is_file():
                raise StoreError(f"Refusing to replace an existing artifact: {path}")
            if path.stat().st_size != result["size_bytes"] or sha256_file(path) != result["sha256"]:
                raise StoreError(f"Refusing to overwrite different existing bytes: {path}")
            # A crash can commit an artifact immediately before its manifest.
            # Identical orphaned bytes can be safely registered on resume.
        else:
            os.replace(temporary, path)
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def _array(value: Any) -> np.ndarray:
    result = np.asarray(value)
    if result.dtype.hasobject:
        raise TypeError("Object arrays are forbidden; use numeric or fixed-width string dtypes")
    return result


def _array_metadata(array: np.ndarray) -> dict[str, Any]:
    return {"shape": list(array.shape), "dtype": np.lib.format.dtype_to_descr(array.dtype)}


def _restore_dtype(descriptor: Any) -> np.dtype:
    # JSON converts structured field-name/title tuples to lists.
    if isinstance(descriptor, list):
        fields = []
        for field in descriptor:
            name = tuple(field[0]) if isinstance(field[0], list) else field[0]
            dtype = _restore_dtype(field[1])
            fields.append((name, dtype, tuple(field[2])) if len(field) == 3 else (name, dtype))
        return np.dtype(fields)
    return np.dtype(descriptor)


class State:
    """One stage writer. Use ``begin_stage`` to construct and validate it."""

    def __init__(self, root: Path, manifest: dict[str, Any]):
        self.root = self.path = root
        self.manifest = manifest
        self.read_only = bool(manifest["complete"])
        self.reused = self.read_only
        self._verified: dict[str, tuple[Any, ...]] = {}

    @property
    def complete(self) -> bool:
        return bool(self.manifest["complete"])

    @property
    def fingerprint(self) -> str:
        return self.manifest["fingerprint"]

    def _verify(self, entry: Mapping[str, Any]) -> None:
        path = _artifact_path(self.root, entry["path"])
        if not path.is_file() or path.is_symlink():
            raise StoreError(f"Missing or unsafe artifact: {path}")
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                     stat.st_ctime_ns, entry["size_bytes"], entry["sha256"])
        if self._verified.get(entry["path"]) != signature:
            verify_file(self.root, entry)
            self._verified[entry["path"]] = signature

    def path_for(self, relative: str) -> Path:
        """Return a verified physical path for an unsharded artifact."""
        relative = _relative(relative)
        item = self.manifest["files"].get(relative)
        if item is None:
            raise StoreError(f"Artifact is not recorded in the stage: {relative}")
        if len(item["files"]) != 1 or item["files"][0]["path"] != relative:
            raise StoreError(f"Artifact is sharded; use its manifest-aware reader: {relative}")
        self._verify(item["files"][0])
        return _artifact_path(self.root, relative)

    def _save(self) -> None:
        fingerprint = _manifest_fingerprint(self.manifest)
        encoded = canonical_json({**self.manifest, "fingerprint": fingerprint}).encode("utf-8") + b"\n"
        _atomic_write(self.root / MANIFEST_NAME, lambda handle: handle.write(encoded),
                      replace_manifest=True)
        self.manifest["fingerprint"] = fingerprint

    def _existing(self, relative: str, kinds: set[str]) -> dict[str, Any] | None:
        relative = _relative(relative)
        item = self.manifest["files"].get(relative)
        if item is not None:
            if item["kind"] not in kinds:
                raise StoreError(f"Artifact kind changed for {relative}")
            for entry in item["files"]:
                self._verify(entry)
            return item
        if self.read_only:
            raise StoreError(f"Completed stage is read-only; missing artifact: {relative}")
        if any(key.casefold() == relative.casefold() for key in self.manifest["files"]):
            raise StoreError(f"Artifact path differs only by case: {relative}")
        return None

    def _file(self, relative: str, writer: Callable[[Any], Any]) -> dict[str, Any]:
        relative = _relative(relative)
        for artifact in self.manifest["files"].values():
            if any(item["path"].casefold() == relative.casefold() for item in artifact["files"]):
                raise StoreError(f"Physical file already belongs to another artifact: {relative}")
        return {"path": relative, **_atomic_write(_artifact_path(self.root, relative), writer)}

    def _record(self, relative: str, item: dict[str, Any]) -> dict[str, Any]:
        self.manifest["files"][_relative(relative)] = item
        try:
            self._save()
        except BaseException:
            del self.manifest["files"][_relative(relative)]
            raise
        return item

    def write_json(self, relative: str, value: Any) -> dict[str, Any]:
        if (existing := self._existing(relative, {"json"})) is not None:
            return existing
        encoded = canonical_json(value).encode("utf-8") + b"\n"
        return self._record(relative, {"kind": "json", "files": [
            self._file(relative, lambda handle: handle.write(encoded))]})

    def _array_parts(self, relative: str, array: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        payload = MAX_FILE_BYTES - _HEADER_ALLOWANCE
        if payload <= 0 or array.dtype.itemsize > payload:
            raise StoreError("A single array element/header exceeds the physical file limit")
        per_part = max(1, payload // max(array.dtype.itemsize, 1))
        descriptors = []
        files = []
        for index, start in enumerate(range(0, max(array.size, 1), per_part)):
            stop = min(array.size, start + per_part)
            # flat slicing materializes at most one bounded chunk, even for
            # noncontiguous arrays and memory-mapped source arrays.
            part = array.flat[start:stop]
            name = f"{relative}.parts/{index:06d}.npy"
            files.append(self._file(name, lambda handle, part=part: np.save(handle, part, allow_pickle=False)))
            descriptors.append({"path": name, "start": start, "stop": stop})
        return files, {**_array_metadata(array), "parts": descriptors}

    def write_npy(self, relative: str, array: Any) -> dict[str, Any]:
        if (existing := self._existing(relative, {"npy", "npy-sharded"})) is not None:
            return existing
        values = _array(array)
        if values.nbytes + _HEADER_ALLOWANCE <= MAX_FILE_BYTES:
            item = {"kind": "npy", "arrays": _array_metadata(values), "files": [
                self._file(relative, lambda handle: np.save(handle, values, allow_pickle=False))]}
        else:
            files, metadata = self._array_parts(_relative(relative), values)
            item = {"kind": "npy-sharded", "arrays": metadata, "files": files}
        return self._record(relative, item)

    def write_npz(self, relative: str, **arrays: Any) -> dict[str, Any]:
        if (existing := self._existing(relative, {"npz", "npz-sharded"})) is not None:
            return existing
        values = {}
        for name, value in arrays.items():
            if not name or any(character in name for character in ("/", "\\", "\x00")) or name in {".", ".."}:
                raise StoreError(f"Unsafe NPZ array key: {name!r}")
            values[name] = _array(value)
        estimate = sum(array.nbytes for array in values.values()) + _HEADER_ALLOWANCE * max(1, len(values))
        if estimate <= MAX_FILE_BYTES:
            def write_archive(handle: Any) -> None:
                with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                    for name, array in values.items():
                        with archive.open(name + ".npy", "w", force_zip64=True) as member:
                            np.lib.format.write_array(member, array, allow_pickle=False)
            item = {"kind": "npz", "arrays": {name: _array_metadata(value) for name, value in values.items()},
                    "files": [self._file(relative, write_archive)]}
        else:
            metadata = {}
            files = []
            for name, array in values.items():
                key = hashlib.sha256(name.encode("utf-8")).hexdigest()
                parts, metadata[name] = self._array_parts(f"{_relative(relative)}.arrays/{key}", array)
                files.extend(parts)
            item = {"kind": "npz-sharded", "arrays": metadata, "files": files}
        return self._record(relative, item)

    def write_csv(self, relative: str, rows: Iterable[Mapping[str, Any] | Sequence[Any]],
                  fields: Sequence[str]) -> dict[str, Any]:
        if (existing := self._existing(relative, {"csv"})) is not None:
            return existing
        names = list(fields)
        if not names or any(not isinstance(name, str) for name in names) or len(set(names)) != len(names):
            raise ValueError("CSV fields must be nonempty, unique strings")

        def encode_row(row: Sequence[Any]) -> bytes:
            if any(isinstance(value, np.ndarray) for value in row):
                raise TypeError("ndarray values belong in NPY/NPZ artifacts, not CSV cells")
            output = io.StringIO(newline="")
            csv.writer(output, lineterminator="\n").writerow(row)
            return output.getvalue().encode("utf-8")

        header = encode_row(names)
        if len(header) > MAX_FILE_BYTES:
            raise StoreError("CSV header exceeds physical file limit")
        buffer = [header]
        size = len(header)
        count = 0
        files = []

        def flush_part() -> None:
            name = _relative(relative) if not files else f"{_relative(relative)}.parts/{len(files):06d}.csv"
            def write_rows(handle: Any) -> None:
                for encoded in buffer:
                    handle.write(encoded)
            files.append(self._file(name, write_rows))

        for row in rows:
            if isinstance(row, Mapping):
                if set(row) - set(names):
                    raise ValueError("CSV row contains fields outside the declared columns")
                values = [row.get(name, "") for name in names]
            else:
                values = list(row)
                if len(values) != len(names):
                    raise ValueError("CSV row length differs from the declared columns")
            encoded = encode_row(values)
            if len(header) + len(encoded) > MAX_FILE_BYTES:
                raise StoreError("A single CSV row exceeds the physical file limit")
            if size + len(encoded) > MAX_FILE_BYTES:
                flush_part()
                buffer, size = [header], len(header)
            buffer.append(encoded)
            size += len(encoded)
            count += 1
        flush_part()
        return self._record(relative, {"kind": "csv", "fields": names, "rows": count, "files": files})

    def mark_complete(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self.read_only:
            return self.manifest
        # Recheck all committed files immediately before publishing completion.
        for artifact in self.manifest["files"].values():
            for entry in artifact["files"]:
                # Completion deliberately bypasses the read cache.
                verify_file(self.root, entry)
        clean_extra = _json_value(dict(extra)) if extra is not None else None
        if clean_extra is not None:
            canonical_json(clean_extra)
        old_extra = self.manifest.get("extra")
        had_extra = "extra" in self.manifest
        if clean_extra is not None:
            self.manifest["extra"] = clean_extra
        self.manifest["complete"] = True
        try:
            self._save()
        except BaseException:
            self.manifest["complete"] = False
            if had_extra:
                self.manifest["extra"] = old_extra
            else:
                self.manifest.pop("extra", None)
            raise
        self.read_only = True
        return self.manifest

    def read_npz(self, relative: str) -> dict[str, np.ndarray]:
        return read_npz(self, relative)

    def read_npy(self, relative: str) -> np.ndarray:
        return read_npy(self, relative)


def begin_stage(output: str | os.PathLike[str], stage: str,
                identity: Mapping[str, Any], resume: bool = False,
                upstream: Mapping[str, Any] | None = None) -> State:
    """Create a new stage or validate/reuse one with exactly the same identity.

    Existing complete stages can be reused without ``resume``.  Existing partial
    stages require ``resume=True`` and all committed artifacts must still match.
    Unknown nonempty directories, identity mismatches and corruption are errors.
    """
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("stage must be a nonempty string")
    clean_identity = _json_value(dict(identity))
    clean_upstream = _json_value(dict(upstream or {}))
    # Validate finite numbers and types before creating anything on disk.
    canonical_json({"identity": clean_identity, "upstream": clean_upstream})
    root = _stage_root(output)
    if root.exists() and not root.is_dir():
        raise StoreError(f"Stage output is not a directory: {root}")
    if (root / MANIFEST_NAME).exists():
        manifest = _read_manifest(root, stage, require_complete=False)
        if (canonical_json(manifest["identity"]) != canonical_json(clean_identity)
                or canonical_json(manifest["upstream"]) != canonical_json(clean_upstream)):
            raise StoreError(f"Stage identity/upstream mismatch; choose a new output directory: {root}")
        if not manifest["complete"] and not resume:
            raise StoreError(f"Partial stage exists; pass --resume to continue: {root}")
        return State(root, manifest)
    if root.exists() and any(root.iterdir()):
        raise StoreError(f"Refusing to initialize a nonempty directory without a manifest: {root}")
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"stage": stage, "schema_version": SCHEMA_VERSION, "identity": clean_identity,
                "upstream": clean_upstream, "complete": False, "files": {}}
    state = State(root, manifest)
    state._save()
    return state


def open_stage(path: str | os.PathLike[str], expected_stage: str | None = None) -> State:
    """Verify a complete stage once and return a read-only handle for reads."""
    root = _stage_root(path)
    return State(root, load_stage(root, expected_stage))


def _read_context(stage: State | str | os.PathLike[str], relative: str) -> tuple[Path, dict[str, Any]]:
    if isinstance(stage, State):
        root, manifest = stage.root, stage.manifest
    else:
        root = _stage_root(stage)
        manifest = load_stage(root)
    relative = _relative(relative)
    if relative not in manifest["files"]:
        raise StoreError(f"Artifact is not recorded in the stage: {relative}")
    item = manifest["files"][relative]
    for entry in item["files"]:
        if isinstance(stage, State):
            stage._verify(entry)
        else:
            verify_file(root, entry)
    return root, item


def _read_parts(root: Path, metadata: Mapping[str, Any]) -> np.ndarray:
    dtype = _restore_dtype(metadata["dtype"])
    shape = tuple(metadata["shape"])
    array = np.empty(shape, dtype=dtype)
    flat = array.reshape(-1)
    position = 0
    for part in metadata["parts"]:
        if part["start"] != position or part["stop"] < position:
            raise StoreError("Noncontiguous array shard descriptor")
        values = np.load(_artifact_path(root, part["path"]), allow_pickle=False)
        if values.dtype != dtype or values.shape != (part["stop"] - position,):
            raise StoreError("Array shard dtype/shape differs from its manifest")
        flat[position:part["stop"]] = values
        position = part["stop"]
    if position != array.size:
        raise StoreError("Array shards do not cover the declared shape")
    return array


def read_npy(stage: State | str | os.PathLike[str], relative: str) -> np.ndarray:
    root, item = _read_context(stage, relative)
    if item["kind"] == "npy-sharded":
        return _read_parts(root, item["arrays"])
    if item["kind"] != "npy":
        raise StoreError(f"Artifact is not NPY: {relative}")
    return np.load(_artifact_path(root, item["files"][0]["path"]), allow_pickle=False)


def read_npz(stage: State | str | os.PathLike[str], relative: str) -> dict[str, np.ndarray]:
    root, item = _read_context(stage, relative)
    if item["kind"] == "npz-sharded":
        return {name: _read_parts(root, metadata) for name, metadata in item["arrays"].items()}
    if item["kind"] != "npz":
        raise StoreError(f"Artifact is not NPZ: {relative}")
    with np.load(_artifact_path(root, item["files"][0]["path"]), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}
