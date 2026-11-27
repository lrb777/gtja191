"""Exact daily pairwise Spearman correlation and rolling factor selection.

Each pair is ranked on its own historical joint finite stock sample.  Daily
correlations are cached before taking absolute values, so the cache retains
enough information to audit ``mean(abs(rho))``.  No future row is requested by
``mean_abs(a, b, start, end)``: the interval is always half open.

The cache is single-writer.  Use it as a context manager, or call ``close``.
Its OS file lock is released even if a process is terminated.  The persistent
``.writer.lock`` file must not be removed: its existence is not a held lock.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import re
import socket
import uuid

import numpy as np
from scipy import __version__ as _SCIPY_VERSION
from scipy.stats import rankdata


_ALGORITHM = "exact_daily_pairwise_spearman_v1"
_HEX = re.compile(r"[0-9a-f]{64}")


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


def _name(value):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("factor names must be nonempty strings without surrounding whitespace")
    return value


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (ValueError, TypeError) as exc:
        raise ValueError("cache identity must contain finite JSON-serializable values") from exc


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_read(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read correlation cache metadata: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"invalid correlation cache metadata: {path}")
    return value


def _json_write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".pending_" + uuid.uuid4().hex)
    try:
        with temporary.open("xb") as stream:
            stream.write(_canonical(value))
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _file_lock(stream, acquire):
    """Hold an OS lock whose lifetime ends when its handle/process closes."""
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), (fcntl.LOCK_EX | fcntl.LOCK_NB) if acquire else fcntl.LOCK_UN)


def daily_pair_spearman(a, b, eligible, min_stocks=20):
    """Return rho and count on this pair's own eligible, finite stock sample.

    Ties use average ranks.  A constant rank vector, or fewer than
    ``min_stocks`` observations, produces NaN rather than zero correlation.
    """
    minimum = _integer(min_stocks, "min_stocks", 2)
    a, b, eligible = np.asarray(a), np.asarray(b), np.asarray(eligible)
    if (a.ndim != 1 or b.shape != a.shape or eligible.shape != a.shape
            or eligible.dtype != np.bool_ or a.dtype.kind not in "fiu"
            or b.dtype.kind not in "fiu"):
        raise ValueError("daily factor rows and a boolean eligible mask must have the same 1D shape")
    joint = eligible & np.isfinite(a) & np.isfinite(b)
    count = int(joint.sum())
    if count < minimum:
        return float("nan"), count
    ar = rankdata(a[joint], method="average")
    br = rankdata(b[joint], method="average")
    ar -= ar.mean()
    br -= br.mean()
    denominator = float(np.linalg.norm(ar) * np.linalg.norm(br))
    if denominator == 0 or not np.isfinite(denominator):
        return float("nan"), count
    value = float(np.dot(ar, br) / denominator)
    if not np.isfinite(value):
        return float("nan"), count
    return float(np.clip(value, -1.0, 1.0)), count


def rank_candidates(ic, factor_names, t, *, lookback=1250, holding_days=5,
                    min_ic_days=1000):
    """Rank by absolute signed mean IC on a complete historical calendar window.

    The window is ``[t-lookback, t)``; labels for signal index s are available
    only when ``s+holding_days <= t`` (selection takes place after t's close).
    Invalid/zero-mean factors are returned in ``exclusions`` and never assigned
    an invented direction.  Tie-breaking uses the factor name.
    """
    t = _integer(t, "t", 0)
    lookback = _integer(lookback, "lookback")
    holding_days = _integer(holding_days, "holding_days")
    min_ic_days = _integer(min_ic_days, "min_ic_days")
    values = np.asarray(ic)
    names = [_name(name) for name in factor_names]
    if (values.ndim != 2 or values.shape[1] != len(names)
            or values.dtype.kind not in "fiu" or not names
            or len(set(names)) != len(names)):
        raise ValueError("IC must be a numeric date-by-factor matrix with unique factor names")
    if t < lookback or t > len(values):
        raise ValueError("a complete lookback window is required; historical windows are never shortened")
    start = t - lookback
    # Inclusive maturity at s=t-h is represented by this exclusive bound.
    end = max(start, min(t, t - holding_days + 1))
    block = np.asarray(values[start:end], dtype=np.float64)
    finite = np.isfinite(block)
    counts = finite.sum(axis=0)
    sums = np.where(finite, block, 0.0).sum(axis=0)
    means = np.full(len(names), np.nan, dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts > 0)
    candidates, exclusions = [], []
    for j, name in enumerate(names):
        mean = float(means[j])
        row = {"factor": name, "ic_mean": mean if np.isfinite(mean) else None,
               "ic_days": int(counts[j]),
               "direction": int(np.sign(mean)) if np.isfinite(mean) else 0}
        if counts[j] < min_ic_days:
            row["reason"] = "insufficient_mature_ic_days"
        elif not np.isfinite(mean):
            row["reason"] = "nonfinite_ic_mean"
        elif mean == 0:
            row["reason"] = "zero_ic_mean"
        else:
            candidates.append(row)
            continue
        exclusions.append(row)
    candidates.sort(key=lambda row: (-abs(row["ic_mean"]), row["factor"]))
    return candidates, exclusions


def select_uncorrelated(candidates, correlation, *, threshold=0.7):
    """Greedy priority-preserving maximal set, with no fixed factor count.

    This is a sequential filter, not a maximum-cardinality independent-set
    solver.  Unknown correlations reject the candidate conservatively.
    """
    if (isinstance(threshold, bool) or not np.isscalar(threshold)
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be finite and in [0,1]")
    if not callable(correlation):
        raise ValueError("correlation must be callable")
    candidates = list(candidates)
    if any(not isinstance(row, Mapping) for row in candidates):
        raise ValueError("candidates must contain mappings")
    names = [_name(row.get("factor")) for row in candidates]
    if len(set(names)) != len(names):
        raise ValueError("candidate factor names must be unique")
    selected, rejected, comparisons = [], [], []
    for source in candidates:
        row = dict(source)
        for old in selected:
            report = correlation(row["factor"], old["factor"])
            if not isinstance(report, Mapping):
                raise ValueError("correlation callback must return a mapping")
            try:
                rho = float(report["mean_abs"])
                days = _integer(report["valid_days"], "valid_days", 0)
                total = _integer(report["total_days"], "total_days")
            except (KeyError, TypeError) as exc:
                raise ValueError("invalid correlation callback diagnostics") from exc
            if days > total or (np.isfinite(rho) and not 0 <= rho <= 1):
                raise ValueError("invalid correlation mean or sample count")
            if np.isinf(rho):
                raise ValueError("infinite correlation is invalid")
            comparisons.append({"factor": row["factor"], "selected_factor": old["factor"],
                                "mean_abs": rho, "valid_days": days, "total_days": total})
            if not np.isfinite(rho) or rho >= threshold:
                row.update(reason="insufficient_correlation_days" if not np.isfinite(rho)
                           else "correlation_at_or_above_threshold", blocker=old["factor"],
                           mean_abs=rho, valid_days=days, total_days=total)
                rejected.append(row)
                break
        else:
            selected.append(row)
    return selected, rejected, comparisons


class DailyCorrelationCache:
    """Versioned single-writer cache of exact daily correlations for each pair.

    ``factor_loader(name)`` returns a numeric (dates, stocks) panel, normally a
    memory map prepared by the caller.  Factor panels are not kept resident by
    this cache.  Only requested missing dates are read and computed.

    Each pair has an atomic JSON commit record referring to an immutable,
    SHA-256-verified NPZ blob.  Interruptions before JSON publication preserve
    the previous usable pair version.  A later call reuses the computed daily
    values and calculates only the newly requested dates.
    """

    def __init__(self, folder, identity, factor_loader, eligible, *, min_stocks=20):
        if not isinstance(identity, dict) or not callable(factor_loader):
            raise ValueError("identity must be a dictionary and factor_loader must be callable")
        minimum = _integer(min_stocks, "min_stocks", 2)
        eligible = np.asarray(eligible)
        if (eligible.ndim != 2 or eligible.dtype != np.bool_
                or not all(eligible.shape) or eligible.shape[1] > np.iinfo(np.int32).max):
            raise ValueError("eligible must be a nonempty boolean date-by-stock matrix")
        self._eligible = np.array(eligible, dtype=np.bool_, order="C", copy=True)
        self._factor_loader = factor_loader
        self._min_stocks = minimum
        self._shape = self._eligible.shape
        self._closed = True
        self._lock_token = None
        self._lock_stream = None
        self._has_lock = False
        # Canonical round-trip detaches caller mutations from the cache identity.
        self.identity = {
            "schema_version": 1, "algorithm": _ALGORITHM,
            "algorithm_source_sha256": _digest(Path(__file__)),
            "environment": {"numpy": np.__version__, "scipy": _SCIPY_VERSION},
            "inputs": json.loads(_canonical(identity)),
            "shape": list(self._shape), "min_stocks": minimum,
            "eligible_sha256": hashlib.sha256(self._eligible.tobytes(order="C")).hexdigest(),
        }
        self.fingerprint = hashlib.sha256(_canonical(self.identity)).hexdigest()
        self.root = Path(folder) / self.fingerprint
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.root / ".writer.lock"
        token = uuid.uuid4().hex
        stream = self._lock_path.open("a+b")
        try:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b" ")
                stream.flush()
            _file_lock(stream, True)
        except OSError as exc:
            stream.close()
            raise RuntimeError(
                f"correlation cache already has an active writer: {self._lock_path}") from exc
        self._lock_stream = stream
        self._has_lock = True
        self._lock_token = token
        self._closed = False
        try:
            # Byte zero is reserved for the Windows lock.  Metadata starts at
            # byte one so a second handle never needs to read the locked byte.
            stream.seek(1)
            stream.truncate(1)
            stream.write(_canonical({"token": token, "pid": os.getpid(), "host": socket.gethostname()}))
            stream.flush()
            os.fsync(stream.fileno())
            expected = {"schema_version": 1, "fingerprint": self.fingerprint, "identity": self.identity}
            manifest = self.root / "manifest.json"
            if manifest.exists():
                if _json_read(manifest) != expected:
                    raise ValueError("correlation cache identity or manifest is corrupt")
            else:
                # A kill during the first atomic manifest write may leave an
                # uncommitted temporary file.  It is not a committed cache and
                # must not prevent a subsequent process from initializing it.
                others = [path for path in self.root.iterdir()
                          if path != self._lock_path
                          and re.fullmatch(r"manifest\.json\.pending_[0-9a-f]{32}", path.name) is None]
                if others:
                    raise ValueError("correlation cache has files but no valid manifest")
                _json_write(manifest, expected)
            self._pairs = self.root / "pairs"
            self._pairs.mkdir(exist_ok=True)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        stream = self._lock_stream
        try:
            if self._has_lock:
                _file_lock(stream, False)
        finally:
            self._has_lock = False
            stream.close()
            self._lock_stream = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("correlation cache is closed")
        self._lock_stream.seek(1)
        try:
            owner = json.loads(self._lock_stream.read())
        except (ValueError, OSError) as exc:
            raise RuntimeError("correlation cache writer lock metadata is corrupt") from exc
        if not isinstance(owner, dict) or owner.get("token") != self._lock_token:
            raise RuntimeError("correlation cache writer lock was replaced")

    def _load_pair(self, key, pair):
        metadata = self._pairs / (key + ".json")
        length = self._shape[0]
        if not metadata.exists():
            return (np.full(length, np.nan), np.zeros(length, dtype=np.int32),
                    np.zeros(length, dtype=np.bool_), None)
        record = _json_read(metadata)
        digest = record.get("sha256", "")
        filename = record.get("data_file", "")
        if (record.get("schema_version") != 1 or record.get("fingerprint") != self.fingerprint
                or record.get("pair") != list(pair) or not isinstance(digest, str)
                or _HEX.fullmatch(digest) is None or filename != key + "_" + digest + ".npz"):
            raise ValueError("correlation pair commit record is corrupt")
        path = self._pairs / filename
        try:
            if path.stat().st_size != record.get("size_bytes") or _digest(path) != digest:
                raise ValueError("correlation pair SHA-256 mismatch")
            with np.load(path, allow_pickle=False) as packed:
                if set(packed.files) != {"rho", "nstocks", "computed"}:
                    raise ValueError("correlation pair arrays are invalid")
                rho, nstocks, computed = (packed[key] for key in ("rho", "nstocks", "computed"))
        except (OSError, EOFError) as exc:
            raise ValueError("correlation pair blob is missing or corrupt") from exc
        if (rho.shape != (length,) or rho.dtype != np.float64
                or nstocks.shape != (length,) or nstocks.dtype != np.int32
                or computed.shape != (length,) or computed.dtype != np.bool_
                or np.any(nstocks < 0) or np.any(nstocks > self._shape[1])
                or not np.isnan(rho[~computed]).all() or np.any(nstocks[~computed] != 0)
                or np.isinf(rho).any() or np.any(np.abs(rho[np.isfinite(rho)]) > 1)
                or np.any(nstocks[np.isfinite(rho)] < self._min_stocks)):
            raise ValueError("correlation pair shape, dtype or content is corrupt")
        return rho, nstocks, computed, path

    def _save_pair(self, key, pair, rho, nstocks, computed, previous):
        temporary = self._pairs / (key + ".pending_" + uuid.uuid4().hex + ".npz")
        try:
            with temporary.open("xb") as stream:
                np.savez_compressed(stream, rho=rho, nstocks=nstocks, computed=computed)
                stream.flush()
                os.fsync(stream.fileno())
            digest = _digest(temporary)
            destination = self._pairs / (key + "_" + digest + ".npz")
            temporary.replace(destination)
            _json_write(self._pairs / (key + ".json"), {
                "schema_version": 1, "fingerprint": self.fingerprint, "pair": list(pair),
                "data_file": destination.name, "sha256": digest,
                "size_bytes": destination.stat().st_size,
            })
            if previous is not None and previous != destination:
                previous.unlink()
        finally:
            if temporary.exists():
                temporary.unlink()

    def mean_abs(self, a, b, start, end, *, min_days=1000):
        """Return mean(abs(daily rho)) over [start,end), not abs(mean(rho))."""
        self._ensure_open()
        a, b = _name(a), _name(b)
        if a == b:
            raise ValueError("a correlation pair must contain two different factors")
        start = _integer(start, "start", 0)
        end = _integer(end, "end", 1)
        min_days = _integer(min_days, "min_days")
        if not 0 <= start < end <= self._shape[0]:
            raise ValueError("correlation window must be a nonempty in-range half-open interval")
        pair = tuple(sorted((a, b)))
        key = hashlib.sha256(_canonical(list(pair))).hexdigest()
        rho, nstocks, computed, previous = self._load_pair(key, pair)
        missing = np.flatnonzero(~computed[start:end]) + start
        if len(missing):
            left = np.asarray(self._factor_loader(pair[0]))
            right = np.asarray(self._factor_loader(pair[1]))
            if (left.shape != self._shape or right.shape != self._shape
                    or left.dtype.kind not in "fiu" or right.dtype.kind not in "fiu"):
                raise ValueError("factor loader returned panels with incompatible shape or dtype")
            for day in missing:
                rho[day], nstocks[day] = daily_pair_spearman(
                    left[day], right[day], self._eligible[day], self._min_stocks)
                computed[day] = True
            self._save_pair(key, pair, rho, nstocks, computed, previous)
        values = rho[start:end]
        valid = np.isfinite(values)
        count = int(valid.sum())
        return {"mean_abs": float(np.mean(np.abs(values[valid]))) if count >= min_days else float("nan"),
                "valid_days": count, "total_days": end - start,
                "newly_computed_days": int(len(missing)),
                "min_pair_stocks": int(nstocks[start:end][valid].min()) if count else 0}
