"""Cache exact, density-independent angular tensors across survey processes.

NPZ loads forbid pickle. Cache namespaces include the pinned source hash.
No coupling, field, density, energy or convergence result is cached here.
"""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np


def save_value(path, value):
    is_mapping = isinstance(value, dict)
    labels = list(value) if is_mapping else []
    arrays = list(value.values()) if is_mapping else [value]
    payload = {"mapping": np.array(is_mapping), "labels": np.array(json.dumps(labels))}
    payload.update({f"array_{i}": array for i, array in enumerate(arrays)})
    temporary = path.with_name(path.name + f".{os.getpid()}.{uuid4().hex}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    # Publish a complete file without replacing a concurrently opened Windows
    # file. Competing writers have identical values in this source namespace.
    try:
        os.link(temporary, path)
    except FileExistsError:
        pass
    finally:
        temporary.unlink(missing_ok=True)


def load_value(path):
    with np.load(path, allow_pickle=False) as data:
        if not data["mapping"].item():
            return data["array_0"].copy()
        labels = json.loads(data["labels"].item())
        return {tuple(label): data[f"array_{i}"].copy() for i, label in enumerate(labels)}


def install(source, directory):
    from finite_nucleus.basis import spherical_angular
    from finite_nucleus.numerics import derivative_vertices

    digest = hashlib.sha256()
    for path in sorted((source / "src").rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(path.read_bytes())
    identity = digest.hexdigest()
    cache = directory / identity
    cache.mkdir(parents=True, exist_ok=True)
    stats = dict(hits=0, misses=0, write_failures=0, source_identity=identity)

    def wrap(group, function):
        @lru_cache(maxsize=4096)
        def cached(*args, **kwargs):
            encoded = json.dumps([group, args, kwargs], sort_keys=True).encode()
            path = cache / (hashlib.sha256(encoded).hexdigest() + ".npz")
            if path.exists():
                stats["hits"] += 1
                return load_value(path)
            value = function(*args, **kwargs)
            try:
                save_value(path, value)
            except OSError:
                # Cache availability must never change the physical solve.
                stats["write_failures"] += 1
            stats["misses"] += 1
            return value
        return cached

    spherical_angular._coefficients_cached = wrap("ordinary", spherical_angular._coefficients_cached)
    derivative_vertices._channel_cached = wrap("derivative", derivative_vertices._channel_cached)
    derivative_vertices._contact_cached = wrap("contact", derivative_vertices._contact_cached)
    return stats
