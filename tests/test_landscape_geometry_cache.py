"""Round-trip angular tensors exactly, without unsafe object serialization."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("geometry_cache", Path(__file__).resolve().parents[1] / "scripts/nuclear_landscape_geometry_cache.py")
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


def test_complex_array_roundtrip_is_bitwise_identical(tmp_path):
    value = np.arange(16).reshape(2, 2, 2, 2) * (1 + 2j)
    path = tmp_path / "tensor.npz"
    cache.save_value(path, value)
    result = cache.load_value(path)
    assert result.dtype == value.dtype
    assert result.tobytes() == value.tobytes()


def test_sparse_derivative_keys_and_complex_coefficients_are_exact(tmp_path):
    value = {(2, "I", "D"): np.array([1j, 2-3j]), (0, "D", "I"): np.zeros((2, 2))}
    path = tmp_path / "mapping.npz"
    cache.save_value(path, value)
    result = cache.load_value(path)
    assert list(result) == list(value)
    for key in value:
        assert result[key].tobytes() == value[key].tobytes()


def test_competing_publication_keeps_a_complete_readable_tensor(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path = tmp_path / "shared.npz"
    value = np.arange(1024, dtype=float) * (1 + 2j)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: cache.save_value(path, value), range(12)))
    assert cache.load_value(path).tobytes() == value.tobytes()
