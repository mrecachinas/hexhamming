import random

import pytest
from hexhamming import (
    Catalog,
    check_bytes_arrays_all_within_dist,
    check_bytes_arrays_all_within_dist_into,
    check_bytes_arrays_all_within_dist_packed,
    check_bytes_arrays_best_within_dist,
    check_bytes_arrays_first_within_dist,
    hamming_distance_bytes,
    hamming_distance_string,
    hamming_distances_bytes_packed,
)


def random_bytes(size):
    rng = random.Random(0xC0FFEE + size)
    return bytes(rng.randrange(256) for _ in range(size))


def stdlib_bytes_distance(a, b):
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).bit_count()


def stdlib_hex_distance(a, b):
    return (int(a, 16) ^ int(b, 16)).bit_count()


@pytest.mark.benchmark(group="random_bytes")
@pytest.mark.parametrize("size", (16, 64, 1024))
def test_hamming_distance_bytes_random_bench(benchmark, size):
    a = random_bytes(size)
    b = random_bytes(size + 1)[:size]
    benchmark(hamming_distance_bytes, a, b)


@pytest.mark.benchmark(group="random_bytes_stdlib")
@pytest.mark.parametrize("size", (16, 64, 1024))
def test_stdlib_bytes_distance_random_bench(benchmark, size):
    a = random_bytes(size)
    b = random_bytes(size + 1)[:size]
    benchmark(stdlib_bytes_distance, a, b)


@pytest.mark.benchmark(group="random_hex")
@pytest.mark.parametrize("size", (16, 64, 1024))
def test_hamming_distance_string_random_bench(benchmark, size):
    a = random_bytes(size // 2).hex()
    b = random_bytes(size // 2 + 1).hex()[:size]
    benchmark(hamming_distance_string, a, b)


@pytest.mark.benchmark(group="random_hex_stdlib")
@pytest.mark.parametrize("size", (16, 64, 1024))
def test_stdlib_hex_distance_random_bench(benchmark, size):
    a = random_bytes(size // 2).hex()
    b = random_bytes(size // 2 + 1).hex()[:size]
    benchmark(stdlib_hex_distance, a, b)


@pytest.mark.benchmark(group="gil_boundary")
@pytest.mark.parametrize("size", (16376, 16384, 16392))
def test_hamming_distance_bytes_gil_boundary_bench(benchmark, size):
    a = random_bytes(size)
    b = random_bytes(size + 1)[:size]
    benchmark(hamming_distance_bytes, a, b)


def fixed_width_array_case(width, scenario):
    count = 1024
    rng = random.Random(0x51_0000 + width)
    needle = bytes(rng.randrange(256) for _ in range(width))
    big = bytearray(rng.randrange(256) for _ in range(count * width))
    if scenario == "random_no_match":
        max_dist = 0
        index = None
    elif scenario == "exact_early":
        max_dist, index = 0, 0
    elif scenario == "exact_mid":
        max_dist, index = 0, count // 2
    elif scenario == "exact_late":
        max_dist, index = 0, count - 1
    elif scenario == "threshold_d_minus_1":
        max_dist, index = 3, count // 2
    elif scenario == "threshold_d":
        max_dist, index = 4, count // 2
    elif scenario == "threshold_d_plus_1":
        max_dist, index = 5, count // 2
    else:
        raise AssertionError(f"unknown scenario: {scenario}")

    if index is not None:
        start = index * width
        big[start : start + width] = needle
        if scenario.startswith("threshold_"):
            big[start] ^= 0x0F
    return bytes(big), needle, max_dist


@pytest.mark.benchmark(group="array_scan_matrix")
@pytest.mark.parametrize("width", (16, 32))
@pytest.mark.parametrize(
    "scenario",
    (
        "random_no_match",
        "exact_early",
        "exact_mid",
        "exact_late",
        "threshold_d_minus_1",
        "threshold_d",
        "threshold_d_plus_1",
    ),
)
@pytest.mark.parametrize(
    "operation",
    (
        check_bytes_arrays_first_within_dist,
        check_bytes_arrays_best_within_dist,
        check_bytes_arrays_all_within_dist,
    ),
    ids=("first", "best", "all"),
)
def test_fixed_width_array_scan_matrix_bench(benchmark, width, scenario, operation):
    big, needle, max_dist = fixed_width_array_case(width, scenario)
    benchmark(operation, big, needle, max_dist)


@pytest.mark.benchmark(group="scan_widths")
@pytest.mark.parametrize("nearest", (False, True), ids=("within_10", "nearest"))
@pytest.mark.parametrize("width", (8, 20, 32, 48, 64, 128, 1024))
def test_scan_widths_bench(benchmark, width, nearest):
    big, needle, _ = fixed_width_array_case(width, "random_no_match")
    # At most 128 KiB, which runs on one thread at any width.
    big = big[: 128 * 1024]
    max_dist = 8 * width if nearest else 10
    benchmark(check_bytes_arrays_best_within_dist, big, needle, max_dist)


@pytest.mark.benchmark(group="indexed_catalog")
@pytest.mark.parametrize("shared", [0, 8, 32], ids=["random", "prefix", "identical"])
def test_indexed_distribution_bench(benchmark, shared):
    rng = random.Random(34)
    data = b"".join(bytes(shared) + rng.randbytes(32 - shared) for _ in range(100_000))
    catalog = Catalog(data, 32, index=True)
    benchmark(catalog.best_within, bytes(32), 0)


@pytest.mark.benchmark(group="compact_output")
@pytest.mark.parametrize("output", ["pairwise", "dense", "dense_into"])
def test_compact_output_bench(benchmark, output):
    count = 100_000
    data = bytes(16 * count)
    if output == "pairwise":
        benchmark(hamming_distances_bytes_packed, data, data, 16)
    elif output == "dense":
        benchmark(check_bytes_arrays_all_within_dist_packed, data, bytes(16), 0)
    else:
        out = bytearray(2 * count), bytearray(4 * count)
        benchmark(check_bytes_arrays_all_within_dist_into, data, bytes(16), 0, *out)
