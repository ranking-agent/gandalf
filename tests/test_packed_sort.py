"""The packed-sort helpers in ``gandalf.search.lookup`` give exactly what the
numpy calls they replace give, on awkward inputs as well as plain ones."""

import numpy as np
import pytest

from gandalf.search.lookup import (
    _distinct_first,
    _first_of_each_key,
    _fold_keys,
    _stable_order,
    _unique_first,
)


def _cases():
    rng = np.random.default_rng(7)
    yield np.array([], dtype=np.int64)
    yield np.array([5])
    yield np.array([3, 3, 3, 3])
    yield np.array([-1, 4, -1, 0, 4], dtype=np.int64)
    yield np.array([2**62, -1, 2**62, 0])  # too wide to pack: np.unique
    yield np.array([2**40, 3, 2**40, 7])  # wide but packable
    yield rng.integers(0, 50, 1000).astype(np.int32)
    yield rng.integers(-5, 5, 1000).astype(np.int8)
    yield rng.integers(0, 2**31 - 1, 20_000, dtype=np.int64)
    yield (rng.integers(0, 2_000, 100_000) * 15_000).astype(np.int64)
    yield rng.integers(0, 1000, 5000).astype(np.uint32)
    yield rng.random(100)  # floats: np.unique


@pytest.mark.parametrize("values", list(_cases()), ids=lambda v: f"{v.dtype}x{len(v)}")
def test_unique_first_matches_np_unique(values):
    uniques, first, inverse = np.unique(values, return_index=True, return_inverse=True)
    got_uniques, got_first, got_inverse = _unique_first(values)
    assert got_uniques.dtype == uniques.dtype
    np.testing.assert_array_equal(got_uniques, uniques)
    np.testing.assert_array_equal(got_first, first)
    np.testing.assert_array_equal(got_inverse, inverse.reshape(-1))


@pytest.mark.parametrize("values", list(_cases()), ids=lambda v: f"{v.dtype}x{len(v)}")
def test_distinct_first_matches_np_unique(values):
    uniques, first = np.unique(values, return_index=True)
    got_uniques, got_first = _distinct_first(values)
    assert got_uniques.dtype == uniques.dtype
    np.testing.assert_array_equal(got_uniques, uniques)
    np.testing.assert_array_equal(got_first, first)


@pytest.mark.parametrize("values", list(_cases()), ids=lambda v: f"{v.dtype}x{len(v)}")
def test_stable_order_matches_stable_argsort(values):
    np.testing.assert_array_equal(
        _stable_order(values), np.argsort(values, kind="stable")
    )


def _rows_key_order(columns):
    """Each row's rank among the distinct rows, rows compared column by column."""
    rows = list(zip(*(c.tolist() for c in columns)))
    ranks = {row: i for i, row in enumerate(sorted(set(rows)))}
    return [ranks[row] for row in rows]


@pytest.mark.parametrize("seed", range(5))
def test_fold_keys_orders_rows_lexicographically(seed):
    """Equal exactly where rows are, and ordered as rows are, also where the
    ranges force renumbering (node-sized and edge-sized columns)."""
    rng = np.random.default_rng(seed)
    n = 3000
    columns = [
        rng.integers(0, 40, n) * 7_000,  # group * qedges: wide, few values
        rng.integers(0, 300, n) * 6_000,  # node indices up to ~1.8M
        rng.integers(0, 300, n) * 6_000,
        rng.integers(0, 62, n),  # predicates
        rng.integers(0, 50, n) * 600_000,  # edge-sized: past the rank table
        rng.integers(-1, 3, n),  # -1 for "none"
    ]
    keys = _fold_keys(columns)
    _, inverse = np.unique(keys, return_inverse=True)
    assert inverse.reshape(-1).tolist() == _rows_key_order(columns)

    first = _first_of_each_key(columns)
    rows = list(zip(*(c.tolist() for c in columns)))
    seen: dict = {}
    for i, row in enumerate(rows):
        seen.setdefault(row, i)
    assert first.tolist() == sorted(seen.values())
