from __future__ import annotations

from datetime import timedelta
from typing import Any
from unittest.mock import Mock

from coola.equality._helpers.polars import first_series_difference, series_close
from coola.equality.config import EqualityConfig
from coola.equality.tolerance import Tolerance
from coola.testing.marks import polars_available
from coola.utils.imports import is_polars_available

if is_polars_available():
    import polars as pl
else:  # pragma: no cover
    pl = Mock()

NAN = float("nan")
INF = float("inf")


def _config(*, atol: float = 0.0, rtol: float = 0.0, equal_nan: bool = False) -> EqualityConfig:
    return EqualityConfig(tolerance=Tolerance(atol=atol, rtol=rtol), equal_nan=equal_nan)


def _close(x: Any, y: Any, **kwargs: Any) -> list[bool]:
    return series_close(pl.Series(x), pl.Series(y), _config(**kwargs)).to_list()


##############################
#     Tests for series_close #
##############################


@polars_available
def test_series_close_float_equal() -> None:
    assert _close([1.0, 2.0], [1.0, 3.0]) == [True, False]


@polars_available
def test_series_close_atol() -> None:
    assert _close([1.0, 1.0], [1.05, 1.2], atol=0.1) == [True, False]


@polars_available
def test_series_close_rtol_is_symmetric() -> None:
    assert (_close([100.0], [101.005], rtol=0.01), _close([101.005], [100.0], rtol=0.01)) == (
        [True],
        [True],
    )


@polars_available
def test_series_close_nan_is_not_close() -> None:
    assert _close([NAN, NAN], [NAN, 1.0]) == [False, False]


@polars_available
def test_series_close_nan_with_equal_nan() -> None:
    assert _close([NAN, NAN], [NAN, 1.0], equal_nan=True) == [True, False]


@polars_available
def test_series_close_infinities() -> None:
    assert _close([INF, INF, -INF], [INF, -INF, 1.0], atol=1.0, rtol=1.0) == [True, False, False]


@polars_available
def test_series_close_infinity_with_zero_rtol() -> None:
    assert _close([INF], [1.0], atol=1.0, rtol=0.0) == [False]


@polars_available
def test_series_close_nulls() -> None:
    assert _close([None, None, 1.0], [None, 1.0, None]) == [True, False, False]


@polars_available
def test_series_close_float32() -> None:
    x = pl.Series([1.0, 2.0], dtype=pl.Float32)
    y = pl.Series([1.0, 2.5], dtype=pl.Float32)
    assert series_close(x, y, _config(atol=0.1)).to_list() == [True, False]


@polars_available
def test_series_close_integer() -> None:
    assert _close([1, 2, 100], [1, 4, 101], atol=1.0) == [True, False, True]


@polars_available
def test_series_close_large_integers_are_exact() -> None:
    assert _close([2**62], [2**62 + 1]) == [False]


@polars_available
def test_series_close_integer_difference_does_not_overflow() -> None:
    assert _close([2**63 - 1], [-(2**63)], atol=1.0) == [False]


@polars_available
def test_series_close_unsigned_64() -> None:
    x = pl.Series([2**64 - 1, 0], dtype=pl.UInt64)
    y = pl.Series([2**64 - 2, 2**64 - 1], dtype=pl.UInt64)
    assert series_close(x, y, _config(atol=1.0)).to_list() == [True, False]


@polars_available
def test_series_close_duration_atol_is_in_seconds() -> None:
    x = pl.Series([timedelta(seconds=1), timedelta(seconds=1)])
    y = pl.Series([timedelta(seconds=1, milliseconds=5), timedelta(seconds=2)])
    assert series_close(x, y, _config(atol=0.01)).to_list() == [True, False]


@polars_available
def test_series_close_duration_nulls() -> None:
    x = pl.Series([None, timedelta(seconds=1)])
    y = pl.Series([None, timedelta(seconds=1)])
    assert series_close(x, y, EqualityConfig()).to_list() == [True, True]


@polars_available
def test_series_close_does_not_mutate_the_inputs() -> None:
    x = pl.Series([None, 1.0])
    series_close(x, pl.Series([None, 2.0]), EqualityConfig())
    assert x.to_list() == [None, 1.0]


@polars_available
def test_series_close_empty() -> None:
    assert (
        series_close(
            pl.Series([], dtype=pl.Float64), pl.Series([], dtype=pl.Float64), EqualityConfig()
        ).to_list()
        == []
    )


#########################################
#     Tests for first_series_difference #
#########################################


@polars_available
def test_first_series_difference_row() -> None:
    assert (
        first_series_difference(pl.Series([1, 2, 3]), pl.Series([1, 5, 6]), EqualityConfig()) == 1
    )


@polars_available
def test_first_series_difference_none() -> None:
    assert first_series_difference(pl.Series([1.0]), pl.Series([1.0]), EqualityConfig()) is None


@polars_available
def test_first_series_difference_null_mask() -> None:
    assert first_series_difference(pl.Series([1, None]), pl.Series([1, 2]), EqualityConfig()) == 1


@polars_available
def test_first_series_difference_empty() -> None:
    empty = pl.Series([], dtype=pl.Int64)
    assert first_series_difference(empty, empty, EqualityConfig()) is None
