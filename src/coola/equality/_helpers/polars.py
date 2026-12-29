r"""Implement the closeness of two polars series without NumPy.

The rule is the one of ``coola.equality._helpers.elementwise``, written
with polars expressions, so that the polars objects can be compared when
NumPy is not installed.
"""

from __future__ import annotations

__all__ = ["first_series_difference", "series_close"]

from typing import TYPE_CHECKING

from coola.utils.imports import is_polars_available

if TYPE_CHECKING or is_polars_available():
    import polars as pl
else:  # pragma: no cover
    from coola.utils.fallback.polars import polars as pl

if TYPE_CHECKING:
    from coola.equality.config import EqualityConfig


def series_close(series1: pl.Series, series2: pl.Series, config: EqualityConfig) -> pl.Series:
    r"""Indicate for each row if two numeric or duration series are
    close.

    The rows are close if the two values are null, or if none is null
    and ``|a - b| <= atol + rtol * max(|a|, |b|)``. Two equal values are
    always close (infinities included), two different values are never
    close if one of them is infinite or NaN, and two NaNs are close
    only if ``config.equal_nan`` is ``True``. The integers are compared
    exactly (no conversion to ``float64`` before the difference). A
    duration is compared in nanoseconds and ``atol`` is a number of
    seconds.

    Args:
        series1: The first series, of an integer, float or duration
            data type.
        series2: The second series, with the same data type and length.
        config: The equality configuration.

    Returns:
        A boolean series with the length of the inputs.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from coola.equality.config import EqualityConfig
        >>> from coola.equality._helpers.polars import series_close
        >>> series_close(pl.Series([1.0, 2.0]), pl.Series([1.0, 3.0]), EqualityConfig()).to_list()
        [True, False]

        ```
    """
    atol = config.atol
    frame = pl.DataFrame({"a": series1, "b": series2})
    if isinstance(series1.dtype, pl.Duration):
        frame = frame.select(
            pl.col("a").dt.total_nanoseconds().alias("a"),
            pl.col("b").dt.total_nanoseconds().alias("b"),
        )
        atol *= 1e9
    null1, null2 = pl.col("a").is_null(), pl.col("b").is_null()
    if series1.dtype.is_float():
        close = _float_close(atol, config.rtol, config.equal_nan)
    else:
        close = _integer_close(atol, config.rtol, unsigned=series1.dtype.is_unsigned_integer())
    return frame.select(
        pl.when(null1 | null2).then(null1 & null2).otherwise(close).alias("close")
    ).to_series()


def first_series_difference(
    series1: pl.Series, series2: pl.Series, config: EqualityConfig
) -> int | None:
    r"""Find the first row where two numeric or duration series are not
    close.

    Args:
        series1: The first series.
        series2: The second series, with the same data type and length.
        config: The equality configuration.

    Returns:
        The first row that differs, or ``None`` if the series are
            close.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from coola.equality.config import EqualityConfig
        >>> from coola.equality._helpers.polars import first_series_difference
        >>> first_series_difference(pl.Series([1, 2]), pl.Series([1, 3]), EqualityConfig())
        1

        ```
    """
    close = series_close(series1, series2, config).to_list()
    return close.index(False) if False in close else None


def _float_close(atol: float, rtol: float, equal_nan: bool) -> pl.Expr:
    r"""Build the expression that indicates if two float columns are
    close.

    The columns are ``"a"`` and ``"b"``. The result is meaningless in
    the rows with a null (the caller handles them).

    Args:
        atol: The absolute tolerance.
        rtol: The relative tolerance.
        equal_nan: If ``True``, two NaNs are close.

    Returns:
        A boolean expression.
    """
    a = pl.col("a").cast(pl.Float64).fill_null(0.0)
    b = pl.col("b").cast(pl.Float64).fill_null(0.0)
    nan_a, nan_b = a.is_nan(), b.is_nan()
    finite = ~(a.is_infinite() | b.is_infinite() | nan_a | nan_b)
    tolerance = atol + rtol * pl.max_horizontal(a.abs(), b.abs())
    close = ((a == b) & ~nan_a & ~nan_b) | (finite & ((a - b).abs() <= tolerance))
    if equal_nan:
        close = close | (nan_a & nan_b)
    return close


def _integer_close(atol: float, rtol: float, *, unsigned: bool) -> pl.Expr:
    r"""Build the expression that indicates if two integer columns are
    close.

    The columns are ``"a"`` and ``"b"``. The difference is exact: each
    integer is split into a high and a low 32-bit part, whose
    differences are exact in ``float64``, so the difference is rounded
    only once. It does not need a 128-bit integer, which old versions
    of polars do not have.

    Args:
        atol: The absolute tolerance.
        rtol: The relative tolerance.
        unsigned: If ``True``, the integers are unsigned.

    Returns:
        A boolean expression.
    """
    wide = pl.UInt64 if unsigned else pl.Int64
    a = pl.col("a").cast(wide).fill_null(0)
    b = pl.col("b").cast(wide).fill_null(0)
    base = 4294967296  # 2**32
    high = ((a // base).cast(pl.Float64) - (b // base).cast(pl.Float64)) * float(base)
    low = (a % base).cast(pl.Float64) - (b % base).cast(pl.Float64)
    scale = pl.max_horizontal(a.cast(pl.Float64).abs(), b.cast(pl.Float64).abs())
    return (a == b) | ((high + low).abs() <= atol + rtol * scale)
