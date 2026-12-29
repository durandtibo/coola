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
    null1, null2 = series1.is_null(), series2.is_null()
    atol = config.atol
    if isinstance(series1.dtype, pl.Duration):
        series1, series2 = series1.dt.total_nanoseconds(), series2.dt.total_nanoseconds()
        atol *= 1e9
    if series1.dtype.is_float():
        close = _float_close(series1, series2, atol, config.rtol, config.equal_nan)
    else:
        close = _integer_close(series1, series2, atol, config.rtol)
    return pl.select(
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
    rows = (~series_close(series1, series2, config)).arg_true().head(1).to_list()
    return rows[0] if rows else None


def _float_close(
    series1: pl.Series, series2: pl.Series, atol: float, rtol: float, equal_nan: bool
) -> pl.Series:
    r"""Indicate for each row if two float series are close.

    Args:
        series1: The first series, without a null in the rows compared.
        series2: The second series.
        atol: The absolute tolerance.
        rtol: The relative tolerance.
        equal_nan: If ``True``, two NaNs are close.

    Returns:
        A boolean series.
    """
    a = series1.cast(pl.Float64).fill_null(0.0).alias("a")
    b = series2.cast(pl.Float64).fill_null(0.0).alias("b")
    frame = pl.DataFrame([a, b])
    nan_a, nan_b = pl.col("a").is_nan(), pl.col("b").is_nan()
    finite = ~(pl.col("a").is_infinite() | pl.col("b").is_infinite() | nan_a | nan_b)
    tolerance = atol + rtol * pl.max_horizontal(pl.col("a").abs(), pl.col("b").abs())
    close = ((pl.col("a") == pl.col("b")) & ~nan_a & ~nan_b) | (
        finite & ((pl.col("a") - pl.col("b")).abs() <= tolerance)
    )
    if equal_nan:
        close = close | (nan_a & nan_b)
    return frame.select(close.alias("close")).to_series()


def _integer_close(series1: pl.Series, series2: pl.Series, atol: float, rtol: float) -> pl.Series:
    r"""Indicate for each row if two integer series are close.

    The difference is exact: each integer is split into a high and a
    low 32-bit part, whose differences are exact in ``float64``, so the
    difference is rounded only once. It does not need a 128-bit
    integer, which old versions of polars do not have.

    Args:
        series1: The first series.
        series2: The second series.
        atol: The absolute tolerance.
        rtol: The relative tolerance.

    Returns:
        A boolean series.
    """
    wide = pl.UInt64 if series1.dtype.is_unsigned_integer() else pl.Int64
    a = series1.cast(wide).fill_null(0).alias("a")
    b = series2.cast(wide).fill_null(0).alias("b")
    frame = pl.DataFrame([a, b])
    base = 4294967296  # 2**32

    def high(name: str) -> pl.Expr:
        return (pl.col(name) // base).cast(pl.Float64)

    def low(name: str) -> pl.Expr:
        return (pl.col(name) % base).cast(pl.Float64)

    difference = ((high("a") - high("b")) * float(base) + (low("a") - low("b"))).abs()
    scale = pl.max_horizontal(
        pl.col("a").cast(pl.Float64).abs(), pl.col("b").cast(pl.Float64).abs()
    )
    close = (pl.col("a") == pl.col("b")) | (difference <= atol + rtol * scale)
    return frame.select(close.alias("close")).to_series()
