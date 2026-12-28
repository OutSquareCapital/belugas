from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple, override

import polars as pl
from polars.testing import assert_frame_equal
from pyochain.abc import PyoCollection, PyoIterator
from pyochain.prelude import Seq, iterator

import belugas as bl

from ._data import sample_bl, sample_lf

type PlFn = Callable[..., pl.Expr]
type PqlFn = Callable[..., bl.Expr]


class Fns(NamedTuple):
    """Tuple used for parametrized tests."""

    bl_fn: PqlFn
    pl_fn: PlFn

    def call(self, *args: object, **kwargs: object) -> tuple[bl.Expr, pl.Expr]:
        return self.bl_fn(*args, **kwargs), self.pl_fn(*args, **kwargs)


def into_ids(
    fns: Seq[tuple[Callable[..., Any], Callable[..., Any]]],  # pyright: ignore[reportExplicitAny]
) -> PyoIterator[str]:
    return fns.iter().map_star(lambda f1, _f2: f1.__name__)


class ExprPair(NamedTuple):
    bl_expr: bl.Expr
    pl_expr: pl.Expr


@dataclass(slots=True, init=False)
class FnsCat(PyoCollection[Fns]):
    fns: Seq[Fns]

    def __init__(self, *fns: tuple[PqlFn, PlFn]) -> None:
        self.fns = iterator.from_iter(fns).map_star(Fns).collect(Seq)

    @override
    def __iter__(self) -> Iterator[Fns]:
        return self.fns.iter()

    @override
    def __len__(self) -> int:
        return len(self.fns)

    @override
    def __contains__(self, item: Fns) -> bool:
        return item in self.fns

    def into_ids(self) -> tuple[str, ...]:
        return self.fns.iter().map(lambda x: x.bl_fn.__name__).collect(tuple)


def assert_eq(
    bl_expr: bl.Expr, polars_expr: pl.Expr, *, with_cols: bool = True
) -> None:
    _assert(sample_lf().select(polars_expr), sample_bl().select(bl_expr).collect())
    if with_cols:
        _assert(
            sample_lf().with_columns(polars_expr),
            sample_bl().with_columns(bl_expr).collect(),
        )


class BelugasTestError(AssertionError):
    def __init__(self, e: AssertionError, bl_lf: bl.LazyFrame) -> None:
        sql = bl_lf.query.sql(pretty=True)
        ast = bl_lf.query.logical()
        msg = f"""
Not equal error!
----SQL----
{sql}
----AST----
{ast!r}
----Error----
{e}
"""

        super().__init__(msg)


def assert_eq_eager(bl_expr: bl.Expr, polars_expr: pl.Expr) -> None:
    """Polars 2.2 lazy engine gives a different `approx_n_unique` than the eager one."""
    df = sample_lf().collect()
    _assert(df.select(polars_expr), sample_bl().select(bl_expr).collect())
    _assert(df.with_columns(polars_expr), sample_bl().with_columns(bl_expr).collect())


def assert_empty_select(bl_expr: bl.Expr, polars_expr: pl.Expr) -> None:
    assert_empty(sample_bl().select(bl_expr))
    _assert(
        sample_lf().with_columns(polars_expr),
        sample_bl().with_columns(bl_expr).collect(),
    )


# TODO: Actually this masks the fact that the bl schema is incorrect relative to the actual duckdb schema.
def assert_empty(bl_lf: bl.LazyFrame) -> None:
    """DuckDB keeps the source height on an empty selection, Polars returns a 0x0 frame."""
    assert bl_lf.collect().width == 0


def assert_lf_eq(polars_lf: pl.LazyFrame, bl_lf: bl.LazyFrame) -> None:
    try:
        _assert(polars_lf, bl_lf.collect())
    except AssertionError as e:
        raise BelugasTestError(e, bl_lf) from e


def _assert(
    left: pl.DataFrame | pl.LazyFrame, right: pl.DataFrame | pl.LazyFrame
) -> None:
    return assert_frame_equal(
        left.lazy().collect(),
        right.lazy().collect(),
        check_dtypes=False,
        check_row_order=False,
    )
