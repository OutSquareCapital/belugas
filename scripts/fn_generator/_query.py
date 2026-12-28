from __future__ import annotations

import re
from typing import TYPE_CHECKING

import polars as pl
from pyochain.prelude import Seq, iterator

from .._utils import Pql, Typing
from ._dtypes import DuckDbTypes, FuncTypes
from ._format import MethodBuilder
from ._rules import (
    CONVERTER,
    DK_FUNC_KEYS,
    NAMESPACE_SPECS,
    PREFIXES,
    RENAME_RULES,
    SHADOWERS,
    SPECIAL_CASES,
)
from ._str_builder import EMPTY_STR, format_kwords

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ._schemas import DuckCols, ParamLens, Params, PyCols


def run_qry(lf: pl.LazyFrame) -> pl.LazyFrame:
    builder = MethodBuilder.new()
    return (
        lf
        .pipe(_filters, builder.dk)
        .pipe(_with_param_lens, builder.dk)
        .pipe(
            lambda lf: lf.join(
                lf.pipe(_alias_map, builder.dk), on=builder.dk.function_name, how="left"
            )
        )
        .pipe(
            lambda lf: lf.join(
                lf.pipe(_py_name_map, builder.dk, builder.params.lens),
                on=[
                    builder.dk.function_name,
                    builder.dk.categories,
                    builder.dk.description,
                ],
                how="left",
            )
        )
        .join(
            DK_FUNC_KEYS,
            left_on=builder.dk.function_name.str.to_uppercase(),
            right_on="glot_name",
            how="left",
        )
        .with_columns(
            builder.dk.function_name.alias(builder.py.sql_name.meta.output_name()),
            builder.dk.function_name.replace_strict(
                RENAME_RULES, default=builder.dk.function_name, return_dtype=pl.String
            ).alias(builder.py.raw_name.meta.output_name()),
            _expr_builder(builder.py.glot_name, builder.dk.function_type),
            _expr_name(builder.py.glot_name, builder.dk.function_name),
        )
        .with_columns(builder.dk.categories.pipe(_namespace_specs, builder.py.raw_name))
        .explode("namespace", empty_as_null=True)
        .with_columns(
            _py_name(builder.py.raw_name, builder.py),
            builder.py.namespace.pipe(_return_type),
        )
        .pipe(_signatures, _make_type_union, builder)
        .select(builder.py.namespace, builder.py.name, builder.to_func())
        .sort(builder.py.namespace, builder.py.name)
    )


def run_meta_qry(lf: pl.LazyFrame) -> pl.LazyFrame:
    """DuckDB `duckdb_*` table functions, generated as module-level functions.

    All their parameters are named (`name := value`), hence all optional.

    Returns:
        pl.LazyFrame
    """
    meta_prefix = "duckdb_"
    builder = MethodBuilder.new()
    return (
        lf
        .select(builder.dk.to_dict().keys())
        .filter(
            builder.dk.function_type.eq(FuncTypes.TABLE),
            builder.dk.function_name.str.starts_with(meta_prefix),
            builder.dk.function_name.ne("duckdb_table_sample"),
        )
        .pipe(_with_param_lens, builder.dk)
        .pipe(
            lambda lf: lf.join(
                lf.pipe(_alias_map, builder.dk), on=builder.dk.function_name, how="left"
            )
        )
        .with_columns(
            pl.lit(0).alias(builder.params.lens.min_params_per_fn.meta.output_name()),
            builder.dk.function_name.alias(builder.py.sql_name.meta.output_name()),
            builder.dk.function_name.str.strip_prefix(meta_prefix).alias(
                builder.py.name.meta.output_name()
            ),
            pl.lit(None, dtype=pl.String).alias(
                builder.py.namespace.meta.output_name()
            ),
        )
        .pipe(_signatures, _plain_type, builder)
        .select(builder.py.namespace, builder.py.name, builder.to_meta_func())
        .sort(builder.py.name)
    )


def _with_param_lens(lf: pl.LazyFrame, dk: DuckCols) -> pl.LazyFrame:
    return lf.with_columns(
        dk.parameter_types.list.eval(pl.element().fill_null(DuckDbTypes.ANY)),
        *dk.parameters.list.len().pipe(
            lambda expr_len: (
                expr_len.alias("sig_param_count"),
                expr_len.min().over(dk.function_name).alias("min_params_per_fn"),
                expr_len
                .min()
                .over(dk.function_name, dk.categories, dk.description)
                .alias("min_params_per_fn_cat_desc"),
            )
        ),
    )


def _signatures(
    lf: pl.LazyFrame, type_union: Callable[[pl.Expr], pl.Expr], builder: MethodBuilder
) -> pl.LazyFrame:
    def _longest(expr: pl.Expr) -> pl.Expr:
        return (
            expr
            .sort_by(
                builder.params.lens.sig_param_count,
                descending=True,
                maintain_order=True,
            )
            .drop_nulls()
            .first()
        )

    return (
        lf
        .with_row_index("sig_id")
        .explode("parameters", "parameter_types", empty_as_null=True)
        .with_columns(
            pl.int_range(pl.len()).over("sig_id").alias("param_idx"),
            builder.dk.parameters.pipe(_to_param_names),
            builder.dk.varargs
            .pipe(_convert_duckdb_type_to_python)
            .pipe(type_union)
            .alias("py_varargs_type"),
        )
        .group_by(
            builder.py.namespace,
            builder.py.name,
            builder.params.idx,
            maintain_order=True,
        )
        .agg(
            pl
            .all()
            .exclude("parameter_types", "param_names", "parameters")
            .drop_nulls()
            .first(),
            builder.params.names.pipe(_longest),
            builder.dk.parameters.pipe(_longest),
            builder.dk.parameter_types.pipe(_into_union),
            builder.dk.parameter_types
            .pipe(_convert_duckdb_type_to_python)
            .pipe(_into_union)
            .pipe(type_union)
            .alias("py_types"),
        )
        .group_by(builder.py.namespace, builder.py.name, maintain_order=True)
        .agg(
            pl.all().exclude("param_names").first(),
            *_joined_parts(
                builder.params,
                builder.py.types,
                builder.dk.parameter_types,
                builder.dk.parameters,
            ),
        )
    )


def _plain_type(py_type: pl.Expr) -> pl.Expr:
    """Python value types, for parameters that take literals and not expressions.

    Returns:
        pl.Expr
    """
    return pl.when(py_type.eq(EMPTY_STR)).then(pl.lit("object")).otherwise(py_type)


def _filters(lf: pl.LazyFrame, dk: DuckCols) -> pl.LazyFrame:
    """First-step filter to remove unwanted functions.

    Returns:
        pl.LazyFrame
    """
    return lf.select(dk.to_dict().keys()).filter(
        dk.function_type.is_in(FuncTypes.unwanted()).not_(),
        dk.parameters.list.len().eq(0).and_(dk.varargs.is_null()).not_(),  # literals
        dk.function_name.is_in(SPECIAL_CASES).not_(),
        *PREFIXES.iter().map(
            lambda prefix: dk.function_name.str.starts_with(prefix).not_()
        ),
    )


def _return_type(namespace: pl.Expr) -> pl.Expr:
    return (
        pl
        .when(namespace.is_not_null())
        .then(pl.lit(Typing.T))
        .otherwise(pl.lit(Typing.SELF))
        .alias("self_type")
    )


def _py_name(raw_name: pl.Expr, py: PyCols) -> pl.Expr:
    return (
        pl
        .concat_str(
            raw_name,
            pl.when(py.suffixes.is_not_null()).then(
                pl.concat_str(pl.lit("_"), py.suffixes)
            ),
            ignore_nulls=True,
        )
        .str.to_lowercase()
        .str.replace(
            (
                NAMESPACE_SPECS
                .iter()
                .flat_map(lambda spec: spec.strip_prefixes.iter().map(re.escape))
                .pipe(lambda p: f"^(?:{p.join('|')})")
            ),
            EMPTY_STR,
            literal=False,
        )
        .alias("py_name")
    )


def _expr_builder(glot_name: pl.Expr, function_type: pl.Expr) -> pl.Expr:
    return (
        pl
        .when(glot_name.is_not_null())
        .then(pl.lit("func"))
        .when(function_type.is_in((FuncTypes.AGGREGATE, FuncTypes.WINDOW)))
        .then(pl.lit("anon_agg"))
        .otherwise(pl.lit("anon"))
        .alias("expr_builder")
    )


def _expr_name(glot_name: pl.Expr, sql_name: pl.Expr) -> pl.Expr:
    return pl.coalesce(glot_name, sql_name).alias("expr_name")


def _alias_map(lf: pl.LazyFrame, dk: DuckCols) -> pl.LazyFrame:
    """Map of `function_name` to list of aliases.

    Alias root is determined by taking the first value between `function_name` and `alias_of` that is not null.
    Then all other `function_name`s that share the same `alias_root` are considered aliases of each other.

    Returns:
        pl.LazyFrame
    """
    return (
        lf
        .select(
            dk.function_name,
            pl.coalesce(dk.alias_of, dk.function_name).alias("alias_root"),
        )
        .pipe(
            lambda lf: lf.join(
                lf.group_by("alias_root").agg(
                    dk.function_name.sort().alias("alias_group")
                ),
                on="alias_root",
                how="left",
            )
        )
        .select(
            dk.function_name,
            pl
            .col("alias_group")
            .list.set_difference(pl.concat_list(dk.function_name))
            .alias("aliases"),
        )
    )


def _into_union(expr: pl.Expr) -> pl.Expr:
    return expr.filter(expr.ne(EMPTY_STR)).unique().sort().str.join(" | ")


def _joined_parts(
    params: Params, py_union: pl.Expr, params_union: pl.Expr, sql_names: pl.Expr
) -> Iterable[pl.Expr]:
    cond = params.idx.ge(params.lens.min_params_per_fn)

    return (
        params.names.alias("param_names_list"),
        params.names.drop_nulls().len().alias("has_params"),
        format_kwords(
            "{sql_name}={py_name}", sql_name=sql_names, py_name=params.names
        ).alias("param_kwargs_list"),
        format_kwords(
            "{param_name}: {py_type}{union}",
            param_name=params.names,
            py_type=py_union,
            union=pl.when(cond).then(pl.lit(" | None = None")),
            ignore_nulls=True,
        ).alias("param_sig_list"),
        format_kwords(
            "            {param_name} ({py_type}{union}): `{dk_type}` expression",
            param_name=params.names,
            py_type=py_union,
            union=pl.when(cond).then(pl.lit(" | None")),
            dk_type=params_union,
            ignore_nulls=True,
        ).alias("param_doc_list"),
    )


def _make_type_union(py_type: pl.Expr) -> pl.Expr:
    into_expr_col = pl.lit(Pql.INTO_EXPR_COLUMN)
    return (
        pl
        .when(py_type.eq(EMPTY_STR))
        .then(into_expr_col)
        .when(py_type.str.contains(_token_pattern(Pql.INTO_EXPR)))
        .then(pl.lit(Pql.INTO_EXPR))
        .when(py_type.str.contains(_token_pattern(Pql.INTO_EXPR_COLUMN)))
        .then(py_type)
        .otherwise(
            format_kwords(
                "{self_type} | {py_type}", self_type=into_expr_col, py_type=py_type
            )
        )
        .map_elements(_simplify_generated_union, return_dtype=pl.String)
    )


def _token_pattern(token: str) -> str:
    return rf"(^|\s\|\s){re.escape(token)}($|\s\|\s)"


def _simplify_generated_union(type_hint: str) -> str:
    tokens = (
        iterator
        .from_iter(type_hint.split("|"))
        .map(str.strip)
        .filter(lambda type_name: type_name != "")
        .collect(Seq)
    )
    if tokens.iter().any(lambda type_name: type_name == Pql.INTO_EXPR):
        return Pql.INTO_EXPR.value

    has_into_expr_column = tokens.iter().any(
        lambda type_name: type_name == Pql.INTO_EXPR_COLUMN
    )
    return (
        tokens
        .iter()
        .filter(
            lambda type_name: (
                type_name != "str" if has_into_expr_column else type_name != ""
            )
        )
        .join(" | ")
    )


def _namespace_specs(cats: pl.Expr, fn_name: pl.Expr) -> pl.Expr:
    return (
        NAMESPACE_SPECS
        .iter()
        .map(
            lambda spec: pl.when(
                spec.prefixes
                .iter()
                .map(fn_name.str.starts_with)
                .pipe(pl.any_horizontal)
                .or_(fn_name.is_in(spec.explicit_names))
            ).then(pl.lit(spec.name))
        )
        .pipe(pl.coalesce)  # pyright: ignore[reportArgumentType]
        .pipe(
            lambda prefix_ns: pl.when(prefix_ns.is_not_null()).then(
                pl.concat_list(prefix_ns)
            )
        )
        .otherwise(
            NAMESPACE_SPECS
            .iter()
            .map(
                lambda spec: pl.when(
                    spec.categories
                    .iter()
                    .map(lambda c: c.value)
                    .pipe(lambda x: cats.list.set_intersection(x.collect(tuple)))
                    .list.len()
                    .gt(0)
                ).then(pl.lit(spec.name))
            )
            .pipe(pl.concat_list)
        )
        .list.drop_nulls()
        .alias("namespace")
    )


def _convert_duckdb_type_to_python(param_type: pl.Expr) -> pl.Expr:
    return param_type.replace_strict(CONVERTER, return_dtype=pl.String)


def _to_param_names(params: pl.Expr) -> pl.Expr:
    return (
        params.str
        .strip_chars("'\"[]")
        .str.replace(r"\(.*$", EMPTY_STR)
        .str.replace_all(r"\.\.\.", EMPTY_STR)
        .str.to_lowercase()
        .pipe(
            lambda expr: (
                pl
                .when(expr.is_in(SHADOWERS))
                .then(pl.concat_str(expr, pl.lit("_arg")))
                .otherwise(expr)
            )
        )
        .alias("param_names")
    )


def _py_name_map(lf: pl.LazyFrame, dk: DuckCols, p_lens: ParamLens) -> pl.LazyFrame:
    return lf.filter(
        dk.description
        .n_unique()
        .over(dk.function_name, dk.categories)
        .gt(1)
        .and_(p_lens.min_params_per_fn_cat_desc.gt(p_lens.min_params_per_fn))
        .and_(p_lens.sig_param_count.eq(p_lens.min_params_per_fn_cat_desc))
    ).select(
        dk.function_name,
        dk.categories,
        dk.description,
        pl
        .when(p_lens.min_params_per_fn_cat_desc.eq(p_lens.min_params_per_fn))
        .then(dk.parameters)
        .otherwise(
            dk.parameters.list.slice(
                p_lens.min_params_per_fn,
                p_lens.sig_param_count.sub(p_lens.min_params_per_fn),
            )
        )
        .list.join("_")
        .alias("py_suffixes"),
    )
