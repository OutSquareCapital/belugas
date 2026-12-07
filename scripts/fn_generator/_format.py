from dataclasses import dataclass
from typing import Self

import polars as pl

from ._schemas import DuckCols, ParamLists, Params, PyCols
from ._str_builder import EMPTY_STR, format_kwords

_INDENT = "\n            "
_INDENT2 = "\n        "
_LINE_END = ".\n\n        "


@dataclass(slots=True)
class MethodBuilder:
    has_params: pl.Expr
    py: PyCols
    params: Params
    p_lists: ParamLists
    dk: DuckCols

    @classmethod
    def new(cls) -> Self:
        return cls(pl.col("has_params"), PyCols(), Params(), ParamLists(), DuckCols())

    def to_func(self) -> pl.Expr:
        """Method of a `Fns` class: the first DuckDB parameter is `self.inner`.

        Returns:
            pl.Expr
        """
        return self._render(
            skip=1,
            params=pl.concat_str(
                pl.lit("self"),
                self._params(skip=1),
                separator=", ",
                ignore_nulls=True,
            ),
            return_type=self.py.self_type,
            body=format_kwords(
                'self._cls({expr_builder}("{expr_name}", self.inner{dk_args}{dk_varargs}))',
                dk_args=pl.when(self.has_params.gt(1)).then(
                    pl.format(", {}", self.p_lists.names.list.slice(1).list.join(", "))
                ),
                dk_varargs=pl.when(self.dk.varargs.is_not_null()).then(
                    pl.lit(", *args")
                ),
                expr_builder=self.py.expr_builder,
                expr_name=self.py.expr_name,
                ignore_nulls=True,
            ),
        )

    def to_meta_func(self) -> pl.Expr:
        """Module-level function scanning a DuckDB table function, its parameters are passed by name.

        Returns:
            pl.Expr
        """
        return self._render(
            skip=0,
            params=self._params(skip=0).fill_null(EMPTY_STR),
            return_type=pl.lit("LazyFrame"),
            body=format_kwords(
                'from_table_function("{sql_name}"{kwargs})',
                sql_name=self.py.sql_name,
                kwargs=pl.when(self.has_params.gt(0)).then(
                    pl.format(", {}", self.p_lists.kwargs.list.join(", "))
                ),
                ignore_nulls=True,
            ),
        )

    def _render(
        self,
        *,
        skip: int,
        params: pl.Expr,
        return_type: pl.Expr,
        body: pl.Expr,
    ) -> pl.Expr:
        return format_kwords(
            _txt(),
            func_name=self.py.name.alias("func_name"),
            params=params,
            return_type=return_type,
            description=_description(self.dk, self.py),
            see_also_section=_see_also(self.py),
            args_section=self._args_section(skip),
            examples_section=_examples_section(self.dk),
            sql_name=self.py.sql_name,
            body=body,
            ignore_nulls=True,
        )

    def _args_section(self, skip: int) -> pl.Expr:
        return pl.when(
            self.has_params.gt(skip).or_(self.dk.varargs.is_not_null())
        ).then(
            format_kwords(
                "\n\n        Args:\n{posargs}{varargs}",
                posargs=self.p_lists.docs.list.slice(skip).list.join("\n"),
                varargs=pl.when(self.dk.varargs.is_not_null()).then(
                    format_kwords(
                        "\n            *args ({pytypes}): `{dk_types}` expression",
                        pytypes=self.py.varargs_type,
                        dk_types=self.dk.varargs,
                    )
                ),
                ignore_nulls=True,
            )
        )

    def _params(self, *, skip: int) -> pl.Expr:
        """Signature parameters after the first `skip` ones, `null` if there are none.

        Returns:
            pl.Expr
        """
        return pl.concat_str(
            pl.when(self.has_params.gt(skip)).then(
                self.p_lists.signatures.list.slice(skip).list.join(", ")
            ),
            pl.when(self.dk.varargs.is_not_null()).then(
                pl.format("*args: {}", self.py.varargs_type)
            ),
            separator=", ",
            ignore_nulls=True,
        ).pipe(lambda joined: pl.when(joined.ne(EMPTY_STR)).then(joined))


def _see_also(py: PyCols) -> pl.Expr:
    return pl.when(py.aliases.list.len().gt(0)).then(
        format_kwords(
            "\n\n        See Also:\n            {aliases}",
            aliases=py.aliases.list.sort().list.join(", "),
            ignore_nulls=True,
        )
    )


def _description(dk: DuckCols, py: PyCols) -> pl.Expr:
    return (
        pl
        .when(dk.description.is_not_null())
        .then(
            dk.description.str
            .strip_chars()
            .str.replace_all("\u2019", "'")
            .str.replace_all('"', EMPTY_STR)
            .str.replace_all(r"\n[ \t]*", _INDENT2)
            .str.replace_all(r"\. ", _LINE_END)
            .str.replace_all(".\n        ", _LINE_END)
            .str.strip_chars_end(".")
        )
        .otherwise(pl.format("SQL {} function", py.sql_name))
    )


def _examples_section(dk: DuckCols) -> pl.Expr:
    non_empty = dk.examples.list.eval(
        pl.element().filter(pl.element().str.strip_chars().ne(EMPTY_STR))
    )
    txt = """

        Examples:
            ```sql
            {examples}
            ```"""
    return pl.when(non_empty.list.len().gt(0)).then(
        format_kwords(
            txt,
            examples=non_empty.list.eval(
                pl.element().str.replace_all(r"\n[ \t]*", _INDENT)
            ).list.join(_INDENT),
            ignore_nulls=True,
        )
    )


def _txt() -> str:
    return '''
    def {func_name}({params}) -> {return_type}:
        """{description}.

        **SQL name**: *{sql_name}*{see_also_section}{args_section}{examples_section}

        Returns:
            {return_type}
        """
        return {body}
        '''
