"""Helpers for iterating over arguments that may or may not be iterables."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import TYPE_CHECKING, override

from pyochain.prelude import Option, Seq, iterator
from sqlglot import exp

if TYPE_CHECKING:
    from pyochain.abc import PyoIterator

    from .typing import TryIter


class UpperStrEnum(StrEnum):
    """A `StrEnum` that automatically converts its values to uppercase."""

    @override
    @staticmethod
    def _generate_next_value_(
        name: str, start: object, count: object, last_values: object
    ) -> str:
        return name.upper()


def try_seq[T](val: TryIter[T]) -> Option[Seq[T]]:
    """Try to convert a potentially iterable value to an `Option[Seq]`.

    Args:
        val (TryIter[T]): The value to try to convert.

    Returns:
        Option[Seq[T]]: `Some(Seq)` if the value is iterable, otherwise `None`.
    """
    return try_iter(val).collect(Seq[T]).then_some()


def try_iter[T](val: TryIter[T]) -> PyoIterator[T]:
    """Try to iterate over a value that may or may not be iterable.

    Args:
        val (TryIter[T]): The value to try to iterate over.

    Returns:
        PyoIterator[T]: An iterator over the value if it is iterable, otherwise an iterator over a single element.
    """
    match val:
        case None:
            return iterator.empty()
        case str() | bytes() | bytearray() | exp.Expr():
            return iterator.once(val)  # pyright: ignore[reportReturnType]
        case Iterable():
            return iterator.from_iter(val)  # pyright: ignore[reportUnknownArgumentType]
        case _:
            return iterator.once(val)
