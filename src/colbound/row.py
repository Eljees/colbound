from __future__ import annotations

import dataclasses
from collections.abc import ItemsView, Iterator, KeysView, Mapping, ValuesView
from typing import Any, cast, overload

from colbound.expr import BoundDimension, Initializer, Shape, StructMapping
from colbound.types import EnumOf


def _filter_nones(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    if None in mapping.values():
        return {k: v for k, v in mapping.items() if v is not None}
    return mapping


@dataclasses.dataclass(frozen=True)
class Row[S: Shape](Mapping[str, Any]):
    """Read typed values from a single row using the dimensions of its shape.

    Unlike full `Entry`s, `Row`s can be built from a `DataFrame` with `iter_rows()` since they don't
    require a reified shape; in essence `Row`s come from `DataFrame`s, whereas `Entry`s can be put
    into `DataFrames`
    """

    mapping: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Ensure only present columns are set in the mapping"""
        if None in self.mapping.values():
            object.__setattr__(self, "mapping", {k: v for k, v in self.mapping.items() if v is not None})

    @classmethod
    def from_struct_mapping(cls, mapping: StructMapping[S]) -> Row[S]:
        return cls(cast(Mapping[str, Any], mapping))

    def __init__(self, mapping: Mapping[str, Any]) -> None:
        object.__setattr__(self, "mapping", _filter_nones(mapping))

    def __iter__(self) -> Iterator[str]:
        """Iterate over the columns present in the row.

        Returns:
            An iterator of column names with non-null values.
        """
        return iter(self.keys())

    def __len__(self) -> int:
        """Count the columns present in the row.

        Returns:
            The number of non-null entries.
        """
        return len(self.mapping)

    @overload
    def __getitem__[V: EnumOf[str]](self, dim: BoundDimension[S, list[V]]) -> list[str]: ...
    @overload
    def __getitem__[V: EnumOf[int]](self, dim: BoundDimension[S, list[V]]) -> list[int]: ...
    @overload
    def __getitem__[V: EnumOf[str]](self, dim: BoundDimension[S, V]) -> str: ...
    @overload
    def __getitem__[V: EnumOf[int]](self, dim: BoundDimension[S, V]) -> int: ...
    @overload
    def __getitem__[T](self, dim: BoundDimension[S, T] | str) -> T: ...

    def __getitem__(self, dim: BoundDimension[S, Any] | str) -> object:
        """Read a column by name or dimension.

        Returns:
            The stored value. Use `get` to supply a fallback for nulls.

        Raises:
            KeyError: The column is missing or null.
        """
        name = dim if isinstance(dim, str) else dim.name
        if (value := self.mapping[name]) is None:
            raise KeyError(f"{name!r} is null for row {self}")
        return value

    @overload
    def get[V: EnumOf[str]](self, dim: BoundDimension[S, V]) -> str | None: ...
    @overload
    def get[V: EnumOf[str], T](self, dim: BoundDimension[S, V], default: T) -> str | T: ...
    @overload
    def get[V: EnumOf[int]](self, dim: BoundDimension[S, V]) -> int | None: ...
    @overload
    def get[V: EnumOf[int], T](self, dim: BoundDimension[S, V], default: T) -> int | T: ...
    @overload
    def get[T](self, dim: BoundDimension[S, T] | str) -> T | None: ...
    @overload
    def get[T, U](self, dim: BoundDimension[S, T] | str, default: U) -> T | U: ...

    def get[U](  # ty: ignore[incompatible-method-override]  # Dimension keys refine Mapping.get.
        self, dim: BoundDimension[S, Any] | str, *args: U, **kwargs: U
    ) -> object:
        """Look up a column with an optional default.

        Returns:
            The stored value, or the default for a missing or null column.
        """
        name = dim if isinstance(dim, str) else dim.name
        return super().get(name, *args, **kwargs)

    def items(self) -> ItemsView[str, Any]:
        return self.mapping.items()

    def values(self) -> ValuesView[Any]:
        return self.mapping.values()

    def keys(self) -> KeysView[str]:
        return self.mapping.keys()

    def entry(self, shape: type[S]) -> Entry[S]:
        """Attach a runtime shape to this row.

        Returns:
            An entry suitable for constructing a frame of that shape.
        """
        return Entry(self.mapping, shape)


@dataclasses.dataclass(frozen=True)
class Entry[S: Shape](Row[S]):
    """Pair a row with the shape used to construct a frame."""

    # Entries are rows that reify their shape, so dataframes built from them can know their schema
    shape: type[S]

    @staticmethod
    def of[T: Shape](*initializers: Initializer[T, Any], partial: bool = False) -> Entry[T]:
        """Build a row from typed column initializers.

        ```python
        Entry.of(  # creates an Entry[Account]
            Account.name.set(account_name),  # ensures `account_name: str`
            Account.code.set(account_code),  # ensures `account_code: int`
        )
        ```

        Returns:
            An entry bound to the shared shape of the initializers.

        Raises:
            ValueError: No initializers were given.
            TypeError: The dimensions belong to different shapes.
            AttributeError: A required dimension is missing and `partial` is false.
        """
        if not initializers:
            raise ValueError("Columns must be provided to initialize a row")
        shape = initializers[0].dimension.shape
        if any(i.dimension.shape != shape for i in initializers):
            shapes = {i.dimension.shape for i in initializers}
            raise TypeError(f"Different shapes used to intialize a row, found {shapes}")
        row = {i.dimension.name: i.value for i in initializers}
        if not partial and row.keys() != shape.shape_meta().datatypes.keys():
            missing = shape.shape_meta().datatypes.keys() - row.keys()
            raise AttributeError(f"Not all dimensions provided to intialise shape, missing {missing}")
        return Entry(row, shape)

    @classmethod
    def partial[T: Shape](cls, *initializers: Initializer[T, Any]) -> Entry[T]:
        """Build a row that may omit some dimensions.

        ```python
        Entry.partial(  # creates an Entry[Account]
            Account.name.set(account_name),  # ensures `account_name: str`
            Account.code.set(account_code),  # ensures `account_code: int`
        )
        ```

        This allows some columns to be left unset

        Returns:
            An entry containing the supplied values.

        Raises:
            ValueError: No initializers were given.
            TypeError: The dimensions belong to different shapes.
        """
        return cls.of(*initializers, partial=True)
