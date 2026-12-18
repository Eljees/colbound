from __future__ import annotations

import dataclasses
import datetime as _datetime
from collections.abc import Collection, ItemsView, KeysView, ValuesView
from decimal import Decimal
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    Protocol,
    cast,
    overload,
    runtime_checkable,
)

import polars as pl
lazy from polars.datatypes.classes import DataTypeClass as _PlDataTypeClass
lazy from polars.datatypes.classes import IntegerType as _PlIntegerType
lazy from polars.datatypes.classes import UnsignedIntegerType as _PlUnsignedIntegerType

lazy from colbound.expr import lit

if TYPE_CHECKING:
    from colbound.expr import Expr, Intersection, NoShape, Shape


@dataclasses.dataclass(frozen=True)
class Type[T]:
    """Pair a Python type with the Polars data type used to store its values."""

    ty: type[T]
    pl_ty: pl.DataType | _PlDataTypeClass

    def __call__(self, value: T) -> Expr[Shape, NoShape, T]:
        """Create a literal with this Polars data type.

        Returns:
            A typed expression that can be used with any input shape.
        """
        return lit(value).cast(self)


type Typeable[T] = Type[T] | type[T]


def from_typeable[T](t: Typeable[T]) -> Type[T]:
    """Resolve a Python type or an existing Colbound type.

    Returns:
        A descriptor pairing the Python type with its Polars representation.
    """
    if isinstance(t, Type):
        return cast(Type[T], t)
    if issubclass(t, Enum):
        # ty can't see that this is `T`, only that it is `Enum`
        return cast(Type[T], enum(t))
    return Type(t, pl.DataType.from_python(t))


BOOLEAN: Final = Type[bool](bool, pl.Boolean)

INT_8: Final = Type[int](int, pl.Int8)
INT_16: Final = Type[int](int, pl.Int16)
INT_32: Final = Type[int](int, pl.Int32)
INT_64: Final = Type[int](int, pl.Int64)

UINT_8: Final = Type[int](int, pl.UInt8)
UINT_16: Final = Type[int](int, pl.UInt16)
UINT_32: Final = Type[int](int, pl.UInt32)
UINT_64: Final = Type[int](int, pl.UInt64)

FLOAT_32: Final = Type[float](float, pl.Float32)
FLOAT_64: Final = Type[float](float, pl.Float64)

STRING: Final = Type[str](str, pl.String)
CATEGORICAL: Final = Type[str](str, pl.String)

DATE: Final = Type[_datetime.date](_datetime.date, pl.Date)
DATETIME: Final = Type[_datetime.datetime](_datetime.datetime, pl.Datetime())
TIME: Final = Type[_datetime.time](_datetime.time, pl.Time)
DURATION: Final = Type[_datetime.timedelta](_datetime.timedelta, pl.Duration)

type TimeUnit = Literal["ns", "us", "ms"]


def datetime(unit: TimeUnit = "ms", time_zone: str | None = None) -> Type[_datetime.datetime]:
    """Configure a timestamp type.

    Returns:
        A datetime descriptor with the requested time unit and optional time zone.
    """
    return Type(_datetime.datetime, pl.Datetime(unit, time_zone))


def list_of[T](ty: Typeable[T]) -> Type[list[T]]:
    """Construct a list type for the given element type.

    Returns:
        A descriptor for lists whose elements share the supplied data type.
    """
    return Type(list[T], pl.List(from_typeable(ty).pl_ty))


class StructMapping[M: Shape](Collection[Any], Protocol):
    """Track a struct column's shape so field access can be type checked."""

    @overload
    # ruff: ignore[ANN401]  # A string key carries no field type in a heterogeneous struct.
    def get(self, key: str, /) -> Any | None: ...
    @overload
    # ruff: ignore[ANN401]  # A string key carries no field type in a heterogeneous struct.
    def get[D](self, key: str, /, default: D) -> Any | D: ...

    # ruff: ignore[ANN401]  # A string key carries no field type in a heterogeneous struct.
    def __getitem__(self, key: str) -> Any: ...

    def keys(self) -> KeysView[str]: ...

    def values(self) -> ValuesView[Any]: ...

    def items(self) -> ItemsView[str, Any]: ...


def struct_of[M: Shape](ty: type[M]) -> Type[StructMapping[M]]:
    """Construct a struct type from a shape.

    Returns:
        A descriptor with one field for each dimension in the shape.
    """
    return Type(StructMapping[M], pl.Struct(ty.shape_meta().schema))


class DecimalType(Type[Decimal]):
    """A Colbound `Type` with specializations for handling `pl.Decimal`"""

    pl_ty: pl.Decimal

    def __call__(self, value: Decimal | int) -> Expr[Shape, NoShape, Decimal]:
        """Create a decimal literal from a decimal or integer.

        Returns:
            An expression with the configured precision and scale.
        """
        return super().__call__(cast(Decimal, value))


def decimal(precision: int | None = None, scale: int = 0) -> DecimalType:
    """Configure a fixed-point decimal type.

    Returns:
        A decimal descriptor with the requested precision and scale.
    """
    return DecimalType(Decimal, pl.Decimal(precision, scale))


@runtime_checkable
class _EnumTypeConnection[T](Protocol):
    @property
    def value(self) -> T: ...


type EnumOf[T] = Intersection[Enum, _EnumTypeConnection[T]]


@overload
def normalize_enum[T](value: Collection[EnumOf[T]]) -> Collection[T]: ...
@overload
def normalize_enum[T](value: T | EnumOf[T]) -> T: ...


def normalize_enum(value: object) -> object:
    """Convert enum members to their underlying values for Polars.

    Returns:
        A scalar value, a list of enum values, or the original input for non-enums.
    """
    match value:
        case Collection() if isinstance(next(iter(value), None), Enum):
            return [x.value for x in cast(Collection[Enum], value)]
        case Enum(value=v):
            return v
        case _:
            return value


def enum[E: Enum](enum: type[E]) -> Type[E]:
    """Choose a Polars representation for an enumeration.

    Returns:
        A descriptor using the common value type of the members.

    Raises:
        ValueError: The enumeration is empty or its members have different value types.
    """
    values = [member.value for member in enum.__members__.values()]
    value_types = {type(value) for value in values}
    if len(value_types) != 1:
        raise ValueError(f"{enum.__name__} must have exactly one value type")
    base_type = value_types.pop()
    if base_type is str:
        pl_ty = pl.Enum(values)
    elif base_type is int:
        pl_ty = integer_for(min(values), max(values))
    else:
        pl_ty = pl.DataType.from_python(base_type)

    return Type(enum, pl_ty)


def integer_for(min_value: int, max_value: int) -> type[_PlIntegerType]:
    """Choose an integer type for a range of values.

    Returns:
        A signed integer type or an unsigned type if the minimum is positive.
    """
    if min_value > 0:
        return unsigned_integer_for(max_value)
    if max_value < 1 << 7 and min_value >= -1 << 7:
        return pl.Int8
    if max_value < 1 << 15 and min_value >= -1 << 15:
        return pl.Int16
    if max_value < 1 << 31 and min_value >= -1 << 31:
        return pl.Int32
    return pl.Int64


def unsigned_integer_for(max_value: int) -> type[_PlUnsignedIntegerType]:
    """Choose an unsigned integer type for nonnegative values.

    Returns:
        The smallest supported unsigned type up to 64 bits for the provided maximum.
    """
    if max_value < 1 << 8:
        return pl.UInt8
    if max_value < 1 << 16:
        return pl.UInt16
    if max_value < 1 << 32:
        return pl.UInt32
    return pl.UInt64
