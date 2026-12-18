"""Typed wrappers for expr and schema (shape) operations, the core of Colbound"""

from __future__ import annotations

import builtins
import dataclasses
import datetime
import enum
from abc import ABC
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    LiteralString,
    Never,
    Self,
    TypeAlias,
    TypedDict,
    TypeVar,
    Unpack,
    cast,
    final,
    overload,
)

import polars as pl
import polars.datatypes
import polars.expr.whenthen

from colbound.series import Series
from colbound.types import (
    STRING,
    EnumOf,
    StructMapping,
    Type,
    Typeable,
    from_typeable,
    normalize_enum,
)
lazy from colbound.row import Row

if TYPE_CHECKING:
    from ty_extensions import Intersection


type Value = (
    int
    | float
    | str
    | EnumOf[int]
    | EnumOf[float]
    | Decimal
    | datetime.date
    | datetime.datetime
    | datetime.time
    | datetime.timedelta
    | Sequence[Value]
    | Mapping[str, Value]
    | enum.Enum
)


@dataclasses.dataclass(frozen=True)
class ShapeMeta[S: Shape]:
    """Inspect a shape without reserving names that users might choose for columns."""

    shape: type[S]

    @property
    def datatypes(self) -> Mapping[str, pl.DataType | type]:
        """A mapping from dimension name to their polars data type"""
        return {d.name: d.ty.pl_ty for d in self.dimensions}

    @property
    def schema(self) -> pl.Schema:
        """Build the Polars schema used to enforce the shape at runtime."""
        return pl.Schema(self.datatypes)

    @property
    def dimensions(self) -> Iterable[BoundDimension[S, Any]]:
        """Walk the columns in schema order.

        Yields:
            Each bound dimension, with local definitions taking precedence over inherited ones.
        """
        # Anything locally overwritten should be considered seen, so not pulled from base classes
        seen = set(vars(self.shape).keys())
        # Iterate through base classes, rather than use `__dict__`, to preserve definition order
        # which must match runtime behaviour
        for cls in self.shape.__bases__:
            if issubclass(cls, Shape) and cls is not Shape:
                for dimension in cls.shape_meta().dimensions:
                    if dimension.name not in seen:
                        yield dataclasses.replace(dimension, shape=self.shape)
                    seen.add(dimension.name)

        # Walk the class namespace in declaration order.
        for key in vars(self.shape):
            # Can't use `vars(...).values()` since the descriptor won't be bound, have to getattr
            if isinstance(value := getattr(self.shape, key), BoundDimension):
                yield value


type WithColumn[S, A: LiteralString, T] = Intersection[S, AliasShape[A, T]]


class ShapeType(type):
    """Metaclass defining shape-level operators"""

    def shape_intersection[S: Shape, Q: Shape](cls: type[S], other: type[Q]) -> Intersection[type[S], type[Q]]:
        return cls & other

    # ruff: ignore[A002]  # Preserve the public type= keyword.
    def with_column[S: Shape, A: LiteralString, T](
        cls: type[S],
        name: A,
        type: Typeable[T],
    ) -> Intersection[type[S], type[AliasShape[A, T]]]:
        return cls & AliasShape.of(name, type)

    def __and__[S: Shape, Q: Shape](cls: type[S], other: type[Q]) -> Intersection[type[S], type[Q]]:
        if cls is other:
            return cls
        # Switch the order if other <: cls, to avoid inconsistent MRO
        left, right = (cls, other) if not issubclass(other, cls) else (other, cls)
        return cast(
            "Intersection[type[S], type[Q]]",
            ShapeType(f"{left.__name__}&{right.__name__}", (left, right), {}),
        )


class Shape(metaclass=ShapeType):
    """Declare column names and types as dimensions on a class.

    ```python
    class Account(cb.Shape):
        name = cb.dimension(str)
        code = cb.dimension(int)
    ```

    Use those dimensions to build typed expressions for an `Account` frame.

    ```python
    df.filter(Account.code.ne(0), Account.name.str.contains("SIM").not_())
    ```
    """

    @classmethod
    def shape_meta(cls) -> ShapeMeta[Self]:
        """Inspect the schema of this shape.

        Returns:
            Metadata for the shape, including its dimensions and Polars data types.
        """
        return ShapeMeta(cls)


@dataclasses.dataclass(frozen=True)
class Dimension[T]:
    """Declare a column on a shape and bind it when the class attribute is read.

    Use `cb.dimension` with a Python type or a Colbound type descriptor.
    The column name defaults to the attribute name.
    """

    ty: Type[T]
    name: str = ""

    def __get__[S: Shape](self, shape: S | None, shape_type: type[S] | None = None) -> BoundDimension[S, T]:
        """Bind a column to the shape through which it was accessed.

        Returns:
            A dimension carrying the owning shape, column name and data type.

        Raises:
            AssertionError: Neither an instance nor an owning shape was provided.
        """
        if shape_type is None:
            if shape is None:
                raise AssertionError("A dimension requires an instance or an owning shape")
            shape_type = type(shape)
        return BoundDimension(shape_type, self.ty, self.name)

    def __set_name__(self, _owner: type, name: str) -> None:
        if not self.name:
            object.__setattr__(self, "name", name)


# Alias lookup consumes a name and produces a value. Invariant parameters would
# make the intersection of two differently typed aliases collapse to Never.
_Name_contra = TypeVar("_Name_contra", bound=LiteralString, contravariant=True)
_Value_co = TypeVar("_Value_co", covariant=True)


# ruff: ignore[UP046]  # Attribute names are contravariant and field values covariant.
class AliasShape(Shape, Generic[_Name_contra, _Value_co]):
    if TYPE_CHECKING:

        @overload
        def __getattr__(self, name: _Name_contra, /) -> BoundDimension[Self, _Value_co]: ...
        # Intersecting with object preserves fields supplied by other shapes.
        @overload
        def __getattr__(self, name: str, /) -> object: ...
        def __getattr__(self, name: str, /) -> object:
            raise NotImplementedError

    @staticmethod
    # ruff: ignore[A002]  # Preserve the public type= keyword.
    def of[S: LiteralString, U](name: S, type: Typeable[U]) -> type[AliasShape[S, U]]:
        class _AliasShape(AliasShape[LiteralString, object]): ...

        ty = from_typeable(type)
        setattr(_AliasShape, name, Dimension(ty, name))
        _AliasShape.__name__ = f"AliasShape[Literal[{name!r}], {ty}]"
        # The descriptor above binds the literal name and value type at runtime.
        return cast(builtins.type[AliasShape[S, U]], _AliasShape)


_A = TypeVar("_A", bound=LiteralString)

# Arithmetic with a scalar adds no shape requirements, so SA defaults to Shape.
# The shared implementations accept every input shape via contravariance
# (Never) and leave the result value type to the overloads.
_S_contra = TypeVar("_S_contra", bound="Shape", contravariant=True)
_R_contra = TypeVar("_R_contra", bound="Shape", contravariant=True)
_T = TypeVar("_T")


@dataclasses.dataclass(frozen=True)
# ruff: ignore[UP046]  # Keep input shapes contravariant and alias names and values invariant.
class Alias(Generic[_S_contra, _A, _T]):
    name: _A
    source_expr: ExoExpr[_S_contra, _T]

    def construct_shape(self, context: pl.Schema | pl.DataFrame | pl.LazyFrame) -> type[AliasShape[_A, _T]]:
        pl_ty = pl.dtype_of(self.expr).collect_dtype(context)
        ty = Type(cast(type[_T], pl_ty.to_python()), pl_ty)

        return AliasShape.of(self.name, ty)

    @property
    def expr(self) -> pl.Expr:
        return self.source_expr.expr.alias(self.name)


def dimension[T](ty: Typeable[T], name: str = "") -> Dimension[T]:
    return Dimension(from_typeable(ty), name)


def _pl_expr(expr: object) -> pl.Expr:
    """Convert an expression or literal to a Polars expression.

    Returns:
        The underlying expression or a literal with its inferred data type.
    """
    return (
        expr.expr
        if isinstance(expr, (Expr, AggExpr))
        else pl.lit(normalize_enum(expr), dtype=from_typeable(type(expr)).pl_ty)
    )


def _pl_expr_or_none(expr: object) -> pl.Expr | None:
    return _pl_expr(expr) if expr is not None else None


def _expr_or_lit[S: Shape, T](expr: Expr[S, Never, T] | T) -> Expr[S, Never, T]:
    """Wrap a literal as a typed expression when needed.

    Returns:
        The original expression or a new literal expression.
    """
    if isinstance(expr, Expr):
        return cast(Expr[S, Never, T], expr)
    return Expr.lit(expr)


# An expression that is local to a shape
type EndoAggExpr[S: Shape, T] = AggExpr[S, S, T]
# An expression where the output shape is irrelevant, useful for when an expression is being
# consumed rather than stored, i.e. in a filter
type ExoAggExpr[S: Shape, T] = AggExpr[S, Never, T]
# An expression which is intermediary and cannot be stored in a shape, it must be mapped to a new
# column, e.g. using `to`, to be stored
type MesoAggExpr[S: Shape, T] = AggExpr[S, Never, T]


@dataclasses.dataclass(frozen=True, eq=False)
# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class AggExpr(Generic[_S_contra, _R_contra, _T]):
    """Represent a computation that reduces a group of rows to one value."""

    expr: pl.Expr

    def coalesce[S: Shape](self: AggExpr[S, _R_contra, _T], *others: ExoAggExpr[S, _T]) -> AggExpr[S, _R_contra, _T]:
        return AggExpr(pl.coalesce(self.expr, *map(_pl_expr, others)))

    def null_when_eq[S: Shape](
        self: AggExpr[S, _R_contra, _T], value: ExoAggExpr[S, _T] | _T
    ) -> AggExpr[S, _R_contra, _T]:
        return AggExpr(pl.when(self.expr.ne(_pl_expr(value))).then(self.expr))

    def to[Q: Shape](self, dimension: BoundDimension[Q, _T]) -> AggExpr[_S_contra, Q, _T]:
        # We don't cast here in case it's an `agg`; Polars has weird casting behaviour with
        # this and there's no way to tell Polars is this to be aggregated
        return AggExpr(self.expr.alias(dimension.name))

    def over[Q: Shape = Shape](
        self,
        *exprs: ExoExpr[_S_contra, Any] | ExoExpr[Q, Any],
        order_by: Iterable[ExoExpr[_S_contra, Any] | ExoExpr[Q, Any]] | None = None,
        mapping_strategy: Literal["group_to_rows", "join", "explode"] = "group_to_rows",
    ) -> Expr[Intersection[_S_contra, Q], _R_contra, _T]:
        """Evaluate the aggregation within each group defined by `exprs`.

        Use `group_to_rows` to align results with the input rows, `join` to attach each group or `explode` to expand it.

        ```
        # Find multiple ids attached to the same username
        accounts.filter(Account.id.count().over(Account.username).gt(1))
        ```

        Returns:
            A window expression mapped back to rows according to `mapping_strategy`.
        """
        return IntermediateExpr(
            self.expr.over(
                # Polars needs these key names to be unique, otherwise it raises `DuplicateError`
                *(_pl_expr(e).alias(f"_key{i}") for i, e in enumerate(exprs)),
                order_by=(_pl_expr(e) for e in order_by) if order_by else None,
                mapping_strategy=mapping_strategy,
            )
        )

    @overload
    def __add__[SA: Shape = Shape](
        self, other: ExoAggExpr[SA, _T] | _T
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __add__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __add__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __add__[D: datetime.date | datetime.datetime, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, D],
        other: ExoAggExpr[SA, datetime.timedelta] | datetime.timedelta,
    ) -> MesoAggExpr[Intersection[_S_contra, SA], D]: ...

    def __add__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(self.expr + _pl_expr(other))

    @overload
    def __radd__(self, other: _T) -> MesoAggExpr[_S_contra, _T]: ...
    @overload
    def __radd__[N: float | Decimal](
        self: AggExpr[_S_contra, _R_contra, N] | AggExpr[_S_contra, _R_contra, int], other: int | N
    ) -> MesoAggExpr[_S_contra, N]: ...
    @overload
    def __radd__[D: datetime.date | datetime.datetime](
        self: AggExpr[_S_contra, _R_contra, D], other: datetime.timedelta
    ) -> MesoAggExpr[_S_contra, D]: ...

    def __radd__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(_pl_expr(other) + self.expr)

    @overload
    def __sub__[SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, datetime.date | datetime.datetime],
        other: ExoAggExpr[SA, datetime.date | datetime.datetime] | datetime.date | datetime.datetime,
    ) -> MesoAggExpr[Intersection[_S_contra, SA], datetime.timedelta]: ...
    @overload
    def __sub__[SA: Shape = Shape](
        self, other: ExoAggExpr[SA, _T] | _T
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __sub__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __sub__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __sub__[D: datetime.date | datetime.datetime, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, D],
        other: ExoAggExpr[SA, datetime.timedelta] | datetime.timedelta,
    ) -> MesoAggExpr[Intersection[_S_contra, SA], D]: ...

    def __sub__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(self.expr - _pl_expr(other))

    @overload
    def __rsub__[D: datetime.date | datetime.datetime | datetime.timedelta](
        self: AggExpr[_S_contra, _R_contra, D], other: D
    ) -> MesoAggExpr[_S_contra, datetime.timedelta]: ...
    @overload
    def __rsub__(self, other: _T) -> MesoAggExpr[_S_contra, _T]: ...
    @overload
    def __rsub__[N: float | Decimal](
        self: AggExpr[_S_contra, _R_contra, N] | AggExpr[_S_contra, _R_contra, int], other: int | N
    ) -> MesoAggExpr[_S_contra, N]: ...
    @overload
    def __rsub__[D: datetime.date | datetime.datetime](
        self: AggExpr[_S_contra, _R_contra, datetime.timedelta], other: D
    ) -> MesoAggExpr[_S_contra, D]: ...

    def __rsub__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(_pl_expr(other) - self.expr)

    @overload
    def __mul__[SA: Shape = Shape](
        self, other: ExoAggExpr[SA, _T] | _T
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __mul__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __mul__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...

    def __mul__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(self.expr * _pl_expr(other))

    @overload
    def __rmul__(self, other: _T) -> MesoAggExpr[_S_contra, _T]: ...
    @overload
    def __rmul__[N: (float, Decimal)](
        self: AggExpr[_S_contra, _R_contra, N] | AggExpr[_S_contra, _R_contra, int], other: int
    ) -> MesoAggExpr[_S_contra, N]: ...

    def __rmul__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(_pl_expr(other) * self.expr)

    @overload
    def __pow__[SA: Shape = Shape](
        self, other: ExoAggExpr[SA, _T] | _T
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __pow__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __pow__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...

    def __pow__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(self.expr ** _pl_expr(other))

    @overload
    def __rpow__[SA: Shape = Shape](
        self, other: ExoAggExpr[SA, _T] | _T
    ) -> MesoAggExpr[Intersection[_S_contra, SA], _T]: ...
    @overload
    def __rpow__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __rpow__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...

    def __rpow__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(_pl_expr(other) ** self.expr)

    @overload
    def __truediv__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, N] | N
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __truediv__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __truediv__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __truediv__[SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, int] | int
    ) -> MesoAggExpr[Intersection[_S_contra, SA], float]: ...  # Ints give floats when divided

    def __truediv__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(self.expr / _pl_expr(other))

    @overload
    def __rtruediv__(
        self: AggExpr[_S_contra, _R_contra, int], other: int
    ) -> MesoAggExpr[_S_contra, float]: ...  # Ints give floats when divided
    @overload
    def __rtruediv__[N: (float, Decimal)](
        self: AggExpr[_S_contra, _R_contra, N] | AggExpr[_S_contra, _R_contra, int], other: N | int
    ) -> MesoAggExpr[_S_contra, N]: ...

    def __rtruediv__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(_pl_expr(other) / self.expr)

    @overload
    def __floordiv__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, N] | N
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __floordiv__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __floordiv__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __floordiv__[SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, int] | int
    ) -> MesoAggExpr[Intersection[_S_contra, SA], float]: ...  # Ints give floats when divided

    def __floordiv__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(self.expr // _pl_expr(other))

    def __rfloordiv__[N: (float, Decimal, int), SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N] | AggExpr[_S_contra, _R_contra, int], other: N | int
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]:
        return AggExpr(_pl_expr(other) // self.expr)

    @overload
    def __mod__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, N] | N
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __mod__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N], other: ExoAggExpr[SA, int] | int
    ) -> AggExpr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __mod__[N: float | Decimal, SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, N] | N
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __mod__[SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, int], other: ExoAggExpr[SA, int] | int
    ) -> MesoAggExpr[Intersection[_S_contra, SA], float]: ...  # Ints give floats when divided

    def __mod__(self, other: object) -> MesoAggExpr[Never, Any]:
        return AggExpr(self.expr % _pl_expr(other))

    def __rmod__[N: (float, Decimal, int), SA: Shape = Shape](
        self: AggExpr[_S_contra, _R_contra, N] | AggExpr[_S_contra, _R_contra, int], other: N | int
    ) -> MesoAggExpr[Intersection[_S_contra, SA], N]:
        return AggExpr(_pl_expr(other) % self.expr)

    def __neg__[N: (float, Decimal, datetime.timedelta, int)](
        self: AggExpr[_S_contra, _R_contra, N],
    ) -> AggExpr[_S_contra, _R_contra, N]:
        return AggExpr(-self.expr)

    def __invert__(
        self: AggExpr[_S_contra, _R_contra, bool],
    ) -> AggExpr[_S_contra, _R_contra, bool]:
        return AggExpr(~self.expr)

    def abs[N: float | Decimal | int](
        self: AggExpr[_S_contra, _R_contra, N],
    ) -> AggExpr[_S_contra, _R_contra, N]:
        return AggExpr(self.expr.abs())


class _StrSplitOptions(TypedDict, total=False):
    inclusive: bool
    literal: bool
    strict: bool


@dataclasses.dataclass(frozen=True)
class StrExprNamespace[S: Shape, R: Shape, T]:
    """Namespace for string functions, similar to `pl.Expr.str`"""

    expr: Expr[S, R, T]

    @overload
    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with literal.
    def contains[Q: Shape](
        self, substring: ExoExpr[Q, str], literal: bool = False
    ) -> MesoExpr[Intersection[S, Q], bool]: ...
    @overload
    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with literal.
    def contains(self, substring: str, literal: bool = False) -> MesoExpr[S, bool]: ...

    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with literal.
    def contains[Q: Shape](
        self, substring: ExoExpr[Q, str] | str, literal: bool = False
    ) -> MesoExpr[Intersection[S, Q], bool]:
        """Search each string for a regex or a literal substring.

        Returns:
            A Boolean expression indicating which strings contain a match.
        """
        substr = _pl_expr(substring)
        return IntermediateExpr(self.expr.expr.str.contains(substr, literal=literal))

    def contains_any(self, substrings: Collection[str], *, ascii_case_insensitive: bool = False) -> MesoExpr[S, bool]:
        """Search for any of the supplied substrings.

        Returns:
            A Boolean expression that optionally ignores ASCII case.
        """
        return IntermediateExpr(
            self.expr.expr.str.contains_any(substrings, ascii_case_insensitive=ascii_case_insensitive)
        )

    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with literal.
    def count_matches[Q: Shape](
        self, substring: ExoExpr[Q, str] | str, literal: bool = False
    ) -> MesoExpr[Intersection[S, Q], int]:
        """Count matches of a regular expression or literal substring.

        Returns:
            The number of non-overlapping matches in each string.
        """
        substr = _pl_expr(substring)
        return IntermediateExpr(self.expr.expr.str.count_matches(substr, literal=literal))

    def decode(self, encoding: Literal["hex", "base64"]) -> MesoExpr[S, bytes]:
        return IntermediateExpr(self.expr.expr.str.decode(encoding))

    def encode(self, encoding: Literal["hex", "base64"]) -> EndoExpr[S, str]:
        return IntermediateExpr(self.expr.expr.str.encode(encoding))

    def normalize(self, form: Literal["NFC", "NFKC", "NFD", "NFKD"] = "NFC") -> EndoExpr[S, str]:
        return IntermediateExpr(self.expr.expr.str.normalize(form))

    def escape_regex(self) -> EndoExpr[S, str]:
        """Escape regex metacharacters.

        Returns:
            A pattern that matches the original string literally.
        """
        return IntermediateExpr(self.expr.expr.str.escape_regex())

    def extract[Q: Shape](
        self, pattern: ExoExpr[Q, str] | str, group_index: int = 1
    ) -> EndoExpr[Intersection[S, Q], str]:
        """Select a capture group by its index.

        Returns:
            The captured text for the first match, or null if the group did not match.
        """
        return IntermediateExpr(self.expr.expr.str.extract(_pl_expr(pattern), group_index))

    def extract_all[Q: Shape](self, pattern: ExoExpr[Q, str] | str) -> MesoExpr[Intersection[S, Q], list[str]]:
        """Find all non-overlapping regex matches.

        Returns:
            A list of matching strings for each input value.
        """
        return IntermediateExpr(self.expr.expr.str.extract_all(_pl_expr(pattern)))

    def extract_groups[Q: Shape](
        self, pattern: ExoExpr[Q, str] | str
    ) -> MesoExpr[Intersection[S, Q], Mapping[str, str]]:
        """Apply a regular expression to each string.

        Returns:
            An expression containing the matches for each input value.
        """
        return IntermediateExpr(self.expr.expr.str.extract_all(_pl_expr(pattern)))

    def extract_many[Q: Shape](
        self,
        patterns: Collection[ExoExpr[Q, str] | str] | ExoExpr[Q, list[str]] | ExoExpr[Q, str] | str,
        *,
        ascii_case_insensitive: bool = False,
        overlapping: bool = False,
        leftmost: bool = False,
    ) -> MesoExpr[Intersection[S, Q], list[str]]:
        """Search for multiple literal patterns in one pass.

        Returns:
            The matching substrings in each row, including overlaps when requested.
        """
        pats = (
            [_pl_expr(e) for e in patterns]
            if isinstance(patterns, Collection) and not isinstance(patterns, str)
            else _pl_expr(patterns)
        )
        return IntermediateExpr(
            self.expr.expr.str.extract_many(
                pats,
                ascii_case_insensitive=ascii_case_insensitive,
                overlapping=overlapping,
                leftmost=leftmost,
            )
        )

    def find[Q: Shape](
        self, substring: ExoExpr[Q, str] | str, *, literal: bool = False, strict: bool = True
    ) -> MesoExpr[Intersection[S, Q], int]:
        """Locate the first match of a pattern.

        Returns:
            The byte offset of the match, or null if the pattern was absent.
        """
        substr = _pl_expr(substring)
        return IntermediateExpr(self.expr.expr.str.find(substr, literal=literal, strict=strict))

    def find_many[Q: Shape](
        self,
        patterns: ExoExpr[Q, str] | str,
        *,
        ascii_case_insensitive: bool = False,
        overlapping: bool = False,
        leftmost: bool = False,
    ) -> MesoExpr[Intersection[S, Q], list[int]]:
        """Locate occurrences of the supplied patterns.

        Returns:
            The matching byte offsets for each row.
        """
        pats = (
            [_pl_expr(e) for e in patterns]
            if isinstance(patterns, Collection) and not isinstance(patterns, str)
            else _pl_expr(patterns)
        )
        return IntermediateExpr(
            self.expr.expr.str.find_many(
                pats,
                ascii_case_insensitive=ascii_case_insensitive,
                overlapping=overlapping,
                leftmost=leftmost,
            )
        )

    def head[Q: Shape](self, n: ExoExpr[Q, int] | int) -> Expr[Intersection[S, Q], S, str]:
        """Take characters from the start of each string.

        Returns:
            A string expression containing the selected prefixes.
        """
        return IntermediateExpr(self.expr.expr.str.head(_pl_expr(n)))

    def tail[Q: Shape](self, n: ExoExpr[Q, int] | int) -> Expr[Intersection[S, Q], S, str]:
        """Take characters from the end of each string.

        Returns:
            A string expression containing the selected suffixes.
        """
        return IntermediateExpr(self.expr.expr.str.tail(_pl_expr(n)))

    def pad_end[Q: Shape](
        self, length: ExoExpr[Q, int] | int, fill_char: str = " "
    ) -> Expr[Intersection[S, Q], S, str]:
        """Pad each string on the right to the requested length.

        Returns:
            The padded strings, leaving longer values unchanged.
        """
        return IntermediateExpr(self.expr.expr.str.pad_end(_pl_expr(length), fill_char))

    def pad_start[Q: Shape](
        self, length: ExoExpr[Q, int] | int, fill_char: str = " "
    ) -> Expr[Intersection[S, Q], S, str]:
        """Pad each string on the left to the requested length.

        Returns:
            The padded strings, leaving longer values unchanged.
        """
        return IntermediateExpr(self.expr.expr.str.pad_start(_pl_expr(length), fill_char))

    def json_path_match[Q: Shape](self, json_path: ExoExpr[Q, str] | str) -> Expr[Intersection[S, Q], S, str]:
        """Evaluate a JSONPath query on each string.

        Returns:
            The first matching value as text, or null if the query did not match.
        """
        return IntermediateExpr(self.expr.expr.str.json_path_match(_pl_expr(json_path)))

    def starts_with[Q: Shape](self, suffix: ExoExpr[Q, str] | str) -> MesoExpr[Intersection[S, Q], bool]:
        """Test the beginning of each string.

        Returns:
            A Boolean expression indicating which strings have the requested prefix.
        """
        return IntermediateExpr(self.expr.expr.str.starts_with(_pl_expr(suffix)))

    def ends_with[Q: Shape](self, suffix: ExoExpr[Q, str] | str) -> MesoExpr[Intersection[S, Q], bool]:
        """Test the end of each string.

        Returns:
            A Boolean expression indicating which strings have the requested suffix.
        """
        return IntermediateExpr(self.expr.expr.str.ends_with(_pl_expr(suffix)))

    def len_chars(self) -> MesoExpr[S, int]:
        """Count Unicode characters in each value.

        Returns:
            A length in characters for each string.
        """
        return IntermediateExpr(self.expr.expr.str.len_chars())

    def len_bytes(self) -> MesoExpr[S, int]:
        """Measure the UTF-8 encoding of each value.

        Returns:
            A length in bytes for each string.
        """
        return IntermediateExpr(self.expr.expr.str.len_bytes())

    def join(self, sep: str) -> AggExpr[S, R, str]:
        """Concatenate the strings in each group.

        Args:
            sep: Separator to insert between successive strings.

        Returns:
            An aggregation with `sep` between successive values.
        """
        return AggExpr(self.expr.expr.str.join(sep))

    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with literal.
    def replace[SA: Shape, SB: Shape](
        self,
        pattern: ExoExpr[SA, str] | str,
        value: ExoExpr[SB, str] | str,
        literal: bool = False,
        n: int = 1,
    ) -> Expr[Intersection[S, SA] | SB, R, str]:
        """Replace up to `n` matches of a regex or literal pattern.

        Returns:
            Strings with the selected matches replaced by `value`.
        """
        return IntermediateExpr(self.expr.expr.str.replace(_pl_expr(pattern), _pl_expr(value), literal=literal, n=n))

    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with literal.
    def replace_all[SA: Shape, SB: Shape](
        self, pattern: ExoExpr[SA, str] | str, value: ExoExpr[SB, str] | str, literal: bool = False
    ) -> Expr[Intersection[S, SA] | SB, R, str]:
        """Replace every match of a regex or literal pattern.

        Returns:
            Strings with all matching spans replaced by `value`.
        """
        return IntermediateExpr(self.expr.expr.str.replace_all(_pl_expr(pattern), _pl_expr(value), literal=literal))

    def replace_many[SA: Shape, SB: Shape](
        self,
        patterns: Collection[ExoExpr[SA, str] | str] | ExoExpr[SA, list[str]] | ExoExpr[SA, str] | str,
        replace_with: Collection[ExoExpr[SB, str] | str] | ExoExpr[SB, list[str]] | ExoExpr[SB, str] | str,
        *,
        ascii_case_insensitive: bool = False,
        leftmost: bool = False,
    ) -> Expr[Intersection[S, SA] | SB, R, str]:
        """Apply multiple literal replacements in one pass.

        Returns:
            Strings with each matched pattern replaced by its corresponding value.
        """
        pats = (
            [_pl_expr(e) for e in patterns]
            if isinstance(patterns, Collection) and not isinstance(patterns, str)
            else _pl_expr(patterns)
        )
        rws = (
            [_pl_expr(e) for e in replace_with]
            if isinstance(replace_with, Collection) and not isinstance(replace_with, str)
            else _pl_expr(replace_with)
        )
        return IntermediateExpr(
            self.expr.expr.str.replace_many(pats, rws, ascii_case_insensitive=ascii_case_insensitive, leftmost=leftmost)
        )

    def strip_chars[SA: Shape](
        self, characters: ExoExpr[SA, str] | str | None = None
    ) -> Expr[Intersection[S, SA], R, str]:
        """Trim characters from both ends of each string.

        Returns:
            Strings without leading and trailing characters from the given set.
        """
        return IntermediateExpr(self.expr.expr.str.strip_chars(_pl_expr_or_none(characters)))

    def strip_chars_end[SA: Shape](
        self, characters: ExoExpr[SA, str] | str | None = None
    ) -> Expr[Intersection[S, SA], R, str]:
        """Trim trailing characters from each string.

        Returns:
            Strings with the matching characters removed from the right.
        """
        return IntermediateExpr(self.expr.expr.str.strip_chars_end(_pl_expr_or_none(characters)))

    def strip_chars_start[SA: Shape](
        self, characters: ExoExpr[SA, str] | str | None = None
    ) -> Expr[Intersection[S, SA], R, str]:
        """Trim leading characters from each string.

        Returns:
            Strings with the matching characters removed from the left.
        """
        return IntermediateExpr(self.expr.expr.str.strip_chars_start(_pl_expr_or_none(characters)))

    def strip_prefix[SA: Shape](
        self, prefix: ExoExpr[SA, str] | str | None = None
    ) -> Expr[Intersection[S, SA], R, str]:
        """Remove one occurrence of the prefix when present.

        Returns:
            Strings with a matching prefix removed and other values unchanged.
        """
        return IntermediateExpr(self.expr.expr.str.strip_prefix(_pl_expr_or_none(prefix)))

    def strip_suffix[SA: Shape](
        self, prefix: ExoExpr[SA, str] | str | None = None
    ) -> Expr[Intersection[S, SA], R, str]:
        """Remove one occurrence of the suffix when present.

        Returns:
            Strings with a matching suffix removed and other values unchanged.
        """
        return IntermediateExpr(self.expr.expr.str.strip_suffix(_pl_expr_or_none(prefix)))

    # ruff: ignore[A002]  # Preserve the public format= keyword.
    def to_date(self, format: str, *, strict: bool = True) -> MesoExpr[S, datetime.date]:
        return IntermediateExpr(self.expr.expr.str.to_date(format, strict=strict))

    # ruff: ignore[A002]  # Preserve the public format= keyword.
    def to_datetime(
        self,
        format: str,
        *,
        time_unit: Literal["ns", "us", "ms"] | None = None,
        strict: bool = True,
    ) -> MesoExpr[S, datetime.date]:
        return IntermediateExpr(self.expr.expr.str.to_datetime(format, strict=strict, time_unit=time_unit))

    def to_lowercase(self) -> Expr[S, R, T]:
        return IntermediateExpr(self.expr.expr.str.to_lowercase())

    def to_uppercase(self) -> Expr[S, R, T]:
        return IntermediateExpr(self.expr.expr.str.to_uppercase())

    def to_titlecase(self) -> Expr[S, R, T]:
        return IntermediateExpr(self.expr.expr.str.to_titlecase())

    def reverse(self) -> Expr[S, R, T]:
        return IntermediateExpr(self.expr.expr.str.reverse())

    def to_decimal(self, *, scale: int) -> ExoExpr[S, Decimal]:
        return IntermediateExpr(self.expr.expr.str.to_decimal(scale=scale))

    def to_integer[SA: Shape](
        self, *, base: ExoExpr[SA, int] | int = 10, dtype: Typeable[int] = int, strict: bool = True
    ) -> ExoExpr[Intersection[S, SA], int]:
        return IntermediateExpr(
            self.expr.expr.str.to_integer(
                base=_pl_expr(base),
                dtype=cast(polars.datatypes.IntegerType, from_typeable(dtype).pl_ty),
                strict=strict,
            )
        )

    def is_not_empty(self) -> MesoExpr[S, bool]:
        return IntermediateExpr(self.expr.expr.is_not_null() & self.expr.expr.ne(""))

    def split[SA: Shape](
        self, sep: ExoExpr[SA, str] | str, **options: Unpack[_StrSplitOptions]
    ) -> MesoExpr[Intersection[S, SA], list[str]]:
        """Split each value at occurrences of `sep`.

        Returns:
            A list of substrings for each row.
        """
        return IntermediateExpr(self.expr.expr.str.split(_pl_expr(sep), **options))

    def splitn[SA: Shape](self, sep: ExoExpr[SA, str] | str, n: int) -> MesoExpr[Intersection[S, SA], list[str]]:
        """Split each value into at most `n` parts.

        Returns:
            The split fields, with any remaining text in the last field.
        """
        return IntermediateExpr(self.expr.expr.str.splitn(_pl_expr(sep), n))

    def split_exact[SA: Shape](
        self, sep: ExoExpr[SA, str] | str, n: int, *, inclusive: bool = False
    ) -> MesoExpr[Intersection[S, SA], list[str]]:
        """Split each string exactly `n` times.

        Returns:
            The resulting fields, padded with nulls when there are too few separators.
        """
        return IntermediateExpr(self.expr.expr.str.split_exact(_pl_expr(sep), n, inclusive=inclusive))

    def slice[SA: Shape, SB: Shape](
        self, offset: ExoExpr[SA, int] | int, length: ExoExpr[SB, int] | int | None = None
    ) -> MesoExpr[Intersection[S, SA, SB], str]:
        """Take a substring starting at `offset`.

        Returns:
            Up to `length` characters, or the rest of the string if the length is omitted.
        """
        return IntermediateExpr(
            self.expr.expr.str.slice(_pl_expr(offset), _pl_expr(length) if length is not None else None)
        )


@dataclasses.dataclass(frozen=True)
class DtExprNamespace[S: Shape, R: Shape, T]:
    """Namespace for date and datetime functions, similar to `pl.Expr.dt`"""

    expr: Expr[S, R, T]

    def date(self) -> Expr[S, R, datetime.date]:
        """Extract the calendar date from each value.

        Returns:
            A date expression without the time component.
        """
        return IntermediateExpr(self.expr.expr.dt.date())

    def offset_by[Q: Shape](self, offset: str | ExoExpr[Q, str]) -> Expr[Intersection[S, Q], R, datetime.date]:
        """Apply a Polars calendar offset to each value.

        Returns:
            The dates or datetimes shifted by the requested interval.
        """
        return IntermediateExpr(self.expr.expr.dt.offset_by(_pl_expr(offset)))

    # ruff: ignore[A002]  # Preserve the public format= keyword.
    def strftime(self, format: str) -> MesoExpr[S, str]:
        return IntermediateExpr(self.expr.expr.dt.strftime(format))

    def year(self) -> MesoExpr[S, int]:
        """Extract the calendar year.

        Returns:
            The year number for each date.
        """
        return IntermediateExpr(self.expr.expr.dt.year())

    def month(self) -> MesoExpr[S, int]:
        """Extract the calendar month.

        Returns:
            Month numbers from 1 through 12.
        """
        return IntermediateExpr(self.expr.expr.dt.month())

    def day(self) -> MesoExpr[S, int]:
        """Extract the day of the month.

        Returns:
            Day numbers starting at 1.
        """
        return IntermediateExpr(self.expr.expr.dt.day())

    def add_business_days[Q: Shape](
        self,
        offset: int | ExoExpr[Q, int],
        roll: Literal["step", "snap", "raise", "forward", "backward"] = "step",
    ) -> Expr[Intersection[S, Q], R, datetime.date]:
        """Shift dates by `offset` business days.

        For a weekend start, `roll` controls which business day to use.

        - `step` counts the first move onto a business day as a step.
        - `snap` moves to a business day before counting the offset.
        - `forward` and `backward` always roll in the indicated direction.
        - `raise` rejects weekend starts.

        Returns:
            Dates adjusted according to `roll` when the starting day falls on a weekend.
        """
        dt = self.expr.expr.dt
        match roll:
            case "snap" | "step":
                go_forward = _pl_expr(offset).ge(0) if roll == "snap" else _pl_expr(offset).le(0)
                dt = (
                    pl.when(go_forward)
                    .then(dt.add_business_days(0, roll="forward"))
                    .otherwise(dt.add_business_days(0, roll="backward"))
                ).dt
                roll = "raise"
        return IntermediateExpr(dt.add_business_days(_pl_expr(offset), roll=roll))

    def total_days(self: DtExprNamespace[S, R, datetime.timedelta]) -> MesoExpr[S, int]:
        """Measure each duration in days.

        Returns:
            The total number of days in each duration.
        """
        return IntermediateExpr(self.expr.expr.dt.total_days())

    def total_seconds(self: DtExprNamespace[S, R, datetime.timedelta]) -> MesoExpr[S, int]:
        """Measure each duration in seconds.

        Returns:
            The total number of seconds in each duration.
        """
        return IntermediateExpr(self.expr.expr.dt.total_seconds())

    def weekday(self: DtExprNamespace[S, R, datetime.date]) -> MesoExpr[S, int]:
        """Extract the ISO weekday.

        Returns:
            Numbers from 1 for Monday to 7 for Sunday. Subtract 1 for Python's weekday convention.
        """
        return IntermediateExpr(self.expr.expr.dt.weekday())

    def month_start(self: DtExprNamespace[S, R, datetime.date]) -> Expr[S, R, datetime.date]:
        """Move each date to the beginning of its month.

        Returns:
            The first calendar day of each corresponding month.
        """
        return IntermediateExpr(self.expr.expr.dt.month_start())

    def month_end(self: DtExprNamespace[S, R, datetime.date]) -> Expr[S, R, datetime.date]:
        """Move each date to the end of its month.

        Returns:
            The last calendar day of each corresponding month.
        """
        return IntermediateExpr(self.expr.expr.dt.month_end())


@dataclasses.dataclass(frozen=True)
class ListExprNamespace[S: Shape, R: Shape, T]:
    """Namespace for list functions, similar to `pl.Expr.list`"""

    expr: Expr[S, R, list[T]]

    def explode_to[Q: Shape](self, to: BoundDimension[Q, T]) -> Explosion[S, Q, T]:
        """Expand a list column into rows in a target dimension.

        Returns:
            An explosion that binds each element to `to`.
        """
        return Explosion(self.expr, to)

    def unique(self) -> Expr[S, R, list[T]]:
        """Remove duplicate elements within each list.

        Returns:
            One list of distinct elements per input row.
        """
        return IntermediateExpr(self.expr.expr.list.unique())

    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with descending.
    def sort(self, descending: bool = False) -> Expr[S, R, list[T]]:
        """Sort the elements of each list independently.

        Returns:
            Lists in ascending or descending order, preserving the frame's row order.
        """
        return IntermediateExpr(self.expr.expr.list.sort(descending=descending))

    def explode(self) -> MesoExpr[S, T]:
        """Flatten a list expression into individual elements.

        Use this before an aggregation. To expand the rows of a frame, use `explode_to`.

        Returns:
            An expression whose length can differ from the input column.
        """
        return IntermediateExpr(self.expr.expr.list.explode())

    def set_difference[Q: Shape](self, other: ExoExpr[Q, list[T]] | list[T]) -> Expr[Intersection[S, Q], R, list[T]]:
        return IntermediateExpr(self.expr.expr.list.set_difference(_pl_expr(other)))

    def set_intersection[Q: Shape](self, other: ExoExpr[Q, list[T]] | list[T]) -> Expr[Intersection[S, Q], R, list[T]]:
        return IntermediateExpr(self.expr.expr.list.set_intersection(_pl_expr(other)))

    def set_union[Q: Shape](self, other: ExoExpr[Q, list[T]] | list[T]) -> Expr[Intersection[S, Q], R, list[T]]:
        return IntermediateExpr(self.expr.expr.list.set_union(_pl_expr(other)))

    def contains[Q: Shape](self, other: ExoExpr[Q, T] | T) -> MesoExpr[Intersection[S, Q], bool]:
        return IntermediateExpr(self.expr.expr.list.contains(_pl_expr(other)))

    def len(self) -> MesoExpr[S, int]:
        return IntermediateExpr(self.expr.expr.list.len())

    def drop_nulls(self) -> Expr[S, R, list[T]]:
        return IntermediateExpr(self.expr.expr.list.drop_nulls())

    def concat[Q: Shape](self, other: ExoExpr[Q, list[T]] | list[T]) -> Expr[Intersection[S, Q], R, list[T]]:
        return IntermediateExpr(self.expr.expr.list.concat(_pl_expr(other)))

    def head[Q: Shape](self, n: int | ExoExpr[Q, int]) -> Expr[Intersection[S, Q], R, list[T]]:
        return IntermediateExpr(self.expr.expr.list.head(_pl_expr(n)))

    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with null_on_oob.
    def get[Q: Shape](self, index: ExoExpr[Q, int] | int, null_on_oob: bool = False) -> Expr[S, R, T]:
        return IntermediateExpr(self.expr.expr.list.get(_pl_expr(index), null_on_oob=null_on_oob))

    def join[Q: Shape](
        self: ListExprNamespace[S, R, str], sep: ExoExpr[Q, str] | str
    ) -> Expr[Intersection[S, Q], R, str]:
        return IntermediateExpr(self.expr.expr.list.join(_pl_expr(sep)))

    def eval[U](self, expr: ExoExpr[Element[T], U]) -> MesoExpr[S, list[U]]:
        """Evaluate an expression for each element of every list.

        Imagine we had the ages for various family members, and we wanted to know the age in 5
        years time:

        +---------+-----------+
        | surname |   ages    |
        +---------+-----------+
        | Baggins | [111, 33] |
        | Gamgee  | [38]      |
        +---------+-----------+

        Compute the ages five years from now with `cb.element()`.

        ```python
        five_years_from_now = families.with_columns(Family.ages.list.eval(cb.element() + 5).to(Family.ages))
        ```

        Returns:
            One list per row, with the element type determined by `expr`.
        """
        return IntermediateExpr(self.expr.expr.list.eval(expr.expr))


@dataclasses.dataclass(frozen=True)
class StructExprNamespace[S: Shape, R: Shape, M: Shape]:
    """Namespace for struct functions"""

    expr: Expr[S, R, StructMapping[M]]

    def field[T](self, dim: BoundDimension[M, T]) -> MesoExpr[S, T]:
        return IntermediateExpr(self.expr.expr.struct.field(dim.name))

    def __getitem__[T](self, dim: BoundDimension[M, T]) -> MesoExpr[S, T]:
        return self.field(dim)

    def map_rows_to[T, Q: Shape](
        self, transform: Callable[[Row[M]], T | None], to: BoundDimension[Q, T]
    ) -> Expr[S, Q, T]:
        """Apply a Python function to each struct as a typed row.

        Returns:
            An expression bound to the destination dimension `to`.
        """
        return self.expr.map_to(lambda x: transform(Row.from_struct_mapping(x)), to)


@dataclasses.dataclass(frozen=True)
# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class Explosion(Generic[_S_contra, _R_contra, _T]):
    """An expression that can "explode" a frame to a new row for each output value"""

    expr: ExoExpr[_S_contra, list[_T]]
    to: BoundDimension[_R_contra, _T]


class _ReplaceKwargs(TypedDict, total=False):
    default: pl.Expr | None


# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class Expr(ABC, Generic[_S_contra, _R_contra, _T]):
    """Describe a typed operation on one or more columns."""

    # Subclasses expose either frozen dataclass fields or computed properties.
    # A runtime property here would prevent the dataclasses from setting the field.
    if TYPE_CHECKING:

        @property
        def expr(self) -> pl.Expr: ...

    # A literal operand adds no shape requirements to the expression.
    def gt[SA: Shape = Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return IntermediateExpr(self.expr.gt(_pl_expr(other)))

    def lt[SA: Shape = Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return IntermediateExpr(self.expr.lt(_pl_expr(other)))

    def ge[SA: Shape = Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return IntermediateExpr(self.expr.ge(_pl_expr(other)))

    def le[SA: Shape = Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return IntermediateExpr(self.expr.le(_pl_expr(other)))

    def eq[SA: Shape = Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return IntermediateExpr(self.expr.eq(_pl_expr(other)))

    def ne[SA: Shape = Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return IntermediateExpr(self.expr.ne(_pl_expr(other)))

    @overload
    def __gt__[SA: Shape](self, other: ExoExpr[SA, _T]) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def __gt__(self, other: _T) -> MesoExpr[_S_contra, bool]: ...

    def __gt__[SA: Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return self.gt(other)

    @overload
    def __lt__[SA: Shape](self, other: ExoExpr[SA, _T]) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def __lt__(self, other: _T) -> MesoExpr[_S_contra, bool]: ...

    def __lt__[SA: Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return self.lt(other)

    @overload
    def __ge__[SA: Shape](self, other: ExoExpr[SA, _T]) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def __ge__(self, other: _T) -> MesoExpr[_S_contra, bool]: ...

    def __ge__[SA: Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return self.ge(other)

    @overload
    def __le__[SA: Shape](self, other: ExoExpr[SA, _T]) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def __le__(self, other: _T) -> MesoExpr[_S_contra, bool]: ...

    def __le__[SA: Shape](self, other: ExoExpr[SA, _T] | _T) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return self.le(other)

    @overload
    def __ne__[SA: Shape](self, other: ExoExpr[SA, _T]) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def __ne__(self, other: _T) -> MesoExpr[_S_contra, bool]: ...

    def __ne__[SA: Shape](  # ty: ignore[incompatible-method-override]  # Elementwise comparison returns an expression.
        self, other: ExoExpr[SA, _T] | _T
    ) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return self.ne(other)

    @overload
    def __eq__[SA: Shape](self, other: ExoExpr[SA, _T]) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def __eq__(self, other: _T) -> MesoExpr[_S_contra, bool]: ...

    def __eq__[SA: Shape](  # ty: ignore[incompatible-method-override]  # Elementwise comparison returns an expression.
        self, other: ExoExpr[SA, _T] | _T
    ) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        return self.eq(other)

    def __hash__[SA: Shape](self) -> int:
        return hash(self.expr)

    @overload
    def is_between[SA: Shape](
        self,
        start: ExoExpr[SA, _T] | _T,
        end: ExoExpr[SA, _T] | _T,
        closed: Literal["both", "left", "right", "none"] = "both",
    ) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def is_between(
        self, start: _T, end: _T, closed: Literal["both", "left", "right", "none"] = "both"
    ) -> MesoExpr[_S_contra, bool]: ...

    def is_between[SA: Shape](
        self,
        start: ExoExpr[SA, _T] | _T,
        end: ExoExpr[SA, _T] | _T,
        closed: Literal["both", "left", "right", "none"] = "both",
    ) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        """Test each value against two bounds.

        Returns:
            A Boolean expression with endpoint inclusion controlled by `closed`.
        """
        return IntermediateExpr(self.expr.is_between(_pl_expr(start), _pl_expr(end), closed))

    def round[N: (float, int)](self: Expr[_S_contra, _R_contra, N], decimals: int = 0) -> Expr[_S_contra, _R_contra, N]:
        return IntermediateExpr(self.expr.round(decimals))

    def floor[N: (float, int)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        return IntermediateExpr(self.expr.floor())

    def ceil[N: (float, int)](self: Expr[_S_contra, _R_contra, N]) -> Expr[_S_contra, _R_contra, N]:
        return IntermediateExpr(self.expr.ceil())

    def is_null(self) -> MesoExpr[_S_contra, bool]:
        return IntermediateExpr(self.expr.is_null())

    def is_nan(
        self: Expr[_S_contra, _R_contra, float] | Expr[_S_contra, _R_contra, int],
    ) -> MesoExpr[_S_contra, bool]:
        return IntermediateExpr(self.expr.is_nan())

    def is_infinite(
        self: Expr[_S_contra, _R_contra, float] | Expr[_S_contra, _R_contra, int],
    ) -> MesoExpr[_S_contra, bool]:
        return IntermediateExpr(self.expr.is_infinite())

    def is_not_null(self) -> MesoExpr[_S_contra, bool]:
        return IntermediateExpr(self.expr.is_not_null())

    def is_not_nan(
        self: Expr[_S_contra, _R_contra, float] | Expr[_S_contra, _R_contra, int],
    ) -> MesoExpr[_S_contra, bool]:
        return IntermediateExpr(self.expr.is_not_nan())

    def is_finite(
        self: Expr[_S_contra, _R_contra, float] | Expr[_S_contra, _R_contra, int],
    ) -> MesoExpr[_S_contra, bool]:
        return IntermediateExpr(self.expr.is_finite())

    def not_(self: Expr[_S_contra, _R_contra, bool]) -> Expr[_S_contra, _R_contra, bool]:
        return IntermediateExpr(self.expr.not_())

    @overload
    def is_in[SA: Shape](
        self, other: ExoExpr[SA, builtins.list[_T]]
    ) -> MesoExpr[Intersection[_S_contra, SA], bool]: ...
    @overload
    def is_in(self, other: Collection[_T] | Series[_T]) -> MesoExpr[_S_contra, bool]: ...

    def is_in[SA: Shape](
        self, other: ExoExpr[SA, builtins.list[_T]] | Collection[_T] | Series[_T]
    ) -> MesoExpr[Intersection[_S_contra, SA], bool]:
        match other:
            case Series():
                return IntermediateExpr(self.expr.is_in(other.data))
            case Expr():
                return IntermediateExpr(self.expr.is_in(other.expr))
            case Collection():
                return IntermediateExpr(self.expr.is_in(normalize_enum(other)))

    @staticmethod
    def lit[L](expr: L | None) -> MesoExpr[Shape, L]:
        return IntermediateExpr(_pl_expr(expr))

    @overload
    def fill_null[SA: Shape](self, fill: ExoExpr[SA, _T] | _T) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def fill_null(self, fill: _T) -> Expr[_S_contra, _R_contra, _T]: ...
    @overload
    def fill_null[SA: Shape](
        self, *, strategy: Literal["forward", "backward", "min", "max", "mean", "zero", "one"]
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...

    def fill_null[SA: Shape](
        self,
        fill: ExoExpr[SA, _T] | _T | None = None,
        strategy: Literal["forward", "backward", "min", "max", "mean", "zero", "one"] | None = None,
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]:
        """Fill missing values in the column.

        Returns:
            An expression with nulls replaced by the supplied value or strategy.
        """
        return IntermediateExpr(self.expr.fill_null(_pl_expr(fill) if fill is not None else None, strategy))

    def backward_fill(self) -> Expr[_S_contra, _R_contra, _T]:
        """Fill nulls from the next available value.

        Equivalent to [`fill_null(strategy="backward")`][colbound.expr.Expr.fill_null].

        Returns:
            A column where trailing nulls remain null if there is no later value.
        """
        return IntermediateExpr(self.expr.backward_fill())

    def fill_nan[SA: Shape](
        self, fill: ExoExpr[SA, _T] | _T | None
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]:
        return IntermediateExpr(self.expr.fill_nan(_pl_expr(fill)))

    def reverse(self) -> Expr[_S_contra, _R_contra, _T]:
        return IntermediateExpr(self.expr.reverse())

    def to[Q: Shape](self, dimension: BoundDimension[Q, _T]) -> Expr[_S_contra, Q, _T]:
        return IntermediateExpr(self.expr.alias(dimension.name).cast(dimension.ty.pl_ty))

    def to_out(self, label: builtins.str) -> Expr[_S_contra, Never, _T]:
        """Rename an expression for output.

        Returns:
            A labeled expression that can be bound to a shape with `to`.
        """
        return IntermediateExpr(self.expr.alias(label))

    def alias[A: LiteralString](self, label: A) -> Alias[_S_contra, A, _T]:
        """Name an additional column for `with_columns`.

        ```python
        class Name:
            first = cb.dimension(str)
            last = cb.dimension(str)


        names_with_lengths = names.with_columns(
            (names.s.first.str.len_chars() + names.s.last.len_chars()).alias("length")
        )
        longest_length = names_with_lengths[names_with_lengths.s.length].max()
        ```

        Returns:
            An alias that carries the literal column name and the expression's value type.
        """
        return Alias(label, self)

    def agg(self) -> MesoAggExpr[_S_contra, builtins.list[_T]]:
        """Collect the values in each group.

        Returns:
            A list aggregation that preserves the element type.
        """
        return AggExpr(self.expr)

    def gather_every(self, n: int, offset: int = 0) -> MesoAggExpr[_S_contra, builtins.list[_T]]:
        """Sample every `n`th value in each group starting at `offset`.

        Returns:
            An aggregation containing the sampled values as a list.
        """
        return AggExpr(self.expr.gather_every(n, offset))

    def sum(self) -> AggExpr[_S_contra, _R_contra, _T]:
        return AggExpr(self.expr.sum())

    def mode(self) -> AggExpr[_S_contra, _R_contra, _T]:
        return AggExpr(self.expr.mode())

    def mean[N: (int, float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> AggExpr[_S_contra, _R_contra, N]:
        return AggExpr(self.expr.mean())

    def median[N: (int, float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> AggExpr[_S_contra, _R_contra, N]:
        return AggExpr(self.expr.median())

    # ruff: ignore[FBT001, FBT002]  # Preserve positional calls with maintain_order.
    def unique(self, maintain_order: bool = False) -> Expr[_S_contra, _R_contra, _T]:
        return IntermediateExpr(self.expr.unique(maintain_order=maintain_order))

    def drop_nulls(self) -> Expr[_S_contra, _R_contra, _T]:
        return IntermediateExpr(self.expr.drop_nulls())

    def sort(self, *, descending: bool = False) -> Expr[_S_contra, _R_contra, _T]:
        return IntermediateExpr(self.expr.sort(descending=descending))

    def sort_by[S: Shape](
        self: Expr[S, _R_contra, _T], *by: ExoExpr[S, Any], descending: bool = False
    ) -> Expr[S, _R_contra, _T]:
        return IntermediateExpr(self.expr.sort_by(*map(_pl_expr, by), descending=descending))

    def first(self) -> AggExpr[_S_contra, _R_contra, _T]:
        return AggExpr(self.expr.first())

    def last(self) -> AggExpr[_S_contra, _R_contra, _T]:
        return AggExpr(self.expr.last())

    def min(self) -> AggExpr[_S_contra, _R_contra, _T]:
        return AggExpr(self.expr.min())

    def max(self) -> AggExpr[_S_contra, _R_contra, _T]:
        return AggExpr(self.expr.max())

    def count(self) -> MesoAggExpr[_S_contra, int]:
        return AggExpr(self.expr.count())

    def len(self) -> MesoAggExpr[_S_contra, int]:
        return AggExpr(self.expr.len())

    def implode(self: MesoExpr[_S_contra, _T]) -> MesoExpr[_S_contra, builtins.list[_T]]:
        """Combine the values of a column into one list.

        Use `agg` to collect a separate list for each group.

        Returns:
            A single-element series containing that list.
        """
        return IntermediateExpr(self.expr.implode())

    @overload
    def over[Q: Shape = Shape](
        self,
        *exprs: ExoExpr[_S_contra, Any] | ExoExpr[Q, Any] | ExoExpr[Intersection[_S_contra, Q], Any],
        order_by: Iterable[ExoExpr[_S_contra, Any] | ExoExpr[Q, Any] | ExoExpr[Intersection[_S_contra, Q], Any]]
        | None = None,
        mapping_strategy: Literal["group_to_rows"] = "group_to_rows",
    ) -> MesoExpr[Intersection[_S_contra, Q], _T]: ...
    @overload
    def over[Q: Shape = Shape](
        self,
        *exprs: ExoExpr[_S_contra, Any] | ExoExpr[Q, Any] | ExoExpr[Intersection[_S_contra, Q], Any],
        order_by: Iterable[ExoExpr[_S_contra, Any] | ExoExpr[Q, Any] | ExoExpr[Intersection[_S_contra, Q], Any]]
        | None = None,
        mapping_strategy: Literal["join"],
    ) -> MesoExpr[Intersection[_S_contra, Q], builtins.list[_T]]: ...

    def over(
        self,
        *exprs: ExoExpr[Never, Any],
        order_by: Iterable[ExoExpr[Never, Any]] | None = None,
        mapping_strategy: Literal["group_to_rows", "join"] = "group_to_rows",
    ) -> MesoExpr[Never, _T] | MesoExpr[Never, builtins.list[_T]]:
        """Evaluate the expression within groups defined by `exprs`.

        Use `group_to_rows` to keep the original row layout or `join` to attach the full group to every row.

        ```
        # Find accounts with a US-region account with the same username
        accounts.filter(Account.region.over(Account.username, mapping_strategy="join").list.contains("US"))
        ```

        Returns:
            A window expression whose output is list-valued when `mapping_strategy` is `"join"`.
        """
        return IntermediateExpr(
            self.expr.over(
                *(_pl_expr(e) for e in exprs),
                order_by=(_pl_expr(e) for e in order_by) if order_by else None,
                mapping_strategy=mapping_strategy,
            )
        )

    @staticmethod
    def _normalize_mapping[A, B](mapping: Mapping[A, B]) -> Mapping[A, B]:
        # Assume uniform key and value types so we only need to inspect one pair.
        pair = next(iter(mapping.items()), ())
        if builtins.any(isinstance(x, enum.Enum) for x in pair):
            return {normalize_enum(k): normalize_enum(v) for k, v in mapping.items()}
        return mapping

    def replace[S: Shape](
        self: Expr[S, _R_contra, _T],
        mapping: Mapping[_T, _T | None],
        *,
        default: ExoExpr[S, _T] | _T | None = None,
        or_null: bool = False,
    ) -> Expr[S, _R_contra, _T]:
        """Translate values with a lookup table.

        Returns:
            The mapped values, keeping unmatched values unless `default` or `or_null` is set.
        """
        mapping = self._normalize_mapping(mapping)
        if default is not None:
            return IntermediateExpr(self.expr.replace_strict(mapping, default=_pl_expr(default)))
        if or_null:
            return IntermediateExpr(self.expr.replace_strict(mapping, default=None))
        return IntermediateExpr(self.expr.replace(mapping))

    def replace_to[Q: Shape, U](
        self,
        mapping: Mapping[_T, U | None],
        to: BoundDimension[Q, U],
        *,
        default: ExoExpr[_S_contra, U] | U | None = None,
        or_null: bool = False,
    ) -> Expr[_S_contra, Q, U]:
        """Translate values and bind them to another dimension.

        Map every input value or provide a fallback with `default` or `or_null`.

        Returns:
            An expression with the name and data type of `to`.
        """
        kwargs = _ReplaceKwargs()
        if default is not None:
            kwargs["default"] = _pl_expr(default)
        elif or_null:
            kwargs["default"] = None
        mapping = self._normalize_mapping(mapping)

        return IntermediateExpr(self.expr.replace_strict(mapping, return_dtype=to.ty.pl_ty, **kwargs).alias(to.name))

    def replace_out[U](
        self,
        mapping: Mapping[_T, U | None],
        ty: Typeable[U],
        *,
        default: ExoExpr[_S_contra, U] | U | None = None,
        or_null: bool = False,
    ) -> MesoExpr[_S_contra, U]:
        """Translate values to a specified output type.

        Map every input value or provide a fallback with `default` or `or_null`.

        Returns:
            An unbound expression with the requested data type.
        """
        kwargs = _ReplaceKwargs()
        if default is not None:
            kwargs["default"] = _pl_expr(default)
        elif or_null:
            kwargs["default"] = None
        mapping = self._normalize_mapping(mapping)

        return IntermediateExpr(self.expr.replace_strict(mapping, return_dtype=from_typeable(ty).pl_ty, **kwargs))

    def map_to[Q: Shape, U](
        self, transform: Callable[[_T], U | None], to: BoundDimension[Q, U]
    ) -> Expr[_S_contra, Q, U]:
        """Apply a Python function and bind its output to a dimension.

        Returns:
            An expression using the destination column's name and data type.
        """
        return IntermediateExpr(self.expr.map_elements(transform, to.ty.pl_ty).alias(to.name))

    def map_out[U](self, transform: Callable[[_T], U | None], ty: Typeable[U]) -> MesoExpr[_S_contra, U]:
        """Apply a Python function with an explicit output type.

        Returns:
            An intermediate expression that can be assigned to a compatible dimension.
        """
        return IntermediateExpr(self.expr.map_elements(transform, from_typeable(ty).pl_ty))

    def cast(self, ty: Typeable[_T], *, strict: bool = True) -> Expr[_S_contra, _R_contra, _T]:
        """Change the Polars representation while keeping the Python type.

        Returns:
            A converted expression with the original shape binding.
        """
        return IntermediateExpr(self.expr.cast(from_typeable(ty).pl_ty, strict=strict))

    def cast_out[U](self, ty: Typeable[U], *, strict: bool = True) -> MesoExpr[_S_contra, U]:
        """Convert the column to a different Python type.

        Returns:
            An intermediate expression of the new type, ready to bind with `to`.
        """
        return IntermediateExpr(self.expr.cast(from_typeable(ty).pl_ty, strict=strict))

    def __or__[SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, bool], other: ExoExpr[SA, bool] | bool
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, bool]:
        return IntermediateExpr(self.expr | _pl_expr(other))

    def __and__[SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, bool], other: ExoExpr[SA, bool] | bool
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, bool]:
        return IntermediateExpr(self.expr & _pl_expr(other))

    def __xor__[T: (bool, int), SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, T], other: ExoExpr[SA, T] | T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, T]:
        return IntermediateExpr(self.expr ^ _pl_expr(other))

    def __rxor__[T: (bool, int), SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, T], other: T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, T]:
        return IntermediateExpr(_pl_expr(other) ^ self.expr)

    @overload
    def __add__[SA: Shape = Shape](
        self, other: ExoExpr[SA, _T] | _T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __add__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, int] | int
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __add__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, N] | N
    ) -> MesoExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __add__[D: datetime.date | datetime.datetime, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, D],
        other: ExoExpr[SA, datetime.timedelta] | datetime.timedelta,
    ) -> MesoExpr[Intersection[_S_contra, SA], D]: ...

    def __add__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(self.expr + _pl_expr(other))

    @overload
    def __radd__(self, other: _T) -> MesoExpr[_S_contra, _T]: ...
    @overload
    def __radd__[N: float | Decimal](
        self: Expr[_S_contra, _R_contra, N] | Expr[_S_contra, _R_contra, int], other: int | N
    ) -> MesoExpr[_S_contra, N]: ...
    @overload
    def __radd__[D: datetime.date | datetime.datetime](
        self: Expr[_S_contra, _R_contra, D], other: datetime.timedelta
    ) -> MesoExpr[_S_contra, D]: ...

    def __radd__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(_pl_expr(other) + self.expr)

    @overload
    def __sub__[SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, datetime.date | datetime.datetime],
        other: ExoExpr[SA, datetime.date | datetime.datetime] | datetime.date | datetime.datetime,
    ) -> MesoExpr[Intersection[_S_contra, SA], datetime.timedelta]: ...
    @overload
    def __sub__[SA: Shape = Shape](
        self, other: ExoExpr[SA, _T] | _T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __sub__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, int] | int
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __sub__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, N] | N
    ) -> MesoExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __sub__[D: datetime.date | datetime.datetime, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, D],
        other: ExoExpr[SA, datetime.timedelta] | datetime.timedelta,
    ) -> MesoExpr[Intersection[_S_contra, SA], D]: ...

    def __sub__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(self.expr - _pl_expr(other))

    @overload
    def __rsub__[D: datetime.date | datetime.datetime | datetime.timedelta](
        self: Expr[_S_contra, _R_contra, D], other: D
    ) -> MesoExpr[_S_contra, datetime.timedelta]: ...
    @overload
    def __rsub__(self, other: _T) -> MesoExpr[_S_contra, _T]: ...
    @overload
    def __rsub__[N: float | Decimal](
        self: Expr[_S_contra, _R_contra, N] | Expr[_S_contra, _R_contra, int], other: int | N
    ) -> MesoExpr[_S_contra, N]: ...
    @overload
    def __rsub__[D: datetime.date | datetime.datetime](
        self: Expr[_S_contra, _R_contra, datetime.timedelta], other: D
    ) -> MesoExpr[_S_contra, D]: ...

    def __rsub__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(_pl_expr(other) - self.expr)

    @overload
    def __mul__[SA: Shape = Shape](
        self, other: ExoExpr[SA, _T] | _T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __mul__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, int] | int
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __mul__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, N] | N
    ) -> MesoExpr[Intersection[_S_contra, SA], N]: ...

    def __mul__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(self.expr * _pl_expr(other))

    @overload
    def __rmul__(self, other: _T) -> MesoExpr[_S_contra, _T]: ...
    @overload
    def __rmul__[N: (float, Decimal)](self: Expr[_S_contra, _R_contra, N], other: int) -> MesoExpr[_S_contra, N]: ...

    def __rmul__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(_pl_expr(other) * self.expr)

    @overload
    def __pow__[SA: Shape = Shape](
        self, other: ExoExpr[SA, _T] | _T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def __pow__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, int] | int
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __pow__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, N] | N
    ) -> MesoExpr[Intersection[_S_contra, SA], N]: ...

    def __pow__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(self.expr ** _pl_expr(other))

    def __rpow__[N: float | Decimal](
        self: Expr[_S_contra, _R_contra, int] | Expr[_S_contra, _R_contra, N], other: int | N
    ) -> MesoExpr[_S_contra, N]:
        return IntermediateExpr(_pl_expr(other) ** self.expr)

    @overload
    def __truediv__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, N] | N
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __truediv__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, int] | int
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __truediv__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, N] | N
    ) -> MesoExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __truediv__[SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, int] | int
    ) -> MesoExpr[Intersection[_S_contra, SA], float]: ...  # Ints give floats when divided

    def __truediv__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(self.expr / _pl_expr(other))

    @overload
    @overload
    def __rtruediv__(
        self: Expr[_S_contra, _R_contra, int], other: int
    ) -> MesoExpr[_S_contra, float]: ...  # Ints give floats when divided
    @overload
    def __rtruediv__[N: (float, Decimal)](
        self: Expr[_S_contra, _R_contra, N] | Expr[_S_contra, _R_contra, int], other: N | int
    ) -> MesoExpr[_S_contra, N]: ...

    def __rtruediv__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(_pl_expr(other) / self.expr)

    @overload
    def __floordiv__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, N] | N
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __floordiv__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, int] | int
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __floordiv__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, N] | N
    ) -> MesoExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __floordiv__[SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, int] | int
    ) -> MesoExpr[Intersection[_S_contra, SA], int]: ...

    def __floordiv__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(self.expr // _pl_expr(other))

    def __rfloordiv__[N: (float, Decimal, int)](
        self: Expr[_S_contra, _R_contra, N] | Expr[_S_contra, _R_contra, int], other: N | int
    ) -> MesoExpr[_S_contra, N]:
        return IntermediateExpr(_pl_expr(other) // self.expr)

    @overload
    def __mod__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, N] | N
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __mod__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, N], other: ExoExpr[SA, int] | int
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, N]: ...
    @overload
    def __mod__[N: float | Decimal, SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, N] | N
    ) -> MesoExpr[Intersection[_S_contra, SA], N]: ...
    @overload
    def __mod__[SA: Shape = Shape](
        self: Expr[_S_contra, _R_contra, int], other: ExoExpr[SA, int] | int
    ) -> MesoExpr[Intersection[_S_contra, SA], int]: ...

    def __mod__(self, other: object) -> MesoExpr[Never, Any]:
        return IntermediateExpr(self.expr % _pl_expr(other))

    def __rmod__[N: (float, Decimal, int)](
        self: Expr[_S_contra, _R_contra, N] | Expr[_S_contra, _R_contra, int], other: N | int
    ) -> MesoExpr[_S_contra, N]:
        return IntermediateExpr(_pl_expr(other) % self.expr)

    def __neg__[N: (int, float, Decimal, datetime.timedelta)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        return IntermediateExpr(-self.expr)

    def __invert__(self: Expr[_S_contra, _R_contra, bool]) -> Expr[_S_contra, _R_contra, bool]:
        return IntermediateExpr(~self.expr)

    def __abs__[N: (int, float, Decimal, datetime.timedelta)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        return self.abs()

    def abs[N: (int, float, Decimal, datetime.timedelta)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        return IntermediateExpr(self.expr.abs())

    def is_unique(self) -> MesoExpr[_S_contra, bool]:
        return IntermediateExpr(self.expr.is_unique())

    @overload
    def coalesce(self, *others: _T) -> Expr[_S_contra, _R_contra, _T]: ...
    @overload
    def coalesce[SA: Shape](
        self,
        *others: ExoExpr[_S_contra, _T] | ExoExpr[SA, _T] | ExoExpr[Intersection[_S_contra, SA], _T] | _T,
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...

    def coalesce[SA: Shape](
        self,
        *others: ExoExpr[_S_contra, _T] | ExoExpr[SA, _T] | ExoExpr[Intersection[_S_contra, SA], _T] | _T,
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]:
        return IntermediateExpr(pl.coalesce(self.expr, *(_pl_expr(e) for e in others)))

    def null_when[SA: Shape](
        self,
        *conditions: ExoExpr[_S_contra, bool] | ExoExpr[SA, bool] | ExoExpr[Intersection[_S_contra, SA], bool],
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]:
        return when(*conditions).otherwise(self)

    def null_when_eq[Q: Shape](self, expr: ExoExpr[Q, _T] | _T) -> Expr[Intersection[_S_contra, Q], _R_contra, _T]:
        """Replace values equal to the given value with null.

        Returns:
            The original values wherever the comparison is false.
        """
        return when(self.eq(expr)).otherwise(self)

    def max_horizontal[SA: Shape](
        self, *others: ExoExpr[SA, _T] | _T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]:
        return IntermediateExpr(pl.max_horizontal(self.expr, *map(_pl_expr, others)))

    def min_horizontal[SA: Shape](
        self, *others: ExoExpr[SA, _T] | _T
    ) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]:
        return IntermediateExpr(pl.min_horizontal(self.expr, *map(_pl_expr, others)))

    def repeat_by[SA: Shape](
        self, by: ExoExpr[SA, int] | int
    ) -> IntermediateExpr[Intersection[_S_contra, SA], _R_contra, builtins.list[_T]]:
        """Repeat each value the specified number of times.

        Returns:
            A list per row whose length is determined by `by`.
        """
        return IntermediateExpr(self.expr.repeat_by(_pl_expr(by)))

    @property
    def struct[M: Shape](
        self: Expr[_S_contra, _R_contra, StructMapping[M]],
    ) -> StructExprNamespace[_S_contra, _R_contra, M]:
        return StructExprNamespace(self)

    @property
    def str[S: Shape, R: Shape](
        self: Expr[S, R, builtins.str],
    ) -> StrExprNamespace[S, R, builtins.str]:
        return StrExprNamespace(self.cast(STRING))

    @property
    def dt[D: (datetime.datetime, datetime.date)](
        self: Expr[_S_contra, _R_contra, D],
    ) -> DtExprNamespace[_S_contra, _R_contra, D]:
        return DtExprNamespace(self)

    @property
    def list[A](
        self: Expr[_S_contra, _R_contra, builtins.list[A]],
    ) -> ListExprNamespace[_S_contra, _R_contra, A]:
        return ListExprNamespace(self)

    @overload
    def on[S: Shape, Q: Shape](self: ExoExpr[S | Q, Any]) -> JoinOn[S, Q, _T]: ...
    @overload
    def on[Q: Shape](self, other: ExoExpr[Q, _T]) -> JoinOn[_S_contra, Q, _T]: ...

    def on(self, other: ExoExpr[Never, _T] | None = None) -> JoinOn[_S_contra, Never, _T]:
        return JoinOn(self, other if other is not None else self)

    def all(
        self: Expr[_S_contra, _R_contra, bool], *, ignore_nulls: bool = True
    ) -> AggExpr[_S_contra, _R_contra, bool]:
        """Test whether every value in a group is true.

        Returns:
            A Boolean aggregation with null handling controlled by `ignore_nulls`.
        """
        return AggExpr(self.expr.all(ignore_nulls=ignore_nulls))

    def any(
        self: Expr[_S_contra, _R_contra, bool], *, ignore_nulls: bool = True
    ) -> AggExpr[_S_contra, _R_contra, bool]:
        """Test whether any value in a group is true.

        Returns:
            A Boolean aggregation with null handling controlled by `ignore_nulls`.
        """
        return AggExpr(self.expr.any(ignore_nulls=ignore_nulls))

    def approx_n_unique(self) -> MesoExpr[_S_contra, int]:
        """Estimate the number of distinct values.

        Returns:
            An aggregation containing the approximate count for each group.
        """
        return IntermediateExpr(self.expr.approx_n_unique())

    def arccos[N: (float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        """Compute the inverse cosine.

        Returns:
            Angles in radians.
        """
        return IntermediateExpr(self.expr.arccos())

    def arccosh[N: (float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        """Compute the inverse hyperbolic cosine.

        Returns:
            The elementwise inverse hyperbolic cosine.
        """
        return IntermediateExpr(self.expr.arccosh())

    def arctan[N: (float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        """Compute the inverse tangent.

        Returns:
            Angles in radians.
        """
        return IntermediateExpr(self.expr.arctan())

    def arctanh[N: (float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        """Compute the inverse hyperbolic tangent.

        Returns:
            The elementwise inverse hyperbolic tangent.
        """
        return IntermediateExpr(self.expr.arctanh())

    def arcsin[N: (float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        """Compute the inverse sine.

        Returns:
            Angles in radians.
        """
        return IntermediateExpr(self.expr.arcsin())

    def arcsinh[N: (float, Decimal)](
        self: Expr[_S_contra, _R_contra, N],
    ) -> Expr[_S_contra, _R_contra, N]:
        """Compute the inverse hyperbolic sine.

        Returns:
            The elementwise inverse hyperbolic sine.
        """
        return IntermediateExpr(self.expr.arcsinh())

    def arg_max(self) -> MesoAggExpr[_S_contra, int]:
        """Locate the maximum value.

        Returns:
            The index of the maximum in each group.
        """
        return AggExpr(self.expr.arg_max())

    def arg_min(self) -> MesoAggExpr[_S_contra, int]:
        """Locate the minimum value.

        Returns:
            The index of the minimum in each group.
        """
        return AggExpr(self.expr.arg_min())

    def arg_sort(self, *, descending: bool = False, nulls_last: bool = False) -> MesoExpr[_S_contra, int]:
        """Compute a permutation that sorts the column.

        Returns:
            Row indices in the requested order for use with `gather`.
        """
        return IntermediateExpr(self.expr.arg_sort(descending=descending, nulls_last=nulls_last))

    def arg_true(self: Expr[_S_contra, _R_contra, bool]) -> MesoExpr[_S_contra, int]:
        """Locate the rows where the condition holds.

        Returns:
            Indices of the true values.
        """
        return IntermediateExpr(self.expr.arg_true())

    def arg_unique(self) -> MesoExpr[_S_contra, int]:
        """Locate the first occurrence of each distinct value.

        Returns:
            An index for each unique value in the column.
        """
        return IntermediateExpr(self.expr.arg_unique())


# An expression that is local to a shape
# ruff: ignore[UP040]  # Keep the specialized Expr visible to runtime introspection.
EndoExpr: TypeAlias = Expr[_S_contra, _S_contra, _T]
# An expression where the output shape is irrelevant, useful for when an expression is being
# consumed rather than stored, i.e. in a filter
# ruff: ignore[UP040]  # Keep the specialized Expr visible to runtime introspection.
ExoExpr: TypeAlias = Expr[_S_contra, Never, _T]
# An expression which is intermediary and cannot be stored in a shape, it must be mapped to a new
# column, e.g. using `to`, to be stored
# ruff: ignore[UP040]  # Keep the specialized Expr visible to runtime introspection.
MesoExpr: TypeAlias = Expr[_S_contra, Never, _T]


@dataclasses.dataclass(frozen=True, eq=False)
class IntermediateExpr[S: Shape, R: Shape, T](Expr[S, R, T]):
    """Store the Polars expression produced by a transformation."""

    expr: pl.Expr = dataclasses.field()


@dataclasses.dataclass(frozen=True, eq=False, unsafe_hash=True)
class BoundDimension(Expr[_S_contra, _S_contra, _T]):
    """Associate a column name and value type with its owning shape."""

    shape: type[_S_contra]
    ty: Type[_T]
    name: str

    @property
    def expr(self) -> pl.Expr:
        return pl.col(self.name)

    def set(self, value: _T) -> Initializer[_S_contra, _T]:
        return Initializer(self, normalize_enum(value))

    def set_or_null(self, value: _T | None) -> Initializer[_S_contra, _T]:
        return Initializer(self, normalize_enum(value))

    def set_all(self, values: Iterable[_T]) -> ColumnInitializer[_S_contra, _T]:
        return ColumnInitializer(self, list(map(normalize_enum, values)))

    def set_or_null_all(self, values: Iterable[_T | None]) -> ColumnInitializer[_S_contra, _T]:
        return ColumnInitializer(self, list(map(normalize_enum, values)))

    def map(self, transform: Callable[[_T], _T | None]) -> EndoExpr[_S_contra, _T]:
        """Apply a Python function without changing the column type.

        Returns:
            An expression bound to the same dimension.
        """
        return IntermediateExpr(self.expr.map_elements(transform, return_dtype=self.ty.pl_ty))

    def null(self) -> Expr[Shape, _S_contra, _T]:
        null: MesoExpr[Shape, _T] = lit(None)
        return null.to(self)


@dataclasses.dataclass(frozen=True, eq=False)
class BoundSeries[S: Shape, T](Expr[Shape, S, T]):
    """A series bound to a name that can be inserted into shape `S`"""

    expr: pl.Expr


@dataclasses.dataclass(frozen=True, eq=False)
class Initializer(Expr[Shape, _S_contra, _T]):
    """Pair a dimension with a compatible value for `Entry.of`."""

    dimension: BoundDimension[_S_contra, _T]
    value: _T | None

    @property
    def expr(self) -> pl.Expr:
        return Expr.lit(self.value).to(self.dimension).expr


@dataclasses.dataclass(frozen=True)
# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class ColumnInitializer(Generic[_S_contra, _T]):
    """Used in dataframe constructors to initialize a dataframe column-wise"""

    dimension: BoundDimension[_S_contra, _T]
    value: list[_T | None]


@dataclasses.dataclass(frozen=True)
# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class When(Generic[_S_contra]):
    """Start a conditional expression with `cb.when` and supply the first branch with `then`.

    ```
    cb.when(some_condition).then(if_true).otherwise(if_false)
    ```
    """

    conditions: Collection[ExoExpr[_S_contra, bool]]

    @overload
    def then[SA: Shape, R: Shape, T](
        self, then: Expr[SA, R, T]
    ) -> PartialConditional[Intersection[_S_contra, SA], R, T]: ...
    @overload
    def then[T: Value](self, then: T) -> PartialConditional[_S_contra, Never, T]: ...

    def then[SA: Shape, R: Shape, T](
        self, then: Expr[SA, R, T] | T
    ) -> PartialConditional[Intersection[_S_contra, SA], R, T]:
        return PartialConditional(pl.when(c.expr for c in self.conditions).then(_expr_or_lit(then).expr))

    @overload
    def otherwise[SA: Shape, R: Shape, T](
        self, otherwise: Expr[SA, R, T]
    ) -> PartialConditional[Intersection[_S_contra, SA], R, T]: ...
    @overload
    def otherwise[T: Value](self, otherwise: T) -> PartialConditional[_S_contra, Never, T]: ...

    def otherwise[SA: Shape, R: Shape, T](
        self, otherwise: Expr[SA, R, T] | T
    ) -> PartialConditional[Intersection[_S_contra, SA], R, T]:
        return PartialConditional(pl.when((~all_horizontal(self.conditions)).expr).then(_expr_or_lit(otherwise).expr))


@dataclasses.dataclass(frozen=True, eq=False)
class PartialConditional(Expr[_S_contra, _R_contra, _T]):
    """Represent a conditional branch whose fallback is null until `otherwise` is called."""

    expr: polars.expr.whenthen.Then | polars.expr.whenthen.ChainedThen

    def when[SA: Shape](
        self, *conditions: ExoExpr[SA, bool]
    ) -> ChainedWhen[Intersection[_S_contra, SA], _R_contra, _T]:
        return ChainedWhen(self.expr.when(c.expr for c in conditions))

    @overload
    def otherwise[SA: Shape](self, otherwise: ExoExpr[SA, _T]) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def otherwise(self, otherwise: _T) -> Expr[_S_contra, _R_contra, _T]: ...

    def otherwise[SA: Shape](self, otherwise: ExoExpr[SA, _T] | _T) -> Expr[Intersection[_S_contra, SA], _R_contra, _T]:
        return IntermediateExpr(self.expr.otherwise(_pl_expr(otherwise)))


@dataclasses.dataclass(frozen=True)
# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class ChainedWhen(Generic[_S_contra, _R_contra, _T]):
    """Add a condition to an existing chain of branches."""

    expr: polars.expr.whenthen.ChainedWhen

    @overload
    def then[SA: Shape](
        self, then: ExoExpr[SA, _T]
    ) -> PartialConditional[Intersection[_S_contra, SA], _R_contra, _T]: ...
    @overload
    def then(self, then: _T) -> PartialConditional[_S_contra, _R_contra, _T]: ...

    def then[SA: Shape](
        self, then: ExoExpr[SA, _T] | _T
    ) -> PartialConditional[Intersection[_S_contra, SA], _R_contra, _T]:
        return PartialConditional(self.expr.then(_expr_or_lit(then).expr))


def when[S: Shape](*conditions: ExoExpr[S, bool]) -> When[S]:
    return When(conditions)


def any_horizontal[S: Shape, R: Shape](
    *conditions: Expr[S, R, bool] | Iterable[Expr[S, R, bool]],
) -> Expr[S, R, bool]:
    """Combine conditions across each row using logical OR.

    Returns:
        A Boolean expression that is true if any condition is true.
    """
    return IntermediateExpr(
        pl.any_horizontal(*(map(_pl_expr, c) if isinstance(c, Iterable) else _pl_expr(c) for c in conditions))
    )


def all_horizontal[S: Shape, R: Shape](
    *conditions: Expr[S, R, bool] | Iterable[Expr[S, R, bool]],
) -> Expr[S, R, bool]:
    """Combine conditions across each row using logical AND.

    Returns:
        A Boolean expression that is true if every condition is true.
    """
    return IntermediateExpr(
        pl.all_horizontal(*(map(_pl_expr, c) if isinstance(c, Iterable) else _pl_expr(c) for c in conditions))
    )


type Orderable = int | float | datetime.date | datetime.datetime | Decimal | str


def min_horizontal[S: Shape, R: Shape, T: Orderable](
    *exprs: Expr[S, R, T] | T | Iterable[Expr[S, R, T] | T],
) -> Expr[S, R, T]:
    """Compare values across each row.

    Returns:
        The smallest value per row. Use `Expr.min` to aggregate down a column.
    """
    return IntermediateExpr(
        pl.min_horizontal(*(map(_pl_expr, c) if isinstance(c, Iterable) else _pl_expr(c) for c in exprs))
    )


def max_horizontal[S: Shape, R: Shape, T: Orderable](
    *exprs: Expr[S, R, T] | T | Iterable[Expr[S, R, T] | T],
) -> Expr[S, R, T]:
    """Compare values across each row.

    Returns:
        The largest value per row. Use `Expr.max` to aggregate down a column.
    """
    return IntermediateExpr(
        pl.max_horizontal(*(map(_pl_expr, c) if isinstance(c, Iterable) else _pl_expr(c) for c in exprs))
    )


def length() -> MesoAggExpr[Shape, int]:
    """Count rows in a frame or window.

    Returns:
        An integer aggregation that includes rows with null values.
    """
    return AggExpr(pl.len())


def int_range[S: Shape, Q: Shape](
    value: ExoAggExpr[S, int] | ExoAggExpr[Intersection[S, Q], int] | int,
    end: ExoAggExpr[Q, int] | ExoAggExpr[Intersection[S, Q], int] | int | None = None,
    step: int = 1,
) -> MesoExpr[S, int]:
    """Generate integers with a fixed step and an exclusive upper bound.

    Returns:
        A sequence from zero to `value`, or from `value` to `end` when both are supplied.
    """
    return IntermediateExpr(pl.int_range(_pl_expr(value), _pl_expr_or_none(end), step))


def row_index() -> MesoExpr[Shape, int]:
    """Number the rows of a frame or window.

    Bind the index to a dimension when the destination shape already declares one.

    ```
    # Polars equivalent: frame.with_row_index("line_number")
    frame.with_columns(cb.row_index().to(Report.line_number))
    ```

    Returns:
        A zero-based integer expression.
    """
    return int_range(length())


RangeClosed = Literal["left", "right", "both", "none"]


def date_range[S: Shape](
    start: ExoExpr[S, datetime.date] | datetime.date,
    end: ExoExpr[S, datetime.date],
    interval: str | datetime.timedelta = "1d",
    closed: RangeClosed = "both",
) -> MesoExpr[S, datetime.date]:
    """Generate dates spaced by `interval`.

    Returns:
        A date sequence with endpoint inclusion controlled by `closed`.
    """
    return IntermediateExpr(pl.date_range(_pl_expr(start), _pl_expr(end), interval, closed=closed))


def datetime_range[S: Shape](
    start: ExoExpr[S, datetime.datetime] | datetime.datetime,
    end: ExoExpr[S, datetime.datetime] | datetime.date,
    interval: str | datetime.timedelta,
    closed: RangeClosed = "both",
) -> MesoExpr[S, datetime.date]:
    """Generate timestamps spaced by `interval`.

    Returns:
        A datetime sequence with endpoint inclusion controlled by `closed`.
    """
    return IntermediateExpr(pl.datetime_range(_pl_expr(start), _pl_expr(end), interval, closed=closed))


def date_ranges[S: Shape](
    start: ExoExpr[S, datetime.date] | datetime.date, end: ExoExpr[S, datetime.date]
) -> MesoExpr[S, list[datetime.date]]:
    """Generate a date range for each row.

    Returns:
        Lists of dates including both endpoints.
    """
    return IntermediateExpr(pl.date_ranges(_pl_expr(start), _pl_expr(end)))


def lit[T](value: T | None) -> Expr[Shape, Never, T]:
    """Wrap a literal for use in column expressions.

    Returns:
        A constant expression independent of the input shape.
    """
    return Expr.lit(value)


# ruff: ignore[ARG001]  # The type argument guides inference only. A null has no runtime value to inspect.
def null[T](ty: Typeable[T]) -> Expr[Shape, Never, T]:
    """Create a null literal with a static value type.

    Returns:
        A null expression that can be bound to a dimension of type `ty`.
    """
    return lit(None)


# ruff: ignore[UP040]  # Preserve runtime identity with Never.
NoShape: TypeAlias = Never


class Element[T](Shape):
    """Represent the current list element in a `list.eval` expression."""

    @classmethod
    def element(cls) -> EndoExpr[Element[T], T]:
        return IntermediateExpr(pl.element())


def element[T]() -> EndoExpr[Element[T], T]:
    # Define this separately so type inference for cb.element isn't assumed to be `Any`
    return Element[T].element()


class Suffixed[S: Shape](Shape):
    """Distinguish columns with the same name by appending a suffix.

    Call the suffixed shape with a dimension from the original shape.

    ```
    my_shape = cb.DataFrame(...)
    suffixed = my_shape.suffix()
    col_a = suffixed[suffixed.s(my_shape.s.a)]
    ```

    Use the renamed columns as intermediate values in a join.
    """

    shape: type[S]
    suffix: ClassVar[str]

    @classmethod
    def mapping_to(cls) -> dict[str, str]:
        return {s.name: f"{s.name}{cls.suffix}" for s in cls.shape.shape_meta().dimensions}

    def __new__[T](cls, dim: BoundDimension[S, T]) -> BoundDimension[Self, T]:
        return BoundDimension(cls, dim.ty, dim.name + cls.suffix)

    @classmethod
    def __call__[T](cls, dim: BoundDimension[S, T]) -> BoundDimension[Self, T]:
        return cls.__new__(cls, dim)

    @classmethod
    def shape_meta(cls) -> ShapeMeta[Self]:
        return SuffixedShapeMeta(cls) if cls.__bases__ == (Suffixed,) else super().shape_meta()


@dataclasses.dataclass(frozen=True)
class SuffixedShapeMeta[S: Suffixed[Any]](ShapeMeta[S]):
    """Similar to `ShapeMeta`, but handle renaming the dimensions with the suffix"""

    shape: type[S]

    @property
    def dimensions(self) -> Iterable[BoundDimension[S, Any]]:
        """Walk the renamed columns in schema order.

        Yields:
            Each dimension bound to the suffixed shape with its new column name.
        """
        for dimension in self.shape.shape.shape_meta().dimensions:
            yield dataclasses.replace(dimension, name=dimension.name + self.shape.suffix, shape=self.shape)


def suffix[S: Shape](shape: type[S], suffix: str | None = None) -> type[Suffixed[S]]:
    """Append a suffix to every column name in a shape.

    ```py
    suffixed = external_accounts.suffix(suff := cb.suffix(ExternalAccount))
    account_details = accounts.join(
        suffixed, Accounts.external_account_number.on(suff(ExternalAccount.number))
    ).transform(
        # The suffix distinguishes two columns that were both named "name".
        (Accounts.name + "-" + suff(ExternalAccount.name)).to(AccountMatchup.name)
    )
    ```

    To rename all columns on an existing frame, use
    [`DataFrame.suffix()`][colbound.frame.DataFrame.suffix] and
    [`LazyFrame.suffix()`][colbound.lazy.LazyFrame.suffix].

    <a id="colbound.expr.suffix--parameters"></a>

    Args:
        shape: Shape whose columns should be renamed.
        suffix: Text to append. By default the shape's qualified name is used.

    Returns:
        A shape that maps each original dimension to its renamed counterpart.
    """
    with_shape, with_suffix = shape, suffix

    class SuffixedShape(Suffixed[Shape]):
        shape = with_shape
        suffix = with_suffix or shape.__qualname__

    # The local subclass captures this call's shape through its class attribute.
    return cast(type[Suffixed[S]], SuffixedShape)


_P_invariant = TypeVar("_P_invariant", bound="Shape")


@final
@dataclasses.dataclass(frozen=True)
# ruff: ignore[UP046]  # Keep the input contravariant and projected shape invariant.
class Projection(Generic[_S_contra, _P_invariant]):
    """Select a narrower shape to build a struct or a group of join keys."""

    shape: type[_P_invariant]

    def struct(self) -> MesoExpr[_S_contra, StructMapping[_P_invariant]]:
        return IntermediateExpr(pl.struct(self.shape.shape_meta().datatypes.keys()))

    def dimensions(self) -> Iterator[BoundDimension[_S_contra, Any]]:
        # We know this cast is safe as the way to construct a projection with cb.projection means
        # that `_S_contra` must be a subtype of `_P_invariant`
        return cast(Iterator[BoundDimension[_S_contra, Any]], self.shape.shape_meta().dimensions)

    def on[Q: Shape](
        self, other: Projection[Q, _P_invariant]
    ) -> JoinOnGroup[_S_contra, Q] | JoinOnGroup[_S_contra, _S_contra]:
        return JoinOnGroup(
            tuple(d.on(other_d) for d, other_d in zip(self.dimensions(), other.dimensions(), strict=True))
        )


def projection[S: Shape](shape: type[S]) -> Projection[S, S]:
    """Select a set of dimensions from a wider shape.

    ```
    accounts = cb.DataFrame(Account, ...)
    details = cb.projection(EmailDetails).struct()
    external_email = accounts.with_columns(
        details.struct.map_rows_to(
            lambda row: row[EmailDetails.email] + "@" + row[EmailDetails.organization] + ".com",
            EmailDetails.email,
        )
    )
    ```

    Returns:
        A projection usable as a struct or a group of join keys.
    """
    return Projection(shape)


def arg_sort_by[S: Shape](
    *exprs: ExoExpr[S, Any],
    descending: bool | Sequence[bool] = False,
    nulls_last: bool = False,
    maintain_order: bool = False,
) -> MesoExpr[S, int]:
    return IntermediateExpr(
        pl.arg_sort_by(
            map(_pl_expr, exprs),
            descending=descending,
            nulls_last=nulls_last,
            maintain_order=maintain_order,
        )
    )


# ruff: ignore[PLR0913, PLR0917]  # Preserve the public positional order of the seven duration units.
def duration[S: Shape](
    weeks: int | ExoExpr[S, int] | None = None,
    days: int | ExoExpr[S, int] | None = None,
    minutes: int | ExoExpr[S, int] | None = None,
    seconds: int | ExoExpr[S, int] | None = None,
    milliseconds: int | ExoExpr[S, int] | None = None,
    microseconds: int | ExoExpr[S, int] | None = None,
    nanoseconds: int | ExoExpr[S, int] | None = None,
) -> Expr[S, Never, datetime.timedelta]:
    """Build a duration from literals or column expressions.

    ```
    weeks = cb.duration(weeks=AccountingPeriod.week_count)
    adjusted = Rate.date + cb.duration(days=Rate.adjustment_days, seconds=10)
    ```

    Returns:
        A duration expression combining the supplied time units.
    """
    return IntermediateExpr(
        pl.duration(
            weeks=_pl_expr_or_none(weeks),
            days=_pl_expr_or_none(days),
            minutes=_pl_expr_or_none(minutes),
            seconds=_pl_expr_or_none(seconds),
            milliseconds=_pl_expr_or_none(milliseconds),
            microseconds=_pl_expr_or_none(microseconds),
            nanoseconds=_pl_expr_or_none(nanoseconds),
        )
    )


# These overloads are to help `ty` resolve `S`, they shouldn't be necessary and should be removed
# once `ty` gets better at these generics that aren't specified in all arguments
@overload
def date[S: Shape](year: ExoExpr[S, int], month: int, day: int) -> Expr[S, Never, datetime.date]: ...
@overload
def date[S: Shape](year: int, month: ExoExpr[S, int], day: int) -> Expr[S, Never, datetime.date]: ...
@overload
def date[S: Shape](year: int, month: int, day: ExoExpr[S, int]) -> Expr[S, Never, datetime.date]: ...
@overload
def date[S: Shape](
    year: int | ExoExpr[S, int], month: int | ExoExpr[S, int], day: int | ExoExpr[S, int]
) -> Expr[S, Never, datetime.date]: ...


def date[S: Shape](
    year: int | ExoExpr[S, int], month: int | ExoExpr[S, int], day: int | ExoExpr[S, int]
) -> Expr[S, Never, datetime.date]:
    return IntermediateExpr(pl.date(_pl_expr(year), _pl_expr(month), _pl_expr(day)))


# Prefer the element type over inferring the expression itself as a literal.
@overload
def concat_list[S: Shape, A: Value](
    *exprs: ExoExpr[S, list[A]] | Sequence[A | ExoExpr[S, A]],
) -> MesoExpr[S, list[A]]: ...
@overload
def concat_list[S: Shape, A](
    *exprs: ExoExpr[S, list[A]] | Sequence[A | ExoExpr[S, A]],
) -> MesoExpr[S, list[A]]: ...


def concat_list[S: Shape, A](
    *exprs: ExoExpr[S, list[A]] | Sequence[A | ExoExpr[S, A]],
) -> MesoExpr[S, list[A]]:
    """Concatenate list expressions or construct lists of scalar values.

    Returns:
        A list expression in argument order.
    """
    return IntermediateExpr(
        pl.concat_list(*(_pl_expr(expr) if isinstance(expr, Expr) else [_pl_expr(e) for e in expr] for expr in exprs))
    )


def struct[S: Shape, M: Shape](*exprs: Expr[S, M, Any]) -> MesoExpr[S, StructMapping[M]]:
    """Combine expressions into a struct.

    ```
    cb.struct(Account.name.to(Login.account), cb.lit(0).to(Login.attempts))
    ```

    The above will create an expression that can be put into a column for
    `cb.dimension(cb.struct_of(Login))`, or mapped with `.struct.map_rows_to(..., to)

    Returns:
        A struct expression with fields described by the output shape.
    """
    return IntermediateExpr(pl.struct(map(_pl_expr, exprs)))


@final
@dataclasses.dataclass
# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class JoinOn(Generic[_S_contra, _R_contra, _T]):
    """Represents a requirement for `left` and `right` to be equal for two rows to join"""

    left: ExoExpr[_S_contra, _T]
    right: ExoExpr[_R_contra, _T]


@final
@dataclasses.dataclass
# ruff: ignore[UP046]  # Keep input shapes explicitly contravariant.
class JoinOnGroup(Generic[_S_contra, _R_contra]):
    """Require equality across multiple pairs of join keys."""

    join_ons: Collection[JoinOn[_S_contra, _R_contra, Any]]
