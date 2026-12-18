from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Concatenate,
    Generic,
    Literal,
    LiteralString,
    Self,
    TypeAlias,
    TypedDict,
    TypeVar,
    Unpack,
    assert_never,
    cast,
    overload,
)
lazy from pathlib import Path

import polars as pl

from colbound.expr import (
    AggExpr,
    Alias,
    AliasShape,
    BoundDimension,
    ColumnInitializer,
    EndoAggExpr,
    EndoExpr,
    ExoAggExpr,
    ExoExpr,
    Explosion,
    Expr,
    JoinOn,
    JoinOnGroup,
    Projection,
    Shape,
    Suffixed,
)
from colbound.row import Row
from colbound.series import Series
lazy from colbound.lazy import LazyFrame

if TYPE_CHECKING:
    from ty_extensions import Intersection


type CsvQuoteStyle = Literal["necessary", "always", "non_numeric", "never"]
type JoinTogetherType = Literal["inner", "left", "right", "full", "cross"]
# ruff: ignore[UP040]  # LazyFrame.join reads the literals directly with get_args.
JoinAgainstType: TypeAlias = Literal["semi", "anti"]
type JoinType = JoinTogetherType | JoinAgainstType
type JoinOnable[S: Shape, Q: Shape] = (
    ExoExpr[S | Q, Any] | JoinOn[S, Q, Any] | JoinOnGroup[S, Q] | Projection[S | Q, Any]
)


class JoinOptions(TypedDict, total=False):
    nulls_equal: bool
    maintain_order: Literal["none", "left", "right", "left_right", "right_left"] | None
    validate: Literal["m:m", "m:1", "1:m", "1:1"]


_S_co = TypeVar("_S_co", bound=Shape, covariant=True)


type _FrameData[S: Shape] = (
    Iterable[Mapping[str, Any]]
    | Iterable[tuple[object, ...]]
    | Iterable[ColumnInitializer[S, Any]]
    | Mapping[BoundDimension[S, Any], Iterable[object]]
)


def _prepare_frame_data[S: Shape](
    values: _FrameData[S] | None,
) -> Iterable[object] | None:
    """Prepare row or column inputs for the Polars constructors.

    Returns:
        A mapping, a row iterable, or `None` for an empty frame.
    """
    if values is None:
        return None
    if isinstance(values, Mapping):
        return {k.name if isinstance(k, BoundDimension) else k: vs for k, vs in values.items()}
    if not isinstance(values, Iterable):
        assert_never(values)

    iterator = iter(values)
    first = next(iterator, None)
    if first is None:
        return None

    # Restore the item consumed for dispatch, even when values is a one-shot iterator.
    items = chain((first,), iterator)
    if isinstance(first, ColumnInitializer):
        columns = cast(Iterable[ColumnInitializer[S, Any]], items)
        return {column.dimension.name: column.value for column in columns}
    if isinstance(first, Mapping) and type(first) is not dict:
        rows = cast(Iterable[Mapping[str, Any]], items)
        return (dict(row) for row in rows)
    # Polars uses the original sequence to infer orientation.
    return values if isinstance(values, Collection) and values is not iterator else items


@dataclasses.dataclass(init=False, eq=False, frozen=True)
# ruff: ignore[UP046]  # Declare shape covariance explicitly for frames with more columns.
class DataFrame(Generic[_S_co]):
    """Shape-bound dataframe whose operations are type checked"""

    shape: type[_S_co]
    dataframe: pl.DataFrame

    @overload
    def __init__(
        self,
        of: type[_S_co],
        /,
        values: _FrameData[_S_co] | pl.DataFrame | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self, of: type[_S_co], /, values: Iterable[tuple[object, ...]], *, orient: Literal["row", "col"] = ...
    ) -> None: ...

    def __init__(
        self,
        shape: type[_S_co],
        /,
        values: _FrameData[_S_co] | pl.DataFrame | None = None,
        *,
        orient: Literal["row", "col"] | None = None,
    ) -> None:
        if isinstance(values, pl.DataFrame):
            df = enforce_shape(shape, values)
        else:
            df = pl.DataFrame(_prepare_frame_data(values), schema=shape.shape_meta().schema, orient=orient)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dataframe", df)

    @property
    def s(self) -> _S_co:
        """Access the columns of this frame through its shape.

        ```py
        purchases.filter(purchases.s.price > 10) == purchases.filter(Purchase.price > 10)
        ```

        This is particularly useful when the shape has been constructed implicitly rather than is
        explicitly defined:

        ```py
        info = purchases.join(customers, Purchase.customer.on(Customer.name))
        info.filter(info.s.age > 20)  # `.s` here refers to `Purchase & Customer`

        suffixed = customer.suffix()
        suffixed.filter(suffixed.s(Customer.name) == "Samwise")  # `.s` is `Suffixed[Customer]`
        ```
        """
        # As `Shape`s only have class-level operations, pretending this is an instance is equivalent
        # enough for direct usage of attributes (dimensions and `shape_meta`). To see the shape as a
        # shape-type, use `.shape`. This works around ty's limitation of resolving `Unknown` for
        # `type[S & Q]` (ty's fine with `type[S] & type[Q]`), by lowering to the instance level
        return cast(_S_co, self.shape)

    def __getitem__[T](self, s: ExoExpr[_S_co, T] | ExoAggExpr[_S_co, T]) -> Series[T]:
        """Evaluate a column or expression against the frame.

        Returns:
            A series whose value type follows the expression.
        """
        if not isinstance(s, BoundDimension):
            return Series[T](self.dataframe.select(s.expr).to_series())
        return Series[T](self.dataframe[s.name])

    def get_column[T](self, s: BoundDimension[_S_co, T]) -> Series[T]:
        return self[s]

    def head(self, n: int = 5) -> DataFrame[_S_co]:
        """Take the first `n` rows.

        Returns:
            A frame containing the leading rows in their original order.
        """
        return DataFrame(self.shape, self.dataframe.head(n))

    def tail(self, n: int = 5) -> DataFrame[_S_co]:
        """Take the last `n` rows.

        Returns:
            A frame containing the trailing rows in their original order.
        """
        return DataFrame(self.shape, self.dataframe.tail(n))

    def bottom_k(
        self,
        k: int,
        *,
        by: ExoExpr[_S_co, Any] | Collection[ExoExpr[_S_co, Any]],
        reverse: bool = False,
    ) -> DataFrame[_S_co]:
        """Select the rows with the smallest keys.

        Returns:
            A frame of up to `k` rows chosen by the ordering expressions.
        """
        exprs = by.expr if isinstance(by, Expr) else [e.expr for e in by]
        return DataFrame(self.shape, self.dataframe.bottom_k(k, by=exprs, reverse=reverse))

    def top_k(
        self,
        k: int,
        *,
        by: ExoExpr[_S_co, Any] | Collection[ExoExpr[_S_co, Any]],
        reverse: bool = False,
    ) -> DataFrame[_S_co]:
        """Select the rows with the largest keys.

        Returns:
            A frame of up to `k` rows chosen by the ordering expressions.
        """
        exprs = by.expr if isinstance(by, Expr) else [e.expr for e in by]
        return DataFrame(self.shape, self.dataframe.top_k(k, by=exprs, reverse=reverse))

    def slice(self, offset: int, length: int | None = None) -> DataFrame[_S_co]:
        return DataFrame(self.shape, self.dataframe.slice(offset, length))

    def lazy(self) -> LazyFrame[_S_co]:
        return LazyFrame(self.shape, self.dataframe.lazy())

    # ruff: ignore[ARG002, FBT001, FBT002]  # Keep the positional streaming flag for lazy API parity on materialized frames.
    def collect(self, streaming: bool = False) -> DataFrame[_S_co]:
        return self

    def filter(self, *condition: ExoExpr[_S_co, bool]) -> DataFrame[_S_co]:
        """Keep rows that satisfy every condition.

        Returns:
            A frame with the same columns and only the matching rows.
        """
        return DataFrame(self.shape, self.dataframe.filter(*(c.expr for c in condition)))

    @overload
    def with_columns(self, *columns: EndoExpr[_S_co, Any]) -> DataFrame[_S_co]: ...
    @overload
    def with_columns[A: LiteralString, AT](
        self, alias: Alias[_S_co, A, AT], /, *columns: EndoExpr[_S_co, Any] | Alias[_S_co, A, AT]
    ) -> DataFrame[Intersection[_S_co, AliasShape[A, AT]]]: ...
    @overload
    def with_columns[A: LiteralString, B: LiteralString, AT, BT](
        self,
        alias: Alias[_S_co, A, AT],
        alias2: Alias[_S_co, B, BT],
        /,
        *columns: EndoExpr[_S_co, Any],
    ) -> DataFrame[Intersection[_S_co, AliasShape[A, AT], AliasShape[B, BT]]]: ...
    @overload
    def with_columns[A: LiteralString, B: LiteralString, C: LiteralString, AT, BT, CT](
        self,
        alias: Alias[_S_co, A, AT],
        alias2: Alias[_S_co, B, BT],
        alias3: Alias[_S_co, C, CT],
        /,
        *columns: EndoExpr[_S_co, Any],
    ) -> DataFrame[Intersection[_S_co, AliasShape[A, AT], AliasShape[B, BT], AliasShape[C, CT]]]: ...

    def with_columns(self, *columns: EndoExpr[_S_co, Any] | Alias[_S_co, Any, Any]) -> DataFrame[_S_co]:
        """Update columns or add named expressions to the frame.

        ```py
        customers.with_columns(
            customers.s.age + 1,  # Add one to their age
            customers.s.name.fill_null(customers.s.phone),  # Use their phone number as a backup name
        )
        ```

        To project the result onto a different shape, use [`transform`][colbound.frame.DataFrame.transform] instead

        Returns:
            A frame whose shape includes the new aliases and retains the original columns.
        """
        # ruff: ignore[SLF001]  # Share the lazy implementation without forwarding a sequence to the variadic overloads.
        return self.lazy()._with_columns(columns).collect()

    def transform[SNew: Shape](self, shape: type[SNew], *transforms: Expr[_S_co, SNew, Any]) -> DataFrame[SNew]:
        """Map columns into a new shape.

        ```py
        # Transform also acts like a select, picking all `Person` columns from a `Customer`
        customers.transform(Person)
        # You can map any Customer column to any Person column in the meantime
        customers.transform(Person, customers.s.name.str.strip_chars(), customers.s.age + 1)
        # Don't use transform when staying within the same shape, just use with_columns
        customers.with_columns(customers.s.name.str.strip_chars(), customers.s.age + 1)
        ```

        - Any columns with the same name in both the current and new shapes without an expression
          mapping to them will be preserved
        - Any columns in the new shape not in the original shape, and not mapped to, will throw a
          runtime error
        - Any columns in the current shape not in the new shape will be dropped

        See [with_columns][colbound.frame.DataFrame.with_columns] when not changing between shapes

        Returns:
            A frame containing the output shape's columns in declaration order.
        """
        return self.lazy().transform(shape, *transforms).collect()

    def agg(self, *agg: EndoAggExpr[_S_co, Any]) -> DataFrame[_S_co]:
        """Aggregate rows using all untouched columns as grouping keys.

        Returns:
            One row per group with the original shape. Use `transform` first to drop columns.
        """
        return self.lazy().agg(*agg).collect()

    def group_by[S: Shape](self: DataFrame[S], *keys: EndoExpr[S, Any]) -> GroupBy[S, S]:
        """Group rows by the supplied expressions.

        Returns:
            A grouping on which `agg` can compute results for each key.
        """
        return GroupBy(self.shape, self.dataframe.group_by(*(k.expr for k in keys)))

    def agg_transform[Q: Shape](
        self, shape: type[Q], *agg: AggExpr[_S_co, Q, Any] | Expr[_S_co, Q, Any]
    ) -> DataFrame[Q]:
        """Aggregate into a new shape, grouping by the unaggregated columns.

        Returns:
            A frame whose output dimensions can differ in type from the inputs.

        Raises:
            AssertionError: A column is both a grouping key and an aggregation target.
        """
        return self.lazy().agg_transform(shape, *agg).collect()

    def group_by_transform[Q: Shape](self, shape: type[Q], *keys: Expr[_S_co, Q, Any]) -> GroupBy[_S_co, Q]:
        """Choose grouping keys and an output shape.

        Returns:
            A grouping whose `agg` method produces the requested shape.
        """
        return GroupBy(shape, self.dataframe.group_by(*(k.expr for k in keys)))

    def explode(self, *explosions: Explosion[_S_co, _S_co, Any]) -> DataFrame[_S_co]:
        """Expand list columns into rows.

        ```
        accounts.explode(Account.link_name.implode().over(Account.type).list.explode_to(Account.link_name))
        ```

        The above will create a new row for every linked name from any account for the same type

        Returns:
            A frame containing one row per element with the other columns repeated.
        """
        return self.lazy().explode(*explosions).collect()

    def explode_transform[Q: Shape](
        self, shape: type[Q], *explosions: Explosion[_S_co, Q, Any] | Expr[_S_co, Q, Any]
    ) -> DataFrame[Q]:
        """Expand list columns while mapping to a different shape.

        Returns:
            A frame with each element bound to its destination dimension.
        """
        return self.lazy().explode_transform(shape, *explosions).collect()

    def vstack(self, other: Self) -> DataFrame[_S_co]:
        # We know these share the same shape, but we don't know the order of the columns matches.
        # We select the columns to reorder them to match in the vstack
        return DataFrame(self.shape, self.dataframe.vstack(other.dataframe.select(self.dataframe.columns)))

    @staticmethod
    def concat[S: Shape](shape: type[S], frames: Iterable[DataFrame[S]]) -> DataFrame[S]:
        return LazyFrame.concat(shape, (frame.lazy() for frame in frames)).collect()

    def rechunk(self) -> DataFrame[_S_co]:
        return DataFrame(self.shape, self.dataframe.rechunk())

    def unique(
        self,
        *exprs: BoundDimension[_S_co, Any],
        keep: Literal["first", "last", "none", "any"] = "any",
        maintain_order: bool = False,
    ) -> DataFrame[_S_co]:
        return self.lazy().unique(*exprs, keep=keep, maintain_order=maintain_order).collect()

    def sort(
        self,
        *exprs: ExoExpr[_S_co, Any],
        descending: tuple[bool, ...] | bool = False,
        nulls_last: tuple[bool, ...] | bool = False,
        maintain_order: bool = False,
    ) -> DataFrame[_S_co]:
        return (
            self.lazy()
            .sort(*exprs, descending=descending, nulls_last=nulls_last, maintain_order=maintain_order)
            .collect()
        )

    def reverse(self) -> DataFrame[_S_co]:
        """Reverse the row order.

        Returns:
            The same columns with the last row first.
        """
        return DataFrame(self.shape, self.dataframe.reverse())

    def iter_raw(self) -> Iterator[tuple[Any, ...]]:
        """Iterate over rows in column order.

        Returns:
            An iterator of tuples. Use `iter_rows` for typed column access.
        """
        return self.dataframe.iter_rows(named=False)

    def iter_dicts(self) -> Iterator[dict[str, Any]]:
        """Iterate over rows by column name.

        Returns:
            An iterator of dictionaries, one per row.
        """
        return self.dataframe.iter_rows(named=True)

    def to_dicts(self) -> list[dict[str, Any]]:
        """Materialize the frame as Python dictionaries.

        Returns:
            A list of rows keyed by column name.
        """
        return self.dataframe.to_dicts()

    def iter_rows[S: Shape](self: DataFrame[S]) -> Iterator[Row[S]]:
        """Iterate over rows with typed column access.

        Returns:
            An iterator of `Row` objects that accept dimensions such as `row[Person.age]`.
        """
        return map(Row, self.dataframe.iter_rows(named=True))

    def is_empty(self) -> bool:
        return self.dataframe.is_empty()

    def __len__(self) -> int:
        """Count the rows in the frame.

        Returns:
            The number of rows, including rows containing nulls.
        """
        return len(self.dataframe)

    def equals(self, other: Self) -> bool:
        return self.dataframe.equals(other.dataframe)

    def suffix[S: Shape](self: DataFrame[S], suffixed: type[Suffixed[S]] | None = None) -> DataFrame[Suffixed[S]]:
        """Rename all columns to avoid collisions in a join.

        ```py
        suffixed = customer.suffix()  # type: cb.DataFrame[Suffixed[Customer]]
        ```

        Pass an original dimension to the suffixed shape to look up its renamed column.

        ```py
        suffixed[suffixed.s(Customer.name)].to_list()
        ```

        For example, a self-join can compare phone numbers for customers with the same name.

        ```py
        other_customers = customers.suffix()
        customers_with_the_same_name = customers.join(
            other_customers,
            customers.s.name.on(other_customers.s(Customer.name)),
        ).filter(customers.s.phone != other_customers.s(Customer.phone))
        ```

        See [`expr.suffix`][colbound.expr.suffix] to choose a custom suffix.

        Returns:
            A frame with a suffixed shape that maps original dimensions to their renamed counterparts.
        """
        return self.lazy().suffix(suffixed).collect()

    @overload
    def glimpse(self, *, return_type: Literal["string"]) -> str: ...
    @overload
    def glimpse(self, *, return_type: Literal["frame"]) -> pl.DataFrame: ...
    @overload
    def glimpse(self, *, return_type: None = None) -> None: ...

    def glimpse(self, *, return_type: Literal["string", "frame"] | None = None) -> str | pl.DataFrame | None:
        """Preview column types and sample values.

        Returns:
            A string or Polars frame if requested, otherwise `None` after printing the preview.
        """
        return self.dataframe.glimpse(return_type=return_type)

    def pipe[**P, T](self, function: Callable[Concatenate[Self, P], T], *args: P.args, **kwargs: P.kwargs) -> T:
        return function(self, *args, **kwargs)

    @staticmethod
    def read_csv[S: Shape](
        shape: type[S],
        source: IO[str] | str | bytes | Path | IO[bytes],
        mappings: Mapping[BoundDimension[S, Any], str] | None = None,
        *,
        has_header: bool = True,
        skip_rows: int = 0,
    ) -> DataFrame[S]:
        if not has_header:
            return DataFrame(
                shape,
                pl.read_csv(
                    source,
                    schema=shape.shape_meta().schema,
                    has_header=False,
                    ignore_errors=True,
                    truncate_ragged_lines=True,
                    try_parse_dates=True,
                    skip_rows=skip_rows,
                    infer_schema=False,
                ),
            )
        if mappings is None:
            # The default is to match up the columns from the file with the dimensions from the
            # shape alphanumerically case-insenstively
            headers_only = pl.read_csv(source, infer_schema_length=0, skip_rows=skip_rows, n_rows=0)
            columns = {re.sub(r"[\W_]", "", h).lower(): h for h in headers_only.columns}
            mappings = {d: columns[re.sub(r"[\W_]", "", d.name).lower()] for d in shape.shape_meta().dimensions}

        return DataFrame(
            shape,
            pl.read_csv(
                source,
                columns=list(mappings.values()),
                schema_overrides={mappings[d]: d.ty.pl_ty for d in shape.shape_meta().dimensions},
                has_header=True,
                ignore_errors=True,
                truncate_ragged_lines=True,
                try_parse_dates=True,
                skip_rows=skip_rows,
                infer_schema=False,
            ).rename({mappings[d]: d.name for d in shape.shape_meta().dimensions}),
        )

    @overload
    def write_csv(
        self,
        sink: None = None,
        mappings: Mapping[BoundDimension[_S_co, Any], str] | Sequence[BoundDimension[_S_co, Any]] | None = None,
        *,
        include_header: bool = True,
        null_marker: str | None = None,
        quote_style: CsvQuoteStyle | None = None,
        float_scientific: bool | None = None,
        float_precision: int | None = None,
        line_terminator: str = "\n",
    ) -> str: ...
    @overload
    def write_csv(
        self,
        sink: IO[str] | str | Path | IO[bytes],
        mappings: Mapping[BoundDimension[_S_co, Any], str] | Sequence[BoundDimension[_S_co, Any]] | None = None,
        *,
        include_header: bool = True,
        null_marker: str | None = None,
        quote_style: CsvQuoteStyle | None = None,
        float_scientific: bool | None = None,
        float_precision: int | None = None,
        line_terminator: str = "\n",
    ) -> None: ...

    # ruff: ignore[PLR0913]  # Expose independent CSV options as named arguments compatible with Polars.
    def write_csv(
        self,
        sink: IO[str] | str | Path | IO[bytes] | None = None,
        mappings: Mapping[BoundDimension[_S_co, Any], str] | Sequence[BoundDimension[_S_co, Any]] | None = None,
        *,
        include_header: bool = True,
        null_marker: str | None = None,
        quote_style: CsvQuoteStyle | None = None,
        float_scientific: bool | None = None,
        float_precision: int | None = None,
        line_terminator: str = "\n",
    ) -> str | None:
        """Write the frame as CSV using the shape's column names by default.

        Use `mappings` to select and rename columns, for example:

        ```py
        {Account.name: "Account Name", Account.broker: "Broker"}
        ```

        A sequence of dimensions selects columns in the given order.

        Returns:
            CSV text when `sink` is omitted, otherwise `None`.
        """
        dataframe = self.dataframe
        if isinstance(mappings, Sequence):
            dataframe = dataframe.select(c.name for c in mappings)
        elif isinstance(mappings, Mapping):
            dataframe = (
                dataframe.lazy()
                .rename({d.name: h for d, h in mappings.items()})
                .select(mappings.values())
                .collect(background=False)
            )

        return dataframe.write_csv(
            sink,
            include_header=include_header,
            null_value=null_marker,
            quote_style=quote_style,
            float_scientific=float_scientific,
            float_precision=float_precision,
            line_terminator=line_terminator,
        )

    # ruff: ignore[PLR0913]  # Expose independent CSV options as named arguments compatible with Polars.
    def write_csv_of(
        self,
        sink: IO[str] | str | Path | IO[bytes],
        *exprs: ExoExpr[_S_co, Any],
        include_header: bool = True,
        null_marker: str | None = None,
        quote_style: CsvQuoteStyle | None = None,
        float_scientific: bool | None = None,
        float_precision: int | None = None,
        line_terminator: str = "\n",
    ) -> None:
        """Write selected expressions to CSV without declaring an intermediate shape.

        The columns will be named based on the source shape unless renamed, use `to_out("...")` to
        rename the columns to an arbitrary value:

        ```
        df.write_csv_of(
            output_path,
            Account.balance.round(5).to_out("balance"),
            Account.closed.dt.strftime("%d/%m/%Y").to_out("Closed On"),
            Account.code,  # column will just be "code"
        )
        ```
        """
        dataframe = self.dataframe.select(e.expr for e in exprs)

        dataframe.write_csv(
            sink,
            include_header=include_header,
            null_value=null_marker,
            quote_style=quote_style,
            float_scientific=float_scientific,
            float_precision=float_precision,
            line_terminator=line_terminator,
        )

    def join_asof[Q: Shape](
        self,
        right: DataFrame[Q],
        on: ExoExpr[_S_co | Q, Any] | JoinOn[_S_co, Q, Any],
        strategy: Literal["backward", "forward", "nearest"] = "backward",
    ) -> DataFrame[Intersection[_S_co, Q]]:
        """Match each left row to a right row by ordered key.

        <a id="colbound.frame.DataFrame.join_asof--parameters"></a>

        Args:
            right: Frame to search for a matching row.
            on: A shared key or an explicit pair of keys created with `on`.
            strategy: Search backward, forward or in both directions for the nearest key.

        Returns:
            A frame containing the left rows and the matching right columns.
        """
        joined = self.dataframe.join_asof(
            right.dataframe,
            left_on=(on.left if isinstance(on, JoinOn) else on).expr,
            right_on=(on.right if isinstance(on, JoinOn) else on).expr,
            strategy=strategy,
        )
        return DataFrame["Intersection[_S_co, Q]"](self.shape & right.shape, joined)

    @overload
    def join[Q: Shape](
        self,
        right: DataFrame[Q],
        *on: JoinOnable[_S_co, Q],
        how: JoinTogetherType = "inner",
        **options: Unpack[JoinOptions],
    ) -> DataFrame[Intersection[_S_co, Q]]: ...
    @overload
    def join[Q: Shape](
        self,
        right: DataFrame[Q],
        *on: JoinOnable[_S_co, Q],
        how: JoinAgainstType,
        **options: Unpack[JoinOptions],
    ) -> DataFrame[_S_co]: ...

    def join[Q: Shape](
        self,
        right: DataFrame[Q],
        *on: JoinOnable[_S_co, Q],
        how: JoinType | Literal["anti"] = "inner",
        **options: Unpack[JoinOptions],
    ) -> DataFrame[Intersection[_S_co, Q]] | DataFrame[_S_co]:
        """Join this frame with another frame.

        ```py
        customers.join(
            purchases,
            customers.s.name.on(purchases.s.customer),
            customers.s.phone.on(purchases.s.billing_phone),
        )  # resultant frame of type Customer & Purchase
        ```

        If there are conflicting columns, Polars will not be able to distinguish the results.
        Explicitly distinguish two shapes with `df.suffix()`, particularly important for self-joins:

        ```py
        other_customers = customers.suffix()
        customers_with_the_same_name = customers.join(
            other_customers,
            customers.s.name.on(other_customers.s(Customer.name)),
        ).filter(customers.s.phone != other_customers.s(Customer.phone))
        ```

        [see `DataFrame.suffix`][colbound.frame.DataFrame.suffix]

        <a id="colbound.frame.DataFrame.join--parameters"></a>

        Args:
            right: Frame to join to this one.
            *on: Shared dimensions, projections or explicit pairs of join keys.
            how: Join strategy, such as `"inner"`, `"left"` or `"semi"`.
            **options: Additional options passed to the Polars join.

        Returns:
            The left shape for semi and anti joins, or the combined shape for other joins.
        """
        return self.lazy().join(right.lazy(), *on, how=how, **options).collect()

    def sum(self) -> DataFrame[_S_co]:
        """Sum each numeric column.

        Returns:
            A frame of column totals with nulls for unsupported types.
        """
        return DataFrame(self.shape, self.dataframe.sum())

    def mean(self) -> DataFrame[_S_co]:
        """Compute the arithmetic mean of each numeric column.

        Returns:
            A frame of column means with nulls for unsupported types.
        """
        return DataFrame(self.shape, self.dataframe.mean())

    def median(self) -> DataFrame[_S_co]:
        """Find the median of each numeric column.

        Returns:
            A frame of column medians with nulls for unsupported types.
        """
        return DataFrame(self.shape, self.dataframe.median())

    def max(self) -> DataFrame[_S_co]:
        """Find the maximum in each column.

        Returns:
            A frame containing each column's largest value.
        """
        return DataFrame(self.shape, self.dataframe.max())

    def min(self) -> DataFrame[_S_co]:
        """Find the minimum in each column.

        Returns:
            A frame containing each column's smallest value.
        """
        return DataFrame(self.shape, self.dataframe.min())

    def var(self) -> DataFrame[_S_co]:
        """Compute the variance of each numeric column.

        Returns:
            A frame of column variances with nulls for unsupported types.
        """
        return DataFrame(self.shape, self.dataframe.var())

    def quantile(
        self,
        quantile: float,
        interpolation: Literal["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"] = "nearest",
    ) -> DataFrame[_S_co]:
        """Compute a quantile for each column.

        Returns:
            A frame of quantiles using `interpolation` between observed values.
        """
        return DataFrame(self.shape, self.dataframe.quantile(quantile, interpolation=interpolation))

    def shift(self, n: int) -> DataFrame[_S_co]:
        """Move rows forward by `n` positions, or backward for negative `n`.

        Returns:
            A frame of the original length with nulls in the vacated positions.
        """
        return DataFrame(self.shape, self.dataframe.shift(n))

    def gather(self, indices: Series[int] | Sequence[int], *, null_on_oob: bool = False) -> DataFrame[_S_co]:
        """Select rows by index.

        Returns:
            A frame in the order of the supplied indices, including repeated indices.
        """
        ix = indices.data if isinstance(indices, Series) else indices
        return DataFrame(self.shape, self.dataframe.gather(ix, null_on_oob=null_on_oob))

    def gather_every(self, n: int, offset: int = 0) -> DataFrame[_S_co]:
        """Select every `n`th row starting at `offset`.

        Returns:
            A frame of evenly spaced rows.
        """
        return DataFrame(self.shape, self.dataframe.gather_every(n, offset))

    def interpolate(self) -> DataFrame[_S_co]:
        """Interpolate missing numeric values.

        Returns:
            A frame with gaps filled between known values.
        """
        return DataFrame(self.shape, self.dataframe.interpolate())

    def limit(self, n: int = 5) -> DataFrame[_S_co]:
        """Restrict the number of rows.

        Returns:
            A frame containing the requested leading rows.
        """
        return self.head(n)

    @overload
    def with_row_index(
        self, /, offset: int = ...
    ) -> DataFrame[Intersection[_S_co, AliasShape[Literal["index"], int]]]: ...
    @overload
    def with_row_index[A: LiteralString](
        self, name: A, offset: int = ...
    ) -> DataFrame[Intersection[_S_co, AliasShape[A, int]]]: ...

    def with_row_index(
        self, name: LiteralString = "index", offset: int = 0
    ) -> DataFrame[Intersection[_S_co, AliasShape[LiteralString, int]]]:
        return self.lazy().with_row_index(name, offset).collect()


@overload
def enforce_shape[S: Shape](shape: type[S], dataframe: pl.DataFrame) -> pl.DataFrame: ...
@overload
def enforce_shape[S: Shape](shape: type[S], dataframe: pl.LazyFrame) -> pl.LazyFrame: ...


def enforce_shape[S: Shape](shape: type[S], dataframe: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Select and strictly cast the columns declared by `shape`.

    Returns:
        A Polars frame with the requested schema and the original execution mode.
    """
    return dataframe.select(pl.col(d).cast(t, strict=True) for d, t in shape.shape_meta().datatypes.items())


@dataclasses.dataclass
class GroupBy[S: Shape, Q: Shape]:
    shape: type[Q]
    group_by: pl.dataframe.frame.GroupBy

    def agg(self, *agg: AggExpr[S, Q, Any]) -> DataFrame[Q]:
        """Apply aggregations to each group.

        Returns:
            A frame with the grouping keys and aggregated values.
        """
        return DataFrame(self.shape, self.group_by.agg(*(e.expr for e in agg)))
