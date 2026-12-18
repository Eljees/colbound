from __future__ import annotations

import dataclasses
import re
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
    TypeVar,
    Unpack,
    cast,
    get_args,
    overload,
)
lazy from pathlib import Path

import polars as pl
import polars.lazyframe.group_by

from colbound.expr import (
    AggExpr,
    Alias,
    AliasShape,
    BoundDimension,
    EndoAggExpr,
    EndoExpr,
    ExoExpr,
    Explosion,
    Expr,
    JoinOn,
    JoinOnGroup,
    Projection,
    Shape,
    Suffixed,
    suffix,
)
from colbound.frame import (
    DataFrame,
    JoinAgainstType,
    JoinOnable,
    JoinOptions,
    JoinTogetherType,
    JoinType,
    _FrameData,
    _prepare_frame_data,
    enforce_shape,
)
from colbound.series import LazySeries
from colbound.types import list_of

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from ty_extensions import Intersection


_S_co = TypeVar("_S_co", bound=Shape, covariant=True)


@dataclasses.dataclass(init=False, eq=False, frozen=True)
# ruff: ignore[UP046]  # Declare shape covariance explicitly for frames with more columns.
class LazyFrame(Generic[_S_co]):
    """Shape-bound dataframe whose operations are type checked"""

    shape: type[_S_co]
    dataframe: pl.LazyFrame

    @overload
    def __init__(
        self,
        of: type[_S_co],
        /,
        values: _FrameData[_S_co] | pl.LazyFrame | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self, of: type[_S_co], /, values: Iterable[tuple[object, ...]], *, orient: Literal["row", "col"] = ...
    ) -> None: ...

    def __init__(
        self,
        shape: type[_S_co],
        /,
        values: _FrameData[_S_co] | pl.LazyFrame | None = None,
        *,
        orient: Literal["row", "col"] | None = None,
    ) -> None:
        if isinstance(values, pl.LazyFrame):
            df = enforce_shape(shape, values)
        else:
            df = pl.LazyFrame(_prepare_frame_data(values), schema=shape.shape_meta().schema, orient=orient)
        object.__setattr__(self, "dataframe", df)
        object.__setattr__(self, "shape", shape)

    @property
    def s(self) -> _S_co:
        """Access the columns of this frame through its shape.

        ```
        purchases.filter(purchases.s.price > 10) == purchases.filter(Purchase.price > 10)
        ```

        This is particularly useful when the shape has been constructed implicitly rather than is
        explicitly defined:

        ```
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

    def __getitem__[T](self, s: ExoExpr[_S_co, T]) -> LazySeries[T]:
        """Evaluate a column or expression against the frame.

        Returns:
            A lazy series evaluated when the result is collected.
        """
        return LazySeries[T](self.dataframe.select(s.expr.alias("series")))

    def get_column[T](self, s: BoundDimension[_S_co, T]) -> LazySeries[T]:
        return self.__getitem__(s)

    def head(self, n: int = 5) -> LazyFrame[_S_co]:
        """Take the first `n` rows.

        Returns:
            A frame containing the leading rows in their original order.
        """
        return LazyFrame(self.shape, self.dataframe.head(n))

    def tail(self, n: int = 5) -> LazyFrame[_S_co]:
        """Take the last `n` rows.

        Returns:
            A frame containing the trailing rows in their original order.
        """
        return LazyFrame(self.shape, self.dataframe.tail(n))

    def bottom_k(
        self,
        k: int,
        *,
        by: ExoExpr[_S_co, Any] | Collection[ExoExpr[_S_co, Any]],
        reverse: bool = False,
    ) -> LazyFrame[_S_co]:
        """Select the rows with the smallest keys.

        Returns:
            A frame of up to `k` rows chosen by the ordering expressions.
        """
        exprs = by.expr if isinstance(by, Expr) else [e.expr for e in by]
        return LazyFrame(self.shape, self.dataframe.bottom_k(k, by=exprs, reverse=reverse))

    def top_k(
        self,
        k: int,
        *,
        by: ExoExpr[_S_co, Any] | Collection[ExoExpr[_S_co, Any]],
        reverse: bool = False,
    ) -> LazyFrame[_S_co]:
        """Select the rows with the largest keys.

        Returns:
            A frame of up to `k` rows chosen by the ordering expressions.
        """
        exprs = by.expr if isinstance(by, Expr) else [e.expr for e in by]
        return LazyFrame(self.shape, self.dataframe.top_k(k, by=exprs, reverse=reverse))

    def slice(self, offset: int, length: int | None = None) -> LazyFrame[_S_co]:
        return LazyFrame(self.shape, self.dataframe.slice(offset, length))

    def lazy(self) -> LazyFrame[_S_co]:
        return self

    def collect(self, engine: Literal["auto", "in-memory", "streaming", "gpu"] = "auto") -> DataFrame[_S_co]:
        df = self.dataframe.collect(engine=engine, background=False)
        return DataFrame(self.shape, df)

    def filter(self, *condition: ExoExpr[_S_co, bool]) -> LazyFrame[_S_co]:
        """Keep rows that satisfy every condition.

        Returns:
            A frame with the same columns and only the matching rows.
        """
        return LazyFrame(self.shape, self.dataframe.filter(*(c.expr for c in condition)))

    @overload
    def with_columns(self, *columns: EndoExpr[_S_co, Any]) -> LazyFrame[_S_co]: ...
    @overload
    def with_columns[A: LiteralString, AT](
        self, alias: Alias[_S_co, A, AT], /, *columns: EndoExpr[_S_co, Any] | Alias[_S_co, A, AT]
    ) -> LazyFrame[Intersection[_S_co, AliasShape[A, AT]]]: ...
    @overload
    def with_columns[A: LiteralString, B: LiteralString, AT, BT](
        self,
        alias: Alias[_S_co, A, AT],
        alias2: Alias[_S_co, B, BT],
        /,
        *columns: EndoExpr[_S_co, Any],
    ) -> LazyFrame[Intersection[_S_co, AliasShape[A, AT], AliasShape[B, BT]]]: ...
    @overload
    def with_columns[A: LiteralString, B: LiteralString, C: LiteralString, AT, BT, CT](
        self,
        alias: Alias[_S_co, A, AT],
        alias2: Alias[_S_co, B, BT],
        alias3: Alias[_S_co, C, CT],
        /,
        *columns: EndoExpr[_S_co, Any],
    ) -> LazyFrame[Intersection[_S_co, AliasShape[A, AT], AliasShape[B, BT], AliasShape[C, CT]]]: ...

    def with_columns[A: LiteralString, AT](
        self, *columns: EndoExpr[_S_co, Any] | Alias[_S_co, A, AT]
    ) -> LazyFrame[_S_co]:
        """Update columns or add named expressions to the frame.

        ```py
        customers.with_columns(
            customers.s.age + 1,  # Add one to their age
            customers.s.name.fill_null(customers.s.phone),  # Use their phone number as a backup name
        )
        ```

        To project the result onto a different shape, use [`transform`][colbound.lazy.LazyFrame.transform] instead

        Returns:
            A frame whose shape includes the new aliases and retains the original columns.
        """
        return self._with_columns(columns)

    def _with_columns(self, columns: Sequence[EndoExpr[_S_co, Any] | Alias[_S_co, Any, Any]]) -> LazyFrame[_S_co]:
        df = self.dataframe.with_columns(c.expr for c in columns)
        shape = self.shape
        for column in columns:
            if isinstance(column, Alias):
                shape &= column.construct_shape(df)
        return LazyFrame(shape, df)

    def transform[SNew: Shape](self, shape: type[SNew], *transforms: Expr[_S_co, SNew, Any]) -> LazyFrame[SNew]:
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

        See [with_columns][colbound.lazy.LazyFrame.with_columns] when not changing between shapes

        Returns:
            A frame containing the output shape's columns in declaration order.
        """
        return LazyFrame(shape, self.dataframe.with_columns(t.expr for t in transforms))

    def explode(self, *explosions: Explosion[_S_co, _S_co, Any]) -> LazyFrame[_S_co]:
        """Expand list columns into rows.

        ```
        accounts.explode(Account.link_name.implode().over(Account.type).list.explode_to(Account.link_name))
        ```

        The above will create a new row for every linked name from any account for the same type

        Returns:
            A frame containing one row per element with the other columns repeated.
        """
        return LazyFrame(
            self.shape,
            self.dataframe.with_columns(
                e.expr.to_out(e.to.name).cast(list_of(e.to.ty)).expr for e in explosions
            ).explode(*(e.to.name for e in explosions)),
        )

    def explode_transform[Q: Shape](
        self, shape: type[Q], *explosions: Explosion[_S_co, Q, Any] | Expr[_S_co, Q, Any]
    ) -> LazyFrame[Q]:
        """Expand list columns while mapping to a different shape.

        Returns:
            A frame with each element bound to its destination dimension.
        """
        return LazyFrame(
            shape,
            self.dataframe.with_columns(
                (e.expr.to_out(e.to.name).cast(list_of(e.to.ty)) if isinstance(e, Explosion) else e).expr
                for e in explosions
            ).explode(*(e.to.name for e in explosions if isinstance(e, Explosion))),
        )

    def agg(self, *agg: EndoAggExpr[_S_co, Any]) -> LazyFrame[_S_co]:
        """Aggregate rows using all untouched columns as grouping keys.

        Returns:
            One row per group with the original shape. Use `transform` first to drop columns.
        """
        aggregating = {e.expr.meta.output_name() for e in agg}
        return LazyFrame(
            self.shape,
            self.dataframe.group_by(*map(pl.col, self.dataframe.collect_schema().keys() - aggregating)).agg(
                *(e.expr for e in agg)
            ),
        )

    def group_by[S: Shape](self: LazyFrame[S], *keys: EndoExpr[S, Any]) -> LazyGroupBy[S, S]:
        """Group rows by the supplied expressions.

        Returns:
            A grouping on which `agg` can compute results for each key.
        """
        return LazyGroupBy(self.shape, self.dataframe.group_by(*(k.expr for k in keys)))

    def agg_transform[Q: Shape](
        self, shape: type[Q], *exprs: AggExpr[_S_co, Q, Any] | Expr[_S_co, Q, Any]
    ) -> LazyFrame[Q]:
        """Aggregate into a new shape, grouping by the unaggregated columns.

        Returns:
            A frame whose output dimensions can differ in type from the inputs.

        Raises:
            AssertionError: A column is both a grouping key and an aggregation target.
        """
        aggregating = {e.expr.meta.output_name(): e.expr for e in exprs if isinstance(e, AggExpr)}
        non_aggregating = {e.expr.meta.output_name(): e.expr for e in exprs if isinstance(e, Expr)}
        if conflicts := aggregating.keys() & non_aggregating.keys():
            raise AssertionError(f"Can't aggregate and group by same dimensions: {conflicts}")
        return LazyFrame(
            shape,
            self.dataframe.group_by(
                *(
                    e if (e := non_aggregating.get(k)) is not None else pl.col(k)
                    for k in shape.shape_meta().datatypes.keys() - aggregating.keys()
                )
            ).agg(*aggregating.values()),
        )

    def group_by_transform[Q: Shape](self, shape: type[Q], *keys: Expr[_S_co, Q, Any]) -> LazyGroupBy[_S_co, Q]:
        """Choose grouping keys and an output shape.

        Returns:
            A grouping whose `agg` method produces the requested shape.
        """
        return LazyGroupBy(shape, self.dataframe.group_by(*(k.expr for k in keys)))

    @staticmethod
    def concat[S: Shape](shape: type[S], frames: Iterable[LazyFrame[S]]) -> LazyFrame[S]:
        frames = iter(frames)
        if (head := next(frames, None)) is not None:
            return head.vstack(*frames)
        return LazyFrame(shape)

    def vstack(self, *frames: Self) -> LazyFrame[_S_co]:
        # We know these share the same shape, but we don't know the order of the columns matches.
        # We select the columns to reorder them to match in the vstack
        columns = self.dataframe.collect_schema().names()
        return LazyFrame(
            self.shape,
            pl.concat(
                chain((self.dataframe,), (d.dataframe.select(columns) for d in frames)),
                how="vertical",
            ),
        )

    def unique(
        self,
        *exprs: BoundDimension[_S_co, Any],
        keep: Literal["first", "last", "none", "any"] = "any",
        maintain_order: bool = False,
    ) -> LazyFrame[_S_co]:
        names = [e.name for e in exprs] if exprs else None
        return LazyFrame(self.shape, self.dataframe.unique(names, keep=keep, maintain_order=maintain_order))

    def sort(
        self,
        *exprs: ExoExpr[_S_co, Any],
        descending: tuple[bool, ...] | bool = False,
        nulls_last: tuple[bool, ...] | bool = False,
        maintain_order: bool = False,
    ) -> LazyFrame[_S_co]:
        return LazyFrame(
            self.shape,
            self.dataframe.sort(
                (e.expr for e in (exprs or self.shape.shape_meta().dimensions)),
                descending=descending,
                nulls_last=nulls_last,
                maintain_order=maintain_order,
            ),
        )

    def reverse(self) -> LazyFrame[_S_co]:
        """Reverse the row order.

        Returns:
            The same columns with the last row first.
        """
        return LazyFrame(self.shape, self.dataframe.reverse())

    def suffix[S: Shape](self: LazyFrame[S], suffixed: type[Suffixed[S]] | None = None) -> LazyFrame[Suffixed[S]]:
        """Rename all columns to avoid collisions in a join.

        ```
        suffixed = customer.suffix()  # type: cb.LazyFrame[Suffixed[Customer]]
        ```

        Pass an original dimension to the suffixed shape to look up its renamed column.

        ```
        suffixed[suffixed.s(Customer.name)].collect().to_list()
        ```

        For example, a self-join can compare phone numbers for customers with the same name.

        ```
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
        suffixed = suffixed or suffix(self.shape)
        return LazyFrame(suffixed, self.dataframe.rename(suffixed.mapping_to()))

    def pipe[**P, T](self, function: Callable[Concatenate[Self, P], T], *args: P.args, **kwargs: P.kwargs) -> T:
        return function(self, *args, **kwargs)

    @staticmethod
    # ruff: ignore[PLR0913]  # Expose independent CSV options as named arguments compatible with Polars.
    def scan_csv[S: Shape](
        shape: type[S],
        source: IO[str] | str | bytes | Path | IO[bytes],
        mappings: Mapping[BoundDimension[S, Any], str] | None = None,
        *,
        has_header: bool = True,
        skip_rows: int = 0,
        low_memory: bool = False,
    ) -> LazyFrame[S]:
        if not has_header:
            return LazyFrame(
                shape,
                pl.scan_csv(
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
            headers_only = pl.scan_csv(source, infer_schema_length=0, skip_rows=skip_rows, n_rows=0)
            schema = headers_only.collect_schema()
            columns = {re.sub(r"[\W_]", "", h).lower(): h for h in schema}
            mappings = {d: columns[re.sub(r"[\W_]", "", d.name).lower()] for d in shape.shape_meta().dimensions}

        return LazyFrame(
            shape,
            pl.scan_csv(
                source,
                schema_overrides={mappings[d]: d.ty.pl_ty for d in shape.shape_meta().dimensions},
                has_header=has_header,
                ignore_errors=True,
                truncate_ragged_lines=True,
                try_parse_dates=True,
                skip_rows=skip_rows,
                infer_schema=False,
                infer_schema_length=0,
                low_memory=low_memory,
            )
            .select(mappings[d] for d in shape.shape_meta().dimensions)
            .rename({mappings[d]: d.name for d in shape.shape_meta().dimensions}),
        )

    def join_asof[Q: Shape](
        self,
        right: LazyFrame[Q],
        on: ExoExpr[_S_co | Q, Any] | JoinOn[_S_co, Q, Any],
        strategy: Literal["backward", "forward", "nearest"] = "backward",
    ) -> LazyFrame[Intersection[_S_co, Q]]:
        """Match each left row to a right row by ordered key.

        <a id="colbound.lazy.LazyFrame.join_asof--parameters"></a>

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
        return LazyFrame["Intersection[_S_co, Q]"](self.shape & right.shape, joined)

    @overload
    def join[Q: Shape](
        self,
        right: LazyFrame[Q],
        *on: JoinOnable[_S_co, Q],
        how: JoinTogetherType = "inner",
        **options: Unpack[JoinOptions],
    ) -> LazyFrame[Intersection[_S_co, Q]]: ...
    @overload
    def join[Q: Shape](
        self,
        right: LazyFrame[Q],
        *on: JoinOnable[_S_co, Q],
        how: JoinAgainstType,
        **options: Unpack[JoinOptions],
    ) -> LazyFrame[_S_co]: ...
    @overload
    def join[Q: Shape](
        self,
        right: LazyFrame[Q],
        *on: JoinOnable[_S_co, Q],
        how: JoinType = "inner",
        **options: Unpack[JoinOptions],
    ) -> LazyFrame[Intersection[_S_co, Q]] | LazyFrame[_S_co]: ...

    def join[Q: Shape](
        self,
        right: LazyFrame[Q],
        *on: JoinOnable[_S_co, Q],
        how: JoinType = "inner",
        **options: Unpack[JoinOptions],
    ) -> LazyFrame[Intersection[_S_co, Q]] | LazyFrame[_S_co]:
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

        [see `LazyFrame.suffix`][colbound.lazy.LazyFrame.suffix]

        <a id="colbound.lazy.LazyFrame.join--parameters"></a>

        Args:
            right: Frame to join to this one.
            *on: Shared dimensions, projections or explicit pairs of join keys.
            how: Join strategy, such as `"inner"`, `"left"` or `"semi"`.
            **options: Additional options passed to the Polars join.

        Returns:
            The left shape for semi and anti joins, or the combined shape for other joins.
        """
        if on:
            on = tuple(_normalize_join_onables(on))
            joined = self.dataframe.join(
                right.dataframe,
                left_on=[e.left.expr for e in on],
                right_on=[e.right.expr for e in on],
                how=how,
                **options,
            )
            if how in get_args(JoinAgainstType):
                # "anti" and "semi" joins just return the left shape, so do not need to be filled in
                # nor any intersection constructed
                return LazyFrame[_S_co](self.shape, joined)

            already_populated = frozenset(joined.collect_schema().keys())
            fill_in, fill_from = ("left", "right") if how == "right" else ("right", "left")
            joined = joined.with_columns(
                # Polars will drop right columns with different names if they're simple matchups
                # Restore the right column names so the full self.shape & right.shape shape is
                # generated
                getattr(e, fill_from).expr.alias(r.name)
                for e in on
                if isinstance(e, JoinOn)
                and isinstance(r := getattr(e, fill_in), BoundDimension)
                and r.name not in already_populated
            )
        else:
            joined = self.dataframe.join(right.dataframe, how=how, **options)
        return LazyFrame["Intersection[_S_co, Q]"](self.shape & right.shape, joined)

    def sum(self) -> LazyFrame[_S_co]:
        """Sum each numeric column.

        Returns:
            A frame of column totals with nulls for unsupported types.
        """
        return LazyFrame(self.shape, self.dataframe.sum())

    def mean(self) -> LazyFrame[_S_co]:
        """Compute the arithmetic mean of each numeric column.

        Returns:
            A frame of column means with nulls for unsupported types.
        """
        return LazyFrame(self.shape, self.dataframe.mean())

    def median(self) -> LazyFrame[_S_co]:
        """Find the median of each numeric column.

        Returns:
            A frame of column medians with nulls for unsupported types.
        """
        return LazyFrame(self.shape, self.dataframe.median())

    def max(self) -> LazyFrame[_S_co]:
        """Find the maximum in each column.

        Returns:
            A frame containing each column's largest value.
        """
        return LazyFrame(self.shape, self.dataframe.max())

    def min(self) -> LazyFrame[_S_co]:
        """Find the minimum in each column.

        Returns:
            A frame containing each column's smallest value.
        """
        return LazyFrame(self.shape, self.dataframe.min())

    def var(self) -> LazyFrame[_S_co]:
        """Compute the variance of each numeric column.

        Returns:
            A frame of column variances with nulls for unsupported types.
        """
        return LazyFrame(self.shape, self.dataframe.var())

    def quantile(
        self,
        quantile: float | ExoExpr[_S_co, float],
        interpolation: Literal["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"] = "nearest",
    ) -> LazyFrame[_S_co]:
        """Compute a quantile for each column.

        Returns:
            A frame of quantiles using `interpolation` between observed values.
        """
        return LazyFrame(
            self.shape,
            self.dataframe.quantile(
                quantile.expr if isinstance(quantile, Expr) else quantile,
                interpolation=interpolation,
            ),
        )

    def shift(self, n: int | ExoExpr[_S_co, int]) -> LazyFrame[_S_co]:
        """Move rows forward by `n` positions, or backward for negative `n`.

        Returns:
            A frame of the original length with nulls in the vacated positions.
        """
        return LazyFrame(self.shape, self.dataframe.shift(n.expr if isinstance(n, Expr) else n))

    def first(self) -> LazyFrame[_S_co]:
        """Take the first row.

        Returns:
            A frame with at most one row, equivalent to `head(1)`.
        """
        return LazyFrame(self.shape, self.dataframe.first())

    def last(self) -> LazyFrame[_S_co]:
        """Take the last row.

        Returns:
            A frame with at most one row, equivalent to `tail(1)`.
        """
        return LazyFrame(self.shape, self.dataframe.last())

    def gather(self, indices: LazySeries[int] | Sequence[int], *, null_on_oob: bool = False) -> LazyFrame[_S_co]:
        """Select rows by index.

        Returns:
            A frame in the order of the supplied indices, including repeated indices.
        """
        ix = indices.data if isinstance(indices, LazySeries) else indices
        return LazyFrame(self.shape, self.dataframe.gather(ix, null_on_oob=null_on_oob))

    def gather_every(self, n: int, offset: int = 0) -> LazyFrame[_S_co]:
        """Select every `n`th row starting at `offset`.

        Returns:
            A frame of evenly spaced rows.
        """
        return LazyFrame(self.shape, self.dataframe.gather_every(n, offset))

    def interpolate(self) -> LazyFrame[_S_co]:
        """Interpolate missing numeric values.

        Returns:
            A frame with gaps filled between known values.
        """
        return LazyFrame(self.shape, self.dataframe.interpolate())

    def limit(self, n: int = 5) -> LazyFrame[_S_co]:
        """Restrict the number of rows.

        Returns:
            A frame containing the requested leading rows.
        """
        return self.head(n)

    @overload
    def with_row_index(
        self, /, offset: int = ...
    ) -> LazyFrame[Intersection[_S_co, AliasShape[Literal["index"], int]]]: ...
    @overload
    def with_row_index[A: LiteralString](
        self, name: A, offset: int = ...
    ) -> LazyFrame[Intersection[_S_co, AliasShape[A, int]]]: ...

    def with_row_index(
        self, name: LiteralString = "index", offset: int = 0
    ) -> LazyFrame[Intersection[_S_co, AliasShape[LiteralString, int]]]:
        with_alias = self.shape & AliasShape.of(name, int)
        return LazyFrame["Intersection[_S_co, AliasShape[LiteralString, int]]"](
            with_alias, self.dataframe.with_row_index(name, offset)
        )


@dataclasses.dataclass
class LazyGroupBy[S: Shape, Q: Shape]:
    shape: type[Q]
    group_by: pl.lazyframe.group_by.LazyGroupBy

    def agg(self, *agg: AggExpr[S, Q, Any]) -> LazyFrame[Q]:
        """Apply aggregations to each group.

        Returns:
            A frame with the grouping keys and aggregated values.
        """
        return LazyFrame(self.shape, self.group_by.agg(*(e.expr for e in agg)))


def _normalize_join_onables[S: Shape, Q: Shape](
    join_onables: Iterable[JoinOnable[S, Q]],
) -> Iterator[JoinOn[S, Q, Any]]:
    for item in join_onables:
        match item:
            case Projection():
                yield from item.on(item).join_ons
            case JoinOnGroup():
                yield from item.join_ons
            case JoinOn():
                yield item
            case expr:
                yield expr.on(expr)
