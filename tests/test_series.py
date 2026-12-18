import colbound as cb
from hypothesis import example, given
from hypothesis import strategies as st

import polars as pl


class Int(cb.Shape):
    integer = cb.dimension(int)


class IntAndStr(Int):
    string = cb.dimension(str)


@given(values=st.lists(st.none() | st.integers(-(2**31), 2**31 - 1), max_size=50))
@example(values=[])
@example(values=[None, None])
@example(values=[None, 0, -1, 0, None])
def test_nullable_integer_series(values: list[int | None]) -> None:
    frame = cb.DataFrame(Int, (Int.integer.set_or_null_all(values),))
    present = [value for value in values if value is not None]

    for series in (frame.get_column(Int.integer), frame.lazy().get_column(Int.integer)):
        assert series.is_empty() == (not values)
        assert series.first() == (values[0] if values else None)
        assert series.last() == (values[-1] if values else None)
        assert series.drop_nulls().to_list() == present
        assert series.fill_null(0).to_list() == [0 if v is None else v for v in values]
        assert series.count() == len(present)
        assert series.sum() == sum(present)
        assert series.min() == min(present, default=None)
        assert series.max() == max(present, default=None)


def test_bound_series_expression() -> None:
    ints = cb.DataFrame(Int, (Int.integer.set_all([1, 2]),))
    labels = cb.Series[str](pl.Series(["a", "b"])).to(IntAndStr.string)
    assert isinstance(labels.expr, pl.Expr)
    result = ints.lazy().transform(IntAndStr, labels.str.to_uppercase()).collect()
    assert result[IntAndStr.string].to_list() == ["A", "B"]


def test_series_into_frame() -> None:
    ints = cb.DataFrame(Int, (Int.integer.set_all([1, 2, 3]),))
    ints_and_strs = ints.transform(
        IntAndStr, cb.Series(pl.Series(list("abc"))).to(IntAndStr.string)
    )
    assert ints_and_strs.to_dicts() == [
        {
            "integer": 1,
            "string": "a",
        },
        {
            "integer": 2,
            "string": "b",
        },
        {
            "integer": 3,
            "string": "c",
        },
    ]
