import colbound as cb

import polars as pl


class Int(cb.Shape):
    integer = cb.dimension(int)


class IntAndStr(Int):
    string = cb.dimension(str)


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
