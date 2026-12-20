from enum import Enum
from io import StringIO
from typing import TYPE_CHECKING, Final, Literal, assert_type

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
lazy import polars as pl

import colbound as cb
lazy from colbound.expr import Expr
lazy from colbound.types import EnumOf

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ty_extensions import (
        Intersection,
        static_assert,
    )
    from ty_extensions._internal import TypeOf, is_assignable_to, is_equivalent_to

type _Frame[S: cb.Shape] = type[cb.DataFrame[S] | cb.LazyFrame[S]]

data_and_lazy = pytest.mark.parametrize("cls", [cb.DataFrame, cb.LazyFrame])


class Person(cb.Shape):
    name = cb.dimension(str)
    age = cb.dimension(int)


_PEOPLE: Final = (
    cb.Entry.of(Person.name.set("Douglas"), Person.age.set(42)),
    cb.Entry.of(Person.name.set("William"), Person.age.set(80)),
)


@pytest.mark.parametrize("prefix", ["", "ignore this line\n"])
def test_read_csv_matches_headers_from_string_io(prefix: str) -> None:
    source = StringIO(prefix + "Name,Age\nDouglas,42\n")
    source.seek(len(prefix))
    frame = cb.read_csv(Person, source)
    assert_type(frame, cb.DataFrame[Person])
    assert frame.to_dicts() == [{"name": "Douglas", "age": 42}]


@data_and_lazy
def test_construct_from_entries[F: _Frame](cls: F) -> None:
    frame = cls(Person, _PEOPLE)
    assert frame.collect().to_dicts() == [
        {"name": "Douglas", "age": 42},
        {"name": "William", "age": 80},
    ]


@data_and_lazy
def test_construct_from_column_iterator[F: _Frame](cls: F) -> None:
    columns = iter((Person.name.set_all(["Douglas"]), Person.age.set_all([42])))
    assert cls(Person, columns).collect().to_dicts() == [{"name": "Douglas", "age": 42}]


@data_and_lazy
def test_construct_from_empty_tuple[F: _Frame](cls: F) -> None:
    frame = cls(Person, ()).collect().dataframe
    assert frame.is_empty()
    assert frame.schema == Person.shape_meta().schema


def test_conflicting_aggregation_key() -> None:
    people = cb.LazyFrame(Person, _PEOPLE)
    with pytest.raises(AssertionError, match=r"aggregate and group by same dimensions.*age"):
        people.agg_transform(Person, Person.age, Person.age.sum())


def test_dimension_requires_owner() -> None:
    with pytest.raises(AssertionError, match="owning shape"):
        cb.dimension(int).__get__(None, None)


@data_and_lazy
def test_with_columns[F: _Frame](cls: F) -> None:
    frame = cls(Person, _PEOPLE)
    assert frame.with_columns(Person.age - 20, Person.name + " Adams").collect().to_dicts() == [
        {"name": "Douglas Adams", "age": 22},
        {"name": "William Adams", "age": 60},
    ]


class Account(cb.Shape):
    username = cb.dimension(str)
    email = cb.dimension(str)


@data_and_lazy
def test_transform[F: _Frame](cls: F) -> None:
    frame = cls(Person, _PEOPLE)
    accounts = frame.transform(
        a := Account,
        frame.s.name.str.to_lowercase().to(a.username),
        (frame.s.name.str.to_lowercase() + "@example.net").to(a.email),
    )
    assert accounts.collect().to_dicts() == [
        {"username": "douglas", "email": "douglas@example.net"},
        {"username": "william", "email": "william@example.net"},
    ]


_ACCOUNTS: Final = (
    cb.Entry.of(Account.username.set("douglas"), Account.email.set("douglas@adams.net")),
    cb.Entry.of(Account.username.set("will"), Account.email.set("will@wilberforce.net")),
)


def test_join_df() -> None:
    people = cb.DataFrame(Person, _PEOPLE)
    accounts = cb.DataFrame(Account, _ACCOUNTS)
    lowered_name = Person.name.str.to_lowercase()
    left = people.join(accounts, lowered_name.on(Account.username), how="left")
    right = people.join(accounts, lowered_name.on(Account.username), how="right")
    inner = people.join(accounts, lowered_name.on(Account.username), how="inner")
    full = people.join(accounts, lowered_name.on(Account.username), how="full")
    assert left.sort(Person.name).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
        {"name": "William", "age": 80, "username": None, "email": None},
    ]
    assert right.sort(right.s.username).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": None,
            "age": None,
            "username": "will",
            "email": "will@wilberforce.net",
        },
    ]
    assert inner.to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        }
    ]
    assert full.sort(Person.name, Account.username, nulls_last=True).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
        {"name": "William", "age": 80, "username": None, "email": None},
        {
            "name": None,
            "age": None,
            "username": "will",
            "email": "will@wilberforce.net",
        },
    ]


def test_join_lf() -> None:
    people = cb.LazyFrame(Person, _PEOPLE)
    accounts = cb.LazyFrame(Account, _ACCOUNTS)
    lowered_name = Person.name.str.to_lowercase()
    left = people.join(accounts, lowered_name.on(Account.username), how="left")
    right = people.join(accounts, lowered_name.on(Account.username), how="right")
    inner = people.join(accounts, lowered_name.on(Account.username), how="inner")
    full = people.join(accounts, lowered_name.on(Account.username), how="full")
    assert left.sort(Person.name).collect().to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
        {"name": "William", "age": 80, "username": None, "email": None},
    ]

    assert right.sort(right.s.username).collect().to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": None,
            "age": None,
            "username": "will",
            "email": "will@wilberforce.net",
        },
    ]
    assert inner.collect().to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        }
    ]
    assert full.sort(Person.name, Account.username, nulls_last=True).collect().to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
        {"name": "William", "age": 80, "username": None, "email": None},
        {
            "name": None,
            "age": None,
            "username": "will",
            "email": "will@wilberforce.net",
        },
    ]


def test_suffixed_dimension_uses_renamed_shape() -> None:
    renamed = cb.suffix(Person, "_other")
    people = cb.DataFrame(Person, _PEOPLE).suffix(renamed)
    age = renamed(Person.age)
    assert_type(age, cb.BoundDimension[cb.Suffixed[Person], int])
    assert age.shape is renamed
    assert people.s.__call__(Person.age).shape is renamed
    assert age.name == "age_other"
    assert people[age].to_list() == [42, 80]
    assert all(column.shape is renamed for column in renamed.shape_meta().dimensions)


def test_transform_suffixed_self_join_transform_lf() -> None:
    """Check that renamed columns retain their types through a self-join and two transforms."""
    people = cb.LazyFrame(Person, _PEOPLE)
    accounts = cb.LazyFrame(Account, _ACCOUNTS)
    generated_accounts = people.transform(
        a := Account,
        people.s.name.str.to_lowercase().to(a.username),
        (people.s.name.str.to_lowercase() + "@example.net").to(a.email),
    ).suffix()
    assert_type(generated_accounts.s.shape, type[Account])
    assert generated_accounts.s.shape is Account
    joined = accounts.join(
        generated_accounts,
        accounts.s.username.on(generated_accounts.s(a.username)),
        how="full",
    ).with_columns(accounts.s.username.coalesce(generated_accounts.s(a.username)))
    combined_emails = cb.concat_list((a.email, generated_accounts.s(a.email))).list.drop_nulls().list.join(",")
    if TYPE_CHECKING:
        static_assert(
            is_assignable_to(
                TypeOf[combined_emails],
                cb.MesoExpr[Intersection[Account, cb.Suffixed[Account]], str],
            )
        )

    transformed = joined.transform(a := Account, combined_emails.to(a.email))
    assert transformed.sort(a.username).collect().to_dicts() == [
        {"username": "douglas", "email": "douglas@adams.net,douglas@example.net"},
        {"username": "will", "email": "will@wilberforce.net"},
        {"username": "william", "email": "william@example.net"},
    ]


def test_enum_requires_one_value_type() -> None:
    class Empty(Enum):
        pass

    class Mixed(Enum):
        FIRST = 1
        SECOND = "two"

    with pytest.raises(ValueError, match="Empty must have exactly one value type"):
        cb.dimension(Empty)
    with pytest.raises(ValueError, match="Mixed must have exactly one value type"):
        cb.dimension(Mixed)


class Suit(Enum):
    HEARTS = "hearts"
    CLUBS = "clubs"
    SPADES = "spades"
    DIAMONDS = "diamonds"


class Card(cb.Shape):
    number = cb.dimension(cb.UINT_8)
    suit = cb.dimension(Suit)


def test_str_enum() -> None:
    if TYPE_CHECKING:
        static_assert(is_assignable_to(cb.BoundDimension[Card, Suit], TypeOf[Card.suit]))
        static_assert(is_assignable_to(TypeOf[Card.suit.set], Callable[[Suit], cb.expr.Initializer[Card, Suit]]))

    cards = cb.DataFrame(
        Card,
        (
            cb.Entry.of(Card.number.set(10), Card.suit.set(Suit.HEARTS)),
            cb.Entry.of(Card.number.set(2), Card.suit.set(Suit.CLUBS)),
        ),
    )

    if TYPE_CHECKING:
        static_assert(is_assignable_to(TypeOf[cards[Card.suit]], cb.Series[Suit]))
        static_assert(is_assignable_to(TypeOf[cards[Card.suit].to_list()], list[str]))

    assert cards[Card.suit].to_list() == ["hearts", "clubs"]
    lazy_suit = cards.lazy().get_column(Card.suit)
    assert_type(lazy_suit.max(), str | None)
    assert_type(lazy_suit.min(), str | None)
    assert lazy_suit.max() == "clubs"
    assert lazy_suit.min() == "hearts"
    suits = cards.filter(Card.suit.is_in([Suit.HEARTS]))[Card.suit].to_list()
    assert_type(suits, list[str])
    assert suits == ["hearts"]

    row = next(cards.iter_rows())
    if TYPE_CHECKING:
        static_assert(is_assignable_to(TypeOf[row[Card.suit]], str))
    assert row[Card.suit] == "hearts"


class Result(Enum):
    GOLD = 1
    SILVER = 2
    BRONZE = 3


class Player(cb.Shape):
    name = cb.dimension(str)
    result = cb.dimension(Result)


def test_int_enum() -> None:
    if TYPE_CHECKING:
        static_assert(is_assignable_to(cb.BoundDimension[Player, Result], TypeOf[Player.result]))
        static_assert(
            is_assignable_to(
                TypeOf[Player.result.set],
                Callable[[Result], cb.expr.Initializer[Player, Result]],
            )
        )

    players = cb.DataFrame(
        Player,
        (
            cb.Entry.of(Player.name.set("Marry Oh"), Player.result.set(Result.BRONZE)),
            cb.Entry.of(Player.name.set("Louisie"), Player.result.set(Result.SILVER)),
        ),
    )

    if TYPE_CHECKING:
        static_assert(is_assignable_to(TypeOf[players[Player.result]], cb.Series[Result]))
        static_assert(is_assignable_to(TypeOf[players[Player.result]], Iterable[EnumOf[int]]))
        static_assert(is_assignable_to(TypeOf[players[Player.result].to_list()], list[int]))
        static_assert(is_assignable_to(TypeOf[players[Player.result].first()], int | None))

    assert players[Player.result].to_list() == [3, 2]
    lazy_result = players.lazy().get_column(Player.result)
    assert_type(lazy_result.max(), int | None)
    assert_type(lazy_result.min(), int | None)
    assert lazy_result.max() == 3
    assert lazy_result.min() == 2
    results = players.filter(Player.result.is_in((Result.GOLD, Result.SILVER)))[Player.result].to_list()
    assert_type(results, list[int])
    assert results == [2]

    row = next(players.iter_rows())
    assert row[Player.result] == 3


class PersonAgeStats(cb.Shape):
    age_group = cb.dimension(int)
    names = cb.dimension(cb.list_of(str))


@data_and_lazy
def test_group_by_agg[F: _Frame](cls: F) -> None:
    df = cls(
        Person,
        (
            Person.age.set_all([25, 22, 35, 24, 35, 36]),
            Person.name.set_all(["Alice", "Bob", "Charles", "David", "Eve", "Fred"]),
        ),
    )
    assert df.group_by(Person.age // 10).agg(Person.name.str.join(", ")).sort(Person.age).collect().to_dicts() == [
        {"age": 2, "name": "Alice, Bob, David"},
        {"age": 3, "name": "Charles, Eve, Fred"},
    ]
    assert df.group_by_transform(PersonAgeStats, (Person.age // 10).to(PersonAgeStats.age_group)).agg(
        Person.name.agg().to(PersonAgeStats.names)
    ).sort(PersonAgeStats.age_group).collect().to_dicts() == [
        {"age_group": 2, "names": ["Alice", "Bob", "David"]},
        {"age_group": 3, "names": ["Charles", "Eve", "Fred"]},
    ]


def test_alias() -> None:
    df = cb.LazyFrame(
        Person,
        (
            Person.age.set_all([25, 22, 35, 24, 35, 36]),
            Person.name.set_all(["Alice", "Bob", "Charles", "David", "Eve", "Fred"]),
        ),
    )
    df2 = df.with_columns((df.s.age + 1).alias("next_year_age"))
    assert df2[df2.s.next_year_age].max() == 37
    if TYPE_CHECKING:
        static_assert(
            is_assignable_to(
                TypeOf[df2],
                cb.LazyFrame[Intersection[Person, cb.expr.AliasShape[Literal["next_year_age"], int]]],
            )
        )
    df3 = df.with_columns(
        cb.when(df.s.age < 30).then(Suit.SPADES).otherwise(Suit.CLUBS).alias("assigned_suit"),
        df.s.name.str.head(3).alias("nickname"),
    )
    assert df3[df3.s.assigned_suit].to_list() == [
        "spades",
        "spades",
        "clubs",
        "spades",
        "clubs",
        "clubs",
    ]
    assert df3[df3.s.nickname].to_list() == ["Ali", "Bob", "Cha", "Dav", "Eve", "Fre"]
    if TYPE_CHECKING:
        static_assert(
            is_equivalent_to(
                TypeOf[df3],
                cb.LazyFrame[
                    Intersection[
                        Person,
                        cb.expr.AliasShape[Literal["assigned_suit"], Suit],
                        cb.expr.AliasShape[Literal["nickname"], str],
                    ]
                ],
            )
        )


def test_join_df_nulls_equal() -> None:
    people = cb.DataFrame(
        Person,
        (
            cb.Entry.of(Person.name.set("Douglas"), Person.age.set(42)),
            cb.Entry.of(Person.name.set_or_null(None), Person.age.set(80)),
        ),
    )
    accounts = cb.DataFrame(
        Account,
        (
            cb.Entry.of(Account.username.set("douglas"), Account.email.set("douglas@adams.net")),
            cb.Entry.of(
                Account.username.set_or_null(None),
                Account.email.set("will@wilberforce.net"),
            ),
        ),
    )
    lowered_name: Expr[Person, Person, str] = Person.name.str.to_lowercase()
    nulls_equal = people.join(accounts, lowered_name.on(Account.username), nulls_equal=True)
    assert nulls_equal.sort(Person.name).to_dicts() == [
        {
            "name": None,
            "age": 80,
            "username": None,
            "email": "will@wilberforce.net",
        },
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
    ]
    nulls_unequal = people.join(accounts, lowered_name.on(Account.username), nulls_equal=False)
    assert nulls_unequal.sort(Person.name).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "email": "douglas@adams.net",
        },
    ]


_person_rows = st.lists(st.tuples(st.text(max_size=24), st.none() | st.integers(0, 130)), max_size=20)


@given(prefix=_person_rows, suffix=_person_rows)
@example(prefix=[("", None)], suffix=[])
def test_split_and_stack_preserves_rows(
    prefix: list[tuple[str, int | None]],
    suffix: list[tuple[str, int | None]],
) -> None:
    rows = prefix + suffix
    eager = cb.DataFrame(Person, iter(rows), orient="row")
    lazy = cb.LazyFrame(Person, iter(rows), orient="row")

    for result in (
        eager.head(len(prefix)).vstack(eager.tail(len(suffix))),
        lazy.head(len(prefix)).vstack(lazy.tail(len(suffix))).collect(),
    ):
        assert result.dataframe.schema == Person.shape_meta().schema
        assert list(result.iter_raw()) == rows
        typed_rows = [(row[Person.name], row.get(Person.age)) for row in result.iter_rows()]
        assert typed_rows == rows


@data_and_lazy
def test_concat_empty_iterator[F: _Frame](cls: F) -> None:
    frame = cls.concat(Person, iter(())).collect()
    assert frame.is_empty()
    assert frame.dataframe.schema == Person.shape_meta().schema


def test_concat_df() -> None:
    assert cb.DataFrame.concat(
        Person,
        (
            cb.DataFrame(Person, _PEOPLE),
            cb.DataFrame(Person, _PEOPLE).with_columns(Person.name + "2"),
        ),
    ).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
        },
        {
            "name": "William",
            "age": 80,
        },
        {
            "name": "Douglas2",
            "age": 42,
        },
        {
            "name": "William2",
            "age": 80,
        },
    ]


def test_antijoin_df() -> None:
    people = cb.DataFrame(Person, _PEOPLE)
    accounts = cb.DataFrame(Account, _ACCOUNTS)
    lowered_name = Person.name.str.to_lowercase()
    anti_people = people.join(accounts, lowered_name.on(accounts.s.username), how="anti")
    anti_accounts = accounts.join(people, accounts.s.username.on(lowered_name), how="anti")
    assert anti_people.sort(Person.name).to_dicts() == [
        {"name": "William", "age": 80},
    ]
    assert anti_accounts.sort(anti_accounts.s.username).to_dicts() == [
        {
            "username": "will",
            "email": "will@wilberforce.net",
        },
    ]


@data_and_lazy
def test_default_sort[F: _Frame](cls: F) -> None:
    """Sort by the order in which dimensions were declared."""
    people = cls(
        Person,
        [("William", 81), ("Douglas", 43), ("William", 80), ("Douglas", 42)],
        orient="row",
    )
    accounts = cls(Account, _ACCOUNTS)
    assert people.sort().collect().to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
        },
        {
            "name": "Douglas",
            "age": 43,
        },
        {
            "name": "William",
            "age": 80,
        },
        {
            "name": "William",
            "age": 81,
        },
    ]
    assert accounts.sort().collect().to_dicts() == [
        {
            "username": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "username": "will",
            "email": "will@wilberforce.net",
        },
    ]
    assert people.sort(descending=True).collect().to_dicts() == [
        {
            "name": "William",
            "age": 81,
        },
        {
            "name": "William",
            "age": 80,
        },
        {
            "name": "Douglas",
            "age": 43,
        },
        {
            "name": "Douglas",
            "age": 42,
        },
    ]
    assert accounts.sort(descending=True).collect().to_dicts() == [
        {
            "username": "will",
            "email": "will@wilberforce.net",
        },
        {
            "username": "douglas",
            "email": "douglas@adams.net",
        },
    ]


@data_and_lazy
def test_reverse[F: _Frame](cls: F) -> None:
    people = cls(Person, _PEOPLE)
    accounts = cls(Account, _ACCOUNTS)
    assert people.reverse().collect().to_dicts() == [
        {"name": "William", "age": 80},
        {"name": "Douglas", "age": 42},
    ]
    assert accounts.reverse().collect().to_dicts() == [
        {"username": "will", "email": "will@wilberforce.net"},
        {"username": "douglas", "email": "douglas@adams.net"},
    ]


def test_join_with_right_alias_stays_lazy() -> None:
    executed = False

    def observe(batch: pl.DataFrame) -> pl.DataFrame:
        nonlocal executed
        executed = True
        return batch

    people = cb.LazyFrame(Person, _PEOPLE)
    source = cb.LazyFrame(Account, _ACCOUNTS).dataframe.map_batches(observe)
    accounts = cb.LazyFrame(Account, source).with_columns(Account.username.alias("key"))
    joined = people.join(accounts, Person.name.str.to_lowercase().on(accounts.s.key))

    assert not executed
    assert joined.collect()[Person.name].to_list() == ["Douglas"]
    assert executed


def test_join_df_with_aliases() -> None:
    people = cb.DataFrame(Person, _PEOPLE)
    accounts = cb.DataFrame(Account, _ACCOUNTS)
    people = people.with_columns(people.s.name.str.to_lowercase().alias("lowered"))
    left = people.join(accounts, people.s.lowered.on(Account.username), how="left")
    right = people.join(accounts, people.s.lowered.on(Account.username), how="right")
    inner = people.join(accounts, people.s.lowered.on(Account.username), how="inner")
    full = people.join(accounts, people.s.lowered.on(Account.username), how="full")
    assert left.sort(Person.name).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "lowered": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": "William",
            "age": 80,
            "lowered": "william",
            "username": "william",
            "email": None,
        },
    ]
    assert right.sort(right.s.username).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "lowered": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": None,
            "age": None,
            "username": "will",
            "lowered": "will",
            "email": "will@wilberforce.net",
        },
    ]
    assert inner.to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "lowered": "douglas",
            "email": "douglas@adams.net",
        }
    ]
    assert full.sort(Person.name, Account.username, nulls_last=True).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "lowered": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": "William",
            "age": 80,
            "username": None,
            "lowered": "william",
            "email": None,
        },
        {
            "name": None,
            "age": None,
            "username": "will",
            "lowered": None,
            "email": "will@wilberforce.net",
        },
    ]


def test_join_df_on_projection() -> None:
    people = cb.DataFrame(Person, _PEOPLE)
    accounts = cb.DataFrame(Account, _ACCOUNTS)
    people = people.with_columns(alias := people.s.name.str.to_lowercase().alias("matchable"))
    accounts = accounts.with_columns(accounts.s.username.str.to_lowercase().alias("matchable"))

    matchable_shape = alias.construct_shape(people.dataframe)
    matchable_projection = cb.projection(matchable_shape)

    left = people.join(accounts, matchable_projection, how="left")
    right = people.join(accounts, matchable_projection, how="right")
    inner = people.join(accounts, matchable_projection, how="inner")
    full = people.join(accounts, matchable_projection, how="full")
    assert left.sort(Person.name).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "matchable": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": "William",
            "age": 80,
            "matchable": "william",
            "username": None,
            "email": None,
        },
    ]
    assert right.sort(right.s.username).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "matchable": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": None,
            "age": None,
            "username": "will",
            "matchable": "will",
            "email": "will@wilberforce.net",
        },
    ]
    assert inner.to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "matchable": "douglas",
            "email": "douglas@adams.net",
        }
    ]
    assert full.sort(Person.name, Account.username, nulls_last=True).to_dicts() == [
        {
            "name": "Douglas",
            "age": 42,
            "username": "douglas",
            "matchable": "douglas",
            "email": "douglas@adams.net",
        },
        {
            "name": "William",
            "age": 80,
            "username": None,
            "matchable": "william",
            "email": None,
        },
        {
            "name": None,
            "age": None,
            "username": "will",
            "matchable": None,
            "email": "will@wilberforce.net",
        },
    ]


@data_and_lazy
def test_with_row_index(cls: _Frame[Person]) -> None:
    frame: cb.DataFrame[Person] | cb.LazyFrame[Person] = cls(Person, _PEOPLE)
    indexed = frame.with_row_index().collect()
    assert indexed.to_dicts() == [
        {"name": "Douglas", "age": 42, "index": 0},
        {"name": "William", "age": 80, "index": 1},
    ]
    assert indexed[indexed.s.index].to_list() == [0, 1]
    if TYPE_CHECKING:
        static_assert(is_equivalent_to(TypeOf[indexed[indexed.s.index]], cb.Series[int]))


@data_and_lazy
def test_with_custom_row_index(cls: _Frame[Person]) -> None:
    frame: cb.DataFrame[Person] | cb.LazyFrame[Person] = cls(Person, _PEOPLE)
    positioned = frame.with_row_index("position", 1).collect()
    assert positioned.to_dicts() == [
        {"name": "Douglas", "age": 42, "position": 1},
        {"name": "William", "age": 80, "position": 2},
    ]
    assert positioned[positioned.s.position].to_list() == [1, 2]
    if TYPE_CHECKING:
        static_assert(is_equivalent_to(TypeOf[positioned[positioned.s.position]], cb.Series[int]))
