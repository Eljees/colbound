# Colbound

<!-- --8<-- [start:intro] -->

Colbound adds static type checking to [Polars](https://github.com/pola-rs/polars/) DataFrames and expressions.
Declare the columns you expect in a Python class. Your editor can then suggest column names, and
[ty](https://github.com/astral-sh/ty) can flag mistakes such as filtering on a text column or assigning a
string to an integer column. Polars runs the query.

Colbound is an independently maintained fork of [Typol](https://github.com/pdtpartners/typol).
It requires Python 3.15 or newer and Polars 2.x (`>=2.0.0,<3`).

To try it from a source checkout, save the [full example](#full-example) as `example.py` in the repository
root and run these commands with uv.

```sh
uv sync --locked
uv run ty check example.py
uv run python example.py
```

Start with [How it works](#how-it-works) to build a typed query step by step, or see the [FAQs](#faqs)
for guidance on when to use Colbound.

## Migrating from Typol 0.0.10

- Import the package with `import colbound as cb`.
- Use `how="full"` for full joins. The old `how="outer"` spelling is no longer supported.
- Pass `frame.dataframe` to code that expects a Polars DataFrame. Colbound no longer implements the
  `__dataframe__` interchange protocol.
- When reading CSV files directly with Polars, parse date columns before wrapping the frame.
  For example, use `pl.scan_csv(path, schema_overrides={"start": pl.Date})` for an ISO date column.

<!-- --8<-- [end:intro] -->

## How it works

<!-- --8<-- [start:guide] -->

Suppose you have account records and want to build a contact list. Each account has a numeric ID,
a username, and an email domain. A *shape* describes the columns in a frame. Each *dimension* gives
one column a name and a Python value type.

```python
from typing import assert_type

import colbound as cb


class Account(cb.Shape):
    uid = cb.dimension(int)
    name = cb.dimension(str)
    domain = cb.dimension(str)


accounts = cb.DataFrame(
    Account,
    (
        Account.uid.set_all([1, 2]),
        Account.name.set_all(["Ada", "Lin"]),
        Account.domain.set_all(["example.org", "example.com"]),
    ),
)
```

### Build an expression

Use `accounts.s.name` or `Account.name` to refer to the name column. The expression below describes
how to compute an email address for each account. It reads from `Account`, targets the name column
by default, and produces strings.

```python
email = accounts.s.name.str.to_lowercase() + "@" + accounts.s.domain
```

Try replacing `accounts.s.name.str.to_lowercase()` with `accounts.s.uid` in a copy of the expression.
Running ty will flag the attempt to add an integer and a string.

### Choose where the result goes

Use `transform` to produce a frame with a different shape. Bind the expression to `Contact.email`
with `.to()`. The `uid` column carries over because both shapes declare it.

```python
class Contact(cb.Shape):
    uid = cb.dimension(int)
    email = cb.dimension(str)


contacts = accounts.transform(Contact, email.to(Contact.email))
assert_type(contacts, cb.DataFrame[Contact])
assert contacts[Contact.email].to_list() == ["ada@example.org", "lin@example.com"]
```

The destination matters. Passing `email` directly to `transform` would still target `Account.name`.
Using `email.to(Contact.uid)` would put a string in an integer column. ty catches both mistakes.

To keep the original columns, use `with_columns`. An expression can update its source column or
introduce a new name with `.alias()`.

```python
lowercase = accounts.with_columns(Account.name.str.to_lowercase())
assert lowercase[Account.name].to_list() == ["ada", "lin"]

extended = accounts.with_columns(email.alias("email"))
assert_type(extended[extended.s.email].to_list(), list[str])
```

An operation that changes the value type can also discard the destination. For example,
`Account.uid.cast_out(str)` produces text. Give that text a new column or use `.to()` to select
a compatible destination.

```python
labels = accounts.with_columns(Account.uid.cast_out(str).alias("label"))
assert labels[labels.s.label].to_list() == ["1", "2"]
```

### Filter and join frames

A filter needs a Boolean expression whose input columns exist in the frame. The `email` column
belongs to `Contact`, so you can filter `contacts` by email domain. To retrieve the original
usernames as well, join the matching contacts back to `accounts`.

```python
selected = contacts.filter(Contact.email.str.ends_with("@example.org"))
joined = accounts.join(selected, Account.uid.on(Contact.uid))

names = joined[joined.s.name].to_list()
addresses = joined[joined.s.email].to_list()
assert_type(names, list[str])
assert_type(addresses, list[str])
assert list(zip(names, addresses, strict=True)) == [("Ada", "ada@example.org")]
```

After the join, `joined.s` exposes columns from both shapes. This also works when a function
receives a frame whose combined shape has no explicit class name.

## FAQs

### Why do you need static checking of DataFrames?

A function that takes `cb.DataFrame[Account]` tells callers which columns it expects.
If you rename a dimension, a type checker can point to expressions that still use its old name,
even in code paths your tests did not run.

### Why not use Pandera/other dynamic DataFrame checking?

Static checks and runtime validation answer different questions. A type checker can tell you that
`Account.uid` is an integer column. To verify that every ID in a new file is unique, check the actual data.
You can combine Colbound with runtime validation at the point where data enters your application.

### Why not just write code that uses dataclasses?

A dataclass is a good fit for one record. A shape describes an entire table and lets you use typed
expressions for operations such as joins and aggregations. You can still iterate over rows when you need
individual Python values.

### Why not write code in a faster statically typed language?

If your application already uses Python and Polars, you can introduce shapes at a single function boundary
and keep the rest of the application unchanged. Colbound passes the underlying operations to Polars.

### Why Polars?

Polars expressions describe a computation before it runs. Colbound tracks the input columns, destination,
and value type as you compose expressions. The same approach works for eager and lazy frames.

### How is this meant to work for data science where shapes are so ad-hoc?

Use Polars directly while exploring data with changing columns. Once a schema becomes stable, wrap the frame
with `cb.DataFrame(MyShape, polars_frame)`. Use `frame.dataframe` to work with the underlying Polars frame again.

### Why ty?

ty supports intersection types. For example, after joining accounts with contacts, ty can infer that the
result has the columns of both `Account` and `Contact`. You can access those columns through `joined.s`
without defining a third shape.

## Full example

Which contacts still need to provide a mailing address? Build a contact list from account records and
join it to an address book by phone number. A left join keeps contacts whose numbers are missing from
the address book. Filter on the missing street before extracting email addresses.

```python
from typing import assert_type

import colbound as cb


class Account(cb.Shape):
    name = cb.dimension(str)
    domain = cb.dimension(str)
    phone = cb.dimension(str)


class Contact(cb.Shape):
    email = cb.dimension(str)
    phone = cb.dimension(str)


class PhoneAddress(cb.Shape):
    number = cb.dimension(str)
    street = cb.dimension(str)


accounts = cb.DataFrame(
    Account,
    (
        Account.name.set_all(["Ada", "Lin"]),
        Account.domain.set_all(["example.org", "example.com"]),
        Account.phone.set_all(["0101", "0102"]),
    ),
)
contacts = accounts.transform(
    Contact,
    (Account.name.str.to_lowercase() + "@" + Account.domain).to(Contact.email),
)

address_book = cb.DataFrame(
    PhoneAddress,
    (
        PhoneAddress.number.set_all(["0101"]),
        PhoneAddress.street.set_all(["12 Oak Lane"]),
    ),
)

details = contacts.join(address_book, Contact.phone.on(PhoneAddress.number), how="left")
missing = details.filter(details.s.street.is_null())
emails = missing[missing.s.email].to_list()

assert_type(emails, list[str])
assert emails == ["lin@example.com"]
print(emails)
```

Only Lin's number is missing from the address book. An inner join would have dropped that row before
the filter could find it.

More examples are available in the [test suite](https://github.com/cubelitblade/colbound/tree/main/tests).

## Acknowledgements

Colbound is based on [Typol v0.0.10](https://github.com/pdtpartners/typol/tree/v0.0.10), developed by PDT Partners.
The [DataFrame compatibility tests](https://github.com/cubelitblade/colbound/blob/main/tests/polars/test_df.py)
were adapted from [Polars](https://github.com/pola-rs/polars).

## License

Colbound's original contributions are licensed under the
[MIT License](https://github.com/cubelitblade/colbound/blob/main/LICENSE).
Code inherited from [Typol](https://github.com/cubelitblade/colbound/blob/main/licenses/typol.txt)
and tests adapted from [Polars](https://github.com/cubelitblade/colbound/blob/main/licenses/polars.txt)
retain their respective MIT license and copyright notices.

<!-- --8<-- [end:guide] -->
