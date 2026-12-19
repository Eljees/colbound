# Getting Started

How much did each customer spend, and which products did they buy? This guide builds a small sales report
from two tables. Run the Python blocks in order in one session. All the data fits in memory, including the CSV
examples. For a shorter introduction, see [How it works](index.md#how-it-works).

## Step-by-step guide

### Defining your shapes

A shape declares the columns a frame exposes. Each call to `cb.dimension` describes one column.
Here each purchase records a unit price in cents, a quantity, and a payment method. Using integer cents
keeps the totals exact.

```python
from enum import Enum
from io import StringIO
from typing import assert_type

import polars as pl

import colbound as cb


class PaymentMethod(Enum):
    CARD = "card"
    CASH = "cash"


class Purchase(cb.Shape):
    customer_id = cb.dimension(int)
    product = cb.dimension(str)
    unit_cents = cb.dimension(int)
    quantity = cb.dimension(int)
    method = cb.dimension(PaymentMethod)


class Customer(cb.Shape):
    id = cb.dimension(int)
    name = cb.dimension(str)
    city = cb.dimension(str)
```

Use an enum with string or integer values when a column has a fixed set of choices. A typed initializer
for `Purchase.method` accepts `PaymentMethod.CARD` or `PaymentMethod.CASH`. When you read the column back
as a Python list, you get the underlying values.

### Reading in your data

Use `set_all` when you have one sequence per column. Ada bought two notebooks and a pen.
Lin bought three pens.

```python
purchases = cb.DataFrame(
    Purchase,
    (
        Purchase.customer_id.set_all([1, 1, 2]),
        Purchase.product.set_all(["Notebook", "Pen", "Pen"]),
        Purchase.unit_cents.set_all([350, 125, 125]),
        Purchase.quantity.set_all([2, 1, 3]),
        Purchase.method.set_all([PaymentMethod.CARD, PaymentMethod.CASH, PaymentMethod.CARD]),
    ),
)
methods = purchases[Purchase.method].to_list()
assert_type(methods, list[str])
assert methods == ["card", "cash", "card"]
```

Use `cb.Entry.of` to build one row at a time. The type checker can flag a string passed to `Customer.id.set`,
for example. At runtime, `Entry.of` also checks that the dimensions belong to the same shape and that
the row includes every column.

```python
customers = cb.DataFrame(
    Customer,
    (
        cb.Entry.of(Customer.id.set(1), Customer.name.set("Ada"), Customer.city.set("Portland")),
        cb.Entry.of(Customer.id.set(2), Customer.name.set("Lin"), Customer.city.set("Portland")),
    ),
)
```

You can also wrap an existing Polars DataFrame or pass dictionaries directly. The shape tells Colbound
which columns and types to expect.

```python
records = [
    {"id": 1, "name": "Ada", "city": "Portland"},
    {"id": 2, "name": "Lin", "city": "Portland"},
]
from_polars = cb.DataFrame(Customer, pl.DataFrame(records))
from_records = cb.DataFrame(Customer, records)
assert from_polars.to_dicts() == from_records.to_dicts() == customers.to_dicts()
```

For CSV input, pass a file path or CSV bytes to `cb.read_csv`. By default, Colbound matches headers
to dimension names while ignoring case and separators such as spaces and underscores.

```python
source = b"ID,Name,City\n1,Ada,Portland\n2,Lin,Portland\n"
from_csv = cb.read_csv(Customer, source)
assert from_csv.to_dicts() == customers.to_dicts()
```

### Transforming your data

#### Updating values

Use `with_columns` to replace a column while keeping the rest of the frame. The result is a new frame.
Here `Customer.name` and `customers.s.name` refer to the same column.

```python
normalized = customers.with_columns(Customer.name.str.to_lowercase())
assert normalized[Customer.name].to_list() == ["ada", "lin"]
assert customers[customers.s.name].to_list() == ["Ada", "Lin"]
```

An operation can change a value's type. For example, `Customer.id.cast_out(str)` returns text, so
it cannot update the integer `id` column directly. Give the result a new name with `alias` or bind
it to a text column with [`to`](#to).

#### Filtering values

Pass a Boolean expression to `filter`. Multiple arguments must all hold. For alternatives, use `|`
and put parentheses around each comparison so Python evaluates them in the intended order.

```python
bulk = purchases.filter(Purchase.quantity > 1, Purchase.method.is_in([PaymentMethod.CARD]))
assert bulk[Purchase.quantity].to_list() == [2, 3]

selected = purchases.filter((Purchase.quantity >= 3) | (Purchase.unit_cents > 300))
assert selected[Purchase.product].to_list() == ["Notebook", "Pen"]
```

The same expressions work on a lazy frame. Call `collect()` to execute the query.

```python
lazy_bulk = purchases.lazy().filter(Purchase.quantity > 1, Purchase.method.is_in([PaymentMethod.CARD]))
assert lazy_bulk.collect().to_dicts() == bulk.to_dicts()
```

#### Adding or removing columns

Multiply the unit price by the quantity to calculate the line total. Use `alias` for a local calculation.
The new column is available through `.s`, even though `Purchase` has no `total_cents` dimension.

```python
line_total = Purchase.unit_cents * Purchase.quantity
priced = purchases.with_columns(line_total.alias("total_cents"))
totals = priced[priced.s.total_cents].to_list()
assert_type(totals, list[int])
assert totals == [700, 125, 375]
```

If other functions need to refer to this result by name, extend the original shape. Use `transform`
to populate the extra dimension. You can also project back to a smaller shape to drop columns.

```python
class PricedPurchase(Purchase):
    total_cents = cb.dimension(int)


lines = purchases.transform(PricedPurchase, line_total.to(PricedPurchase.total_cents))
assert_type(lines, cb.DataFrame[PricedPurchase])
assert lines.transform(Purchase).to_dicts() == purchases.to_dicts()
```

Use `cb.when` to choose a value for each row. For example, mark purchases of more than one item
for a different packing process.

```python
packing = cb.when(Purchase.quantity > 1).then("box").otherwise("envelope")
shipments = purchases.with_columns(packing.alias("package"))
assert shipments[shipments.s.package].to_list() == ["box", "envelope", "box"]
```

A join can combine two shapes without a new class. Match the purchase's `customer_id` to the customer's
`id`. A left join keeps every purchase, including any without a matching customer.

```python
details = lines.join(customers, PricedPurchase.customer_id.on(Customer.id), how="left", maintain_order="left")
assert details[details.s.name].to_list() == ["Ada", "Ada", "Lin"]
assert details[details.s.total_cents].to_list() == [700, 125, 375]
```

For a self-join, use `suffix()` to distinguish the two sets of columns. This query finds pairs of customers
in the same city. Comparing their IDs excludes self-matches and keeps each pair only once.

```python
other = customers.suffix()
pairs = customers.join(other, Customer.city.on(other.s(Customer.city))).filter(Customer.id < other.s(Customer.id))
assert pairs[Customer.name].to_list() == ["Ada"]
assert pairs[other.s(Customer.name)].to_list() == ["Lin"]
```

#### Aggregating values

A sales report needs only the customer ID and total amount. Declare the result shape and use
`group_by_transform` to specify the grouping key. Bind the sum to the report's `spent_cents` column.
Sort by customer ID to make the output order predictable.

```python
class Spending(cb.Shape):
    customer_id = cb.dimension(int)
    spent_cents = cb.dimension(int)


spending = (
    lines.group_by_transform(Spending, PricedPurchase.customer_id.to(Spending.customer_id))
    .agg(PricedPurchase.total_cents.sum().to(Spending.spent_cents))
    .sort(Spending.customer_id)
)
assert spending.to_dicts() == [
    {"customer_id": 1, "spent_cents": 825},
    {"customer_id": 2, "spent_cents": 375},
]
```

For an aggregation that keeps the input shape, `frame.agg` groups by all columns you leave untouched.
To total units by product, first narrow the frame to two columns. The only column left after choosing
`quantity` for the sum is `product`, so it becomes the grouping key.

```python
class Stock(cb.Shape):
    product = cb.dimension(str)
    quantity = cb.dimension(int)


stock = purchases.transform(Stock)
units = stock.agg(Stock.quantity.sum()).sort(Stock.product)
assert units.to_dicts() == [{"product": "Notebook", "quantity": 2}, {"product": "Pen", "quantity": 4}]

explicit = stock.group_by(Stock.product).agg(Stock.quantity.sum()).sort(Stock.product)
assert explicit.to_dicts() == units.to_dicts()
```

### Getting out your data

Use `iter_rows()` to work with individual records. Index a frame with a dimension to get a typed series,
or use `.dataframe` to continue working in Polars.

```python
by_id = {row[Spending.customer_id]: row[Spending.spent_cents] for row in spending.iter_rows()}
assert by_id == {1: 825, 2: 375}

amounts = spending[Spending.spent_cents].to_list()
assert_type(amounts, list[int])
assert sum(amounts) == 1200

report = spending.dataframe
assert_type(report, pl.DataFrame)
```

Call `write_csv()` without a destination to get CSV text. To control the column order and headings,
pass a destination to `write_csv_of` and use `to_out` to choose the output names.

```python
csv_text = spending.write_csv()
assert csv_text.splitlines()[0] == "customer_id,spent_cents"

output = StringIO()
spending.write_csv_of(
    output,
    Spending.customer_id.to_out("Customer ID"),
    Spending.spent_cents.to_out("Total (cents)"),
)
assert output.getvalue().splitlines() == ["Customer ID,Total (cents)", "1,825", "2,375"]
```

## Concepts that are different to Polars

### Expression targets

The type `Expr[Input, Output, Value]` tracks three things. The input shape tells you which columns the
expression can read. The output shape tells you where it can write. The value type describes each result.

For example, `Purchase.quantity` reads and writes an integer on `Purchase`. The comparison
`Purchase.quantity > 1` reads the same column but produces a Boolean. A filter can consume that result
directly. To store it in a frame, choose a Boolean destination.

#### `to`

Use `.to()` to bind an expression to a dimension on a known shape. Use `.alias()` to introduce a new
column by name. Both approaches preserve the value type.

```python
class FlaggedPurchase(Purchase):
    bulk = cb.dimension(bool)


is_bulk = Purchase.quantity > 1
flagged = purchases.transform(FlaggedPurchase, is_bulk.to(FlaggedPurchase.bulk))
local = purchases.with_columns(is_bulk.alias("bulk"))
assert flagged[FlaggedPurchase.bulk].to_list() == local[local.s.bulk].to_list() == [True, False, True]
```

#### `*_out`

Methods such as `cast_out` and `replace_out` let you change the value type. The resulting expression
has no destination column yet. Here the input is a quantity and the output is a text label.

```python
size = Purchase.quantity.replace_out({1: "single"}, str, default="bulk")
labeled = purchases.with_columns(size.alias("size"))
assert labeled[labeled.s.size].to_list() == ["bulk", "single", "bulk"]
```

### `transform`

Use `transform` when a function needs a particular output shape. Like a Polars `select`, it can project a
subset of columns. Like `with_columns`, it can update values at the same time. Colbound takes the column
order from the destination shape.

```python
class Directory(cb.Shape):
    name = cb.dimension(str)
    city = cb.dimension(str)


directory = customers.transform(Directory, Customer.name.str.to_lowercase().to(Directory.name))
expected = customers.dataframe.select(pl.col("name").str.to_lowercase(), pl.col("city"))
assert directory.to_dicts() == expected.to_dicts()
```

#### `*_transform` helpers

The spending report reduced each group to a single amount. To see what each customer bought, use
`group_by_transform` again with a list column. The outer `agg` applies the aggregation to each group.
The inner `Purchase.product.agg()` collects the product names into a list.

```python
class Basket(cb.Shape):
    customer_id = cb.dimension(int)
    products = cb.dimension(cb.list_of(str))


baskets = (
    purchases.group_by_transform(Basket, Purchase.customer_id.to(Basket.customer_id))
    .agg(Purchase.product.agg().to(Basket.products))
    .sort(Basket.customer_id)
)
products = baskets[Basket.products].to_list()
assert_type(products, list[list[str]])
assert products == [["Notebook", "Pen"], ["Pen"]]
```

The two reports now answer different questions about the same purchases. Ada spent 825 cents on notebooks
and a pen. Lin spent 375 cents on pens. Each product appears once per purchase line, regardless of quantity.
