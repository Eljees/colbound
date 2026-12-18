"""Run and type-check this file outside the checkout against the installed wheel."""

from importlib.resources import files
from typing import assert_type

import colbound as cb


class Person(cb.Shape):
    age = cb.dimension(int)


assert files(cb).joinpath("py.typed").is_file()
people = cb.DataFrame(Person, (Person.age.set_all([42]),))
assert_type(people, cb.DataFrame[Person])
ages = people[Person.age].to_list()
assert_type(ages, list[int])
assert ages == [42]

# Exercise the imports between expressions, rows, series and frames.
age_next_year = cb.projection(Person).struct().struct.map_rows_to(lambda row: row[Person.age] + 1, Person.age)
assert people.lazy().with_columns(age_next_year).collect()[Person.age].to_list() == [43]
assert people.with_columns(people[Person.age].to(Person.age))[Person.age].to_list() == ages

assert_type(Person.age + 1, cb.EndoExpr[Person, int])
repeated = Person.age.count().over(Person.age).gt(1)
assert_type(repeated, cb.MesoExpr[Person, bool])
assert people[repeated].to_list() == [False]

updated = people.with_columns((Person.age + 1).alias("next_age"), Person.age.cast_out(str).alias("label"))
assert_type(updated[updated.s.age].to_list(), list[int])
assert_type(updated[updated.s.next_age].to_list(), list[int])
assert_type(updated[updated.s.label].to_list(), list[str])
assert updated.to_dicts() == [{"age": 42, "next_age": 43, "label": "42"}]

history = people.with_columns(cb.concat_list((Person.age, 43)).alias("ages"))
assert_type(history[history.s.ages].to_list(), list[list[int]])
assert history[history.s.ages].to_list() == [[42, 43]]
