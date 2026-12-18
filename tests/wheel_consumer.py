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
