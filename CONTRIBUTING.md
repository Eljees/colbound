# Contributing to Colbound

Thanks for helping improve Colbound. Fixing a typo, adding a small example, and reporting a type inference
problem are all useful ways to contribute.

## Get started

From the repository root, use uv to create the development environment with the Python version in
[`.python-version`](.python-version).

```sh
uv sync --locked
```

While you work, start with the check closest to your change. [Before you commit](#before-you-commit),
run the standard checks and any additional checks that apply to your changes.

| If you change… | Try this first |
| --- | --- |
| Markdown text | `uv run --no-sync rumdl check .` |
| A documentation page or API docstring | `uv run --no-sync zensical build --clean --strict` |
| TOML configuration | `uv run --no-sync tombi format --check` |
| DataFrame behavior | `uv run --no-sync pytest tests/test_frame.py` |
| A public type or signature | `uv run --no-sync ty check` |
| Dependencies | [Review dependencies and licenses](#review-dependencies-and-licenses) |

## Working with Colbound

When you change an operation, check both the values Polars produces and the types callers see.
For example, adding a column should preserve the existing columns and expose the new column through the
frame's shape. This example checks both parts of that contract.

```python
from typing import assert_type

import colbound as cb


class Person(cb.Shape):
    age = cb.dimension(int)


people = cb.DataFrame(Person, (Person.age.set_all([42]),))
updated = people.with_columns((Person.age + 1).alias("next_age"))

assert_type(updated[updated.s.age].to_list(), list[int])
assert_type(updated[updated.s.next_age].to_list(), list[int])
assert updated.to_dicts() == [{"age": 42, "next_age": 43}]
```

Use `assert_type()` in tests to capture the inference you expect from a public API. If an operation supports
both eager and lazy frames, compare the eager result with the result of calling `collect()` on the lazy frame.
See [the wheel test](tests/wheel_consumer.py) for examples that exercise the installed package.

## Format configuration and documentation

Run `uv run --no-sync tombi format` to format TOML files. Wrap Markdown prose at 120 characters and preserve
line breaks in code blocks. After running `uv run --no-sync rumdl fmt .`, review headings, lists, and code examples.

The documentation home page includes the `intro` and `guide` sections of the [README](README.md).
Keep the snippet markers in place when editing those sections. If you rename a heading, check the anchors in
[the home page](docs/index.md) and the links in [Getting Started](docs/getting%20started.md).

## Resolve diagnostics

Ruff uses stable formatting and enables individual preview lint rules by their full codes.
Check for changes to existing diagnostics when upgrading Ruff.

Both warnings and errors from ty fail the checks. If a third-party type fails to resolve, check the Python
environment, dependency versions, and type declarations. Fix the underlying problem where possible.
Avoid using `Any`, `cast()`, or weaker settings to silence diagnostics.

### Explain suppressions

Limit each suppression to the affected statement, name the rule, and explain why the code needs an exception.
These examples come from [the expression API](src/colbound/expr.py).

Ruff flags `format` because it shadows a Python built-in. Renaming it would break calls such as
`column.str.to_date(format="%Y-%m-%d")`. Put the suppression immediately above the signature.

```python
# ruff: ignore[A002]  # Preserve the public format= keyword.
def to_date(self, format: str, *, strict: bool = True) -> MesoExpr[S, datetime.date]:
    return IntermediateExpr(self.expr.expr.str.to_date(format, strict=strict))
```

A standalone Ruff suppression applies to the next logical line, including a multiline signature.
An inline suppression applies only to that physical line. For a multiline docstring, put the suppression after
the closing quotes.

ty flags `Expr.__eq__` because its signature differs from `object.__eq__`. Colbound accepts compatible operands
and builds a Boolean expression that a frame can evaluate row by row. Returning a single `bool` would break
filters such as `people.filter(Person.age == 42)`. Place the ty suppression on the line with the diagnostic.

```python
def __eq__[SA: Shape](  # ty: ignore[incompatible-method-override]  # Elementwise comparison returns an expression.
    self, other: ExoExpr[SA, _T] | _T
) -> MesoExpr[Intersection[_S_contra, SA], bool]:
    return self.eq(other)
```

Review the scope and rationale of every suppression. Remove obsolete ones and avoid file-wide exceptions for
individual diagnostics.

## Write documentation and comments

Use American English and consistent names for Colbound, Polars, and their APIs. Capitalize the first word of
each summary and end it with a period. Use backticks for identifiers such as `DataFrame` and `Shape`.

- Describe the purpose of a module or class. For a property, describe its value with a noun phrase.
- Start function and method summaries with an imperative verb such as *Return* or *Select*.
- Use Google-style docstrings. Document arguments, return values, yielded values, and exceptions raised explicitly.
  Include exceptions from underlying calls when callers need to handle them. Explain the purpose and limitations
  of interfaces that agents can call.
- Explain the reason for a constraint or a surprising implementation choice in a comment.
  For example, frames with the same shape can have different column orders.
- Address the reader directly in tutorials. Keep API descriptions focused on observable behavior.

## Test behavior

Prefer real Polars objects. Use a lightweight fake when necessary and reserve mocks for cases that are hard to
reproduce otherwise. Avoid mocking implementation details or third-party types. Test the behavior Colbound adds.

Add a regression test that fails before the fix. Use Hypothesis for invariants or large combinations of inputs.
Keep tests reproducible and independent of execution order and local state. Investigate failures before retrying.
Never hide a failure by skipping a test or weakening an assertion.

Focus on core operations, boundary conditions, error handling, and security-sensitive paths.
CI includes branch coverage in the job summary. Use 75% to 90% as a reference range. Review gaps if coverage
drops sharply or falls below 60%. There is no mandatory threshold. Avoid excluding code to inflate coverage.

## Protect data

Keep credentials out of source code. Use a cryptographically secure generator for security-sensitive random values.
Validate external input before passing it to another program. Tests require authorization to access production
systems, production data, or external services. Follow the [security policy](SECURITY.md) to report vulnerabilities.

## Review dependencies and licenses

Update the lockfile when dependencies change. Audit the locked versions, sync the development environment,
and check the licenses of the installed packages.

```sh
uv audit --locked
uv sync --locked
uv run --no-sync license-audit check
```

Upgrade or replace vulnerable packages where possible. If no fix is available, assess the risk before adding
a temporary exception to `tool.uv.audit.ignore-until-fixed` in `pyproject.toml`. Document its scope and rationale
next to the entry. Remove the exception when a fix becomes available.

The license check allows permissive licenses by default and fails on unknown licenses. Verify the license before
correcting inaccurate metadata in `tool.license-audit.overrides` and cite the evidence for the correction.
Assess how Colbound uses and distributes each copyleft dependency. Record the reason for each approved exception
in `tool.license-audit.ignored-packages`. Reassess it when the license or the package's role changes.

CI checks runtime licenses separately in the environment where it installs the wheel. Development exceptions
do not apply to this check.

Preserve Colbound's [MIT license](LICENSE) and the notices for [Typol](licenses/typol.txt) and
[Polars](licenses/polars.txt).

## Before you commit

Keep each commit focused on one complete change. Include the relevant implementation, tests, and documentation
together so that each commit builds and runs on its own.

### Standard checks

Run these checks from the repository root before every commit.

```sh
uv sync --locked
uv run --no-sync ruff format --check
uv run --no-sync tombi format --check
uv run --no-sync ruff check
uv run --no-sync rumdl check .
uv run --no-sync ty check
uv run --no-sync pytest --cov
uv run --no-sync zensical build --clean --strict
```

### Additional checks

- If you change dependencies, run the [dependency and license checks](#review-dependencies-and-licenses).
- If you change types, dependencies, or packaging, repeat the compatibility and wheel steps in
  [CI](.github/workflows/ci.yaml). These steps run ty and pytest against the oldest supported Polars version
  and verify imports and type inference outside the checkout.

See [`pyproject.toml`](pyproject.toml) for the supported Python and Polars versions.

## Commit messages and history

Follow Conventional Commits. Use an imperative summary and an optional scope. Common types include `feat`, `fix`,
`docs`, `refactor`, `test`, `chore`, and `ci`. Explain the motivation in the body when useful and reference related
issues in the footer.

If you reorganize your commits before merging, verify that each resulting commit still passes the checks.
Get the original author's permission before rewriting someone else's work.
When updating published history, verify the remote commit and pass its expected ID to `--force-with-lease`.
