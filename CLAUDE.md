# Development Workflow

**Always use `uv run`, not python**.

```sh

# 1. Make changes.

# 2. Type check.
uv run ty check

# 3. Run tests.
uv run pytest tests/  # Single suite
uv run pytest tests/<test_file>.py  # Specific file

# 4. Format and lint before committing.
uv run ruff format
uv run ruff check --fix
```

We've bundled common commands into a Makefile for convenience.

```sh
make format     # Format and lint
make type       # Type-check
make check      # make format && make type
make test-fast  # Run tests excluding slow ones
make test       # Run the full test suite
make docs       # Build documentation
```

Before committing Python, run `uv run ruff check` and `uv run ty check` on the
files you changed, once; new errors block the commit. Recipes (`.env`) and
scripts outside `src/` need no type check.

Before creating a PR, run `make check` and `make test`.

When making user-facing changes, add an entry to `docs/source/changelog.rst`
under the "Upcoming version (not yet released)" section using
Added/Changed/Fixed categories. Reference issues with `:issue:\`123\``
(renders as a link to the GitHub issue).

# Commits and PRs

- Put `Fixes #<number>` at the end of the commit message body, not in
  the title.
- PR body should be plain, concise prose. No section headers, checklists,
  or structured templates. Describe the problem, what the change does, and
  any non-obvious tradeoffs. A good PR description reads like a short
  paragraph to a colleague, not a form.
- PR and commit messages are rendered on GitHub, so don't hard-wrap them
  at 88 columns. Let each sentence flow on one line.

Some style guidelines to follow:
- Line length limit is 88 columns. This applies to code, comments, and docstrings.
- Avoid local imports unless they are strictly necessary (e.g. circular imports).
- Tests should follow these principles:
  - Use functions and fixtures; do not use test classes.
  - Favor targeted, efficient tests over exhaustive edge-case coverage.
  - Prefer running individual tests rather than the full test suite to improve iteration speed.

# Training sheets

Every real run of any robot and task publishes its own page in `docs/trainings/<robot>/<task>/`
on origin/main, at launch, every 1000 iterations and at the end
(`src/mjlab/utils/training_doc.py`). `docs/trainings/README.md` lists all runs. Do not write
these pages by hand. Say in plain words what the run changes and why: in the first comment
of its recipe file, or in `MJLAB_TRAIN_NOTE`. A new reward needs a docstring whose first line
is a plain description, or a line in `MEANING`.

# Token economy

Save tokens by default, never at the cost of the quality of the work. One unattended script
per decision, no polling or milestone reports; scripts rather than repeated manual work;
filter outputs before reading them; short replies. Warn the user when a request costs many
tokens and a cheaper way exists (paste text instead of a photo, a command instead of a
render, `/clear` on a new topic).
