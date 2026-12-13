---
tags:
  - Coding
  - Python
  - Foundational
---

# 01 Coding & Software Engineering Practices

## The Canonical 3
* **[The Missing Semester of Your CS Education (MIT)](https://missing.csail.mit.edu/)** — `Course` | `Foundational` — Essential command-line, Git, Vim, and shell scripting fluency.
* **[Fluent Python — Luciano Ramalho](https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/)** — `Book` | `Intermediate` — Deep mastery of Python data structures, generators, decorators, and typing.
* **[R for Data Science (2e) — Hadley Wickham](https://r4ds.hadley.nz/)** — `Book` | `Foundational` — Clean tidyverse workflows for data transformation and visualization.

## Quick-Reference Git & Testing Commands
```bash
# Interactive staging and clean feature branch workflow
git switch -c feat/add-model-pipeline
git add -p
pytest -v --cov=src tests/
```

## References & Further Reading
* [Pytest Official Documentation](https://docs.pytest.org/)
* [Ruff Python Linter & Formatter](https://docs.astral.sh/ruff/)
* [The Hitchhiker's Guide to Python](https://docs.python-guide.org/)
