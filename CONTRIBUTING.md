# Contributing

Bug reports and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/I-Halder/optimize-llm-judge
cd optimize-llm-judge
pip install -e ".[dev]"
```

## Checks

```bash
pytest -q                       # unit tests, including the README's code, commands and configs
ruff check src tests scripts    # lint
optimize-llm-judge demo         # offline end-to-end run
```

## Guidelines

* Every bug fix comes with a regression test; `tests/test_regressions.py` collects them.
* The estimators are exact. Changes to `estimators.py` or `selection.py` must keep the comparisons with brute-force enumeration in `tests/test_estimators.py` passing.
* The model-server client (`backends.py`) uses only the standard library; please keep it that way.
* If you change a command, a flag or a config key, update the README; `tests/test_readme.py` runs its code and configs.
* The end-to-end validation in `scripts/validation/` needs GPUs and is not part of CI. `local_dryrun.py` runs its code paths offline.

## Reporting issues

Please include the version (`optimize-llm-judge --version`), the command or code you ran, and the config with any API keys removed.
