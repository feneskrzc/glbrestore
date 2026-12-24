# Contributing

Bug reports and pull requests are welcome.

```sh
python -m pip install -e ".[preview]" ruff==0.17.8
python -m unittest discover -s tests
ruff check .
```

- Add a test that fails without your change.
- Never weaken a refusal to make a file pass. A wrong UV that looks plausible is worse than an error.
- For bug reports, attach the source and rigged GLB if you may share them, plus the `--report` JSON.
- Please report security problems privately through GitHub's "Report a vulnerability" button.
