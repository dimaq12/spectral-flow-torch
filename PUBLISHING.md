# Publishing `sftransform`

PyPI package name: `sftransform`

Python import name:

```bash
python3 -c "import sft_torch; print(sft_torch.__version__)"
```

Repository:

```text
https://github.com/dimaq12/spectral-flow-torch
```

## Release Checklist

Run the validation suite:

```bash
python3 -m pytest
python3 -m sft_torch.bench core --json
python3 -m sft_torch.bench graph --n 8 --k 3 --batch 4 --json
python3 -m sft_torch.bench tail --n 64 --k 8 --json
python3 -m sft_torch.bench nonhermitian --n 6 --k 3 --batch 4 --dtype float32 --json
```

Build the distribution:

```bash
rm -rf dist build *.egg-info
python3 -m pip install -U build twine
python3 -m build
python3 -m twine check dist/*
```

Upload to PyPI using a token from `~/.pypirc`, keyring, or environment:

```bash
python3 -m twine upload dist/*
```

If using an environment token:

```bash
TWINE_USERNAME=__token__ TWINE_PASSWORD="$PYPI_API_TOKEN" python3 -m twine upload dist/*
```

Verify a clean install:

```bash
python3 -m pip install -U sftransform
python3 -c "import sft_torch; print(sft_torch.__version__)"
sftransform-bench core --json
```

## Notes

- Do not commit PyPI tokens, `.pypirc`, build artifacts, or local virtualenvs.
- `dist/`, `build/`, and `*.egg-info/` are intentionally ignored.
- The package metadata lives in `pyproject.toml`.
- The source import remains `sft_torch` even though the PyPI package is named
  `sftransform`.
