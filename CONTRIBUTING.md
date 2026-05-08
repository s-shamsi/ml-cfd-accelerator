# Contributing

Thank you for your interest in contributing to ml-cfd-accelerator!

## Setup

```bash
git clone https://github.com/your-username/ml-cfd-accelerator.git
cd ml-cfd-accelerator
pip install -e ".[dev]"
```

## Running tests

```bash
# Fast: stdlib unittest runner (no extra deps)
python run_tests.py

# If pytest is installed:
pytest tests/ -v
```

All 41 tests must pass before submitting a pull request.

## Code style

- Pure NumPy/SciPy — no PyTorch/JAX/TensorFlow in `src/`
- Type hints on all public functions
- Docstrings on all classes and public methods, citing paper sections where relevant
- New numerical methods should include a unit test with a known analytical solution

## Adding a new correction model

1. Create `src/models/my_model.py` with a class implementing `__call__(u, v) -> (body_force, nu_eff)`
2. Export it from `src/models/__init__.py`
3. Add tests in `run_tests.py` checking output shapes, finite values, and solver integration
4. Document the paper reference in the class docstring

## Reporting bugs

Open a GitHub issue with:
- Python and NumPy/SciPy version
- Minimal code to reproduce
- Expected vs actual behaviour
