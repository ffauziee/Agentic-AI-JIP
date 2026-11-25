"""Test suite package.

The marker file keeps ``from tests.unit_tests...`` imports resolvable no matter
how pytest is started. Without it, ``tests`` is only a namespace directory:
pytest then prepends ``tests/`` itself to ``sys.path``, so the console script
``pytest`` cannot import the ``tests`` package and collection fails (exit code
2). ``python -m pytest`` masked the problem locally because it also prepends the
current directory.
"""
