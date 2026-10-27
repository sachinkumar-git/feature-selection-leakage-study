"""Test suite. Run with ``python -m unittest discover -s tests -p "test_*.py"``.

Making ``tests`` a package also lets a single module run as
``python -m unittest tests.test_consensus``; the tests directory is put on
``sys.path`` so that their ``helpers`` import resolves in that mode too.
"""

import sys
from pathlib import Path

_TESTS = str(Path(__file__).resolve().parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)
