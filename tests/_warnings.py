"""Turn warnings into errors in a test, except JAX's persistent compilation cache warnings."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager

JAX_CACHE_WARNING = r"Error (reading|writing) persistent compilation cache entry"
"""JAX warns with this when it cannot read or write the persistent compilation cache, for example
when another pytest-xdist worker holds the cache's file lock too long (issue #239). A missed cache
entry only costs a recompilation, so tests that turn warnings into errors ignore it."""


@contextmanager
def warnings_as_errors() -> Iterator[None]:
    """Raise every warning in the block as an error, but ignore JAX's compilation cache warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=JAX_CACHE_WARNING, category=UserWarning)
        yield
