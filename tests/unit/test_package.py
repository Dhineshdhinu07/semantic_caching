"""Smoke test: the package imports and exposes a version."""

import semcache


def test_version_is_exposed() -> None:
    assert semcache.__version__
    assert semcache.__version__.count(".") == 2
