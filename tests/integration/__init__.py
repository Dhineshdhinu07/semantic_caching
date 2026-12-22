"""Tests that need real infrastructure.

Everything in this package is marked ``integration`` and skips cleanly when the
service it needs is not running, so ``pytest -m "not integration"`` stays the default
and a developer without Docker is never blocked.
"""
