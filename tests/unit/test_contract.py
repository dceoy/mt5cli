"""Tests for the :mod:`mt5cli.contract` module."""

from __future__ import annotations

from typing import Protocol

from mt5cli.contract import HistoryClient


def test_protocols_are_defined() -> None:
    """HistoryClient is a structural protocol."""
    assert issubclass(HistoryClient, Protocol)
