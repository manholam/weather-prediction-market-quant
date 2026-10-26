"""Minimal HTTP helpers shared by the live fetchers (injectable for offline tests)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import requests

TIMEOUT_S = 60
USER_AGENT = "weather-pm-quant/0.1 (research)"

#: ``get(url, params) -> response`` -- ``requests.get``-compatible, replaced by fakes in tests.
Getter = Callable[[str, Mapping[str, Any] | None], requests.Response]


def default_get(url: str, params: Mapping[str, Any] | None = None) -> requests.Response:
    """GET ``url`` with a timeout and raise on HTTP errors."""
    resp = requests.get(url, params=params, timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return resp
