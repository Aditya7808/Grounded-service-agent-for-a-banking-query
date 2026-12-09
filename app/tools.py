"""Fixed-contract tool implementations matching data/tools.md."""

from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path
from typing import Any

from app.config import ACCOUNTS_FILE, SERVICE_REQUEST_QUEUES


class CustomerNotFound(Exception):
    """Raised when customer_id does not exist in accounts.json."""


class UpstreamTimeout(Exception):
    """Simulated upstream timeout (~1 in 12 calls) from get_account_state."""


class InvalidCategory(Exception):
    """Raised when raise_service_request receives a category not in POL-SVC-006."""


class ToolRuntime:
    """Encapsulates tool execution with configurable latency/timeout for testing."""

    def __init__(
        self,
        accounts_path: Path = ACCOUNTS_FILE,
        simulated_latency_s: float = 0.4,
        timeout_probability: float = 1.0 / 12.0,
        rng: random.Random | None = None,
    ) -> None:
        self.accounts_path = accounts_path
        self.simulated_latency_s = simulated_latency_s
        self.timeout_probability = timeout_probability
        self._rng = rng or random.Random()
        self._accounts_cache: dict[str, dict[str, Any]] | None = None

    def _load_accounts(self) -> dict[str, dict[str, Any]]:
        if self._accounts_cache is None:
            with self.accounts_path.open("r", encoding="utf-8") as f:
                self._accounts_cache = json.load(f)
        return self._accounts_cache

    def get_account_state(self, customer_id: str) -> dict[str, Any]:
        """Return the account record for customer_id after simulated 400ms latency.

        Raises:
            UpstreamTimeout: Deliberately raised on ~1 in 12 calls.
            CustomerNotFound: If customer_id is not in accounts.json.
        """
        if self.simulated_latency_s > 0:
            time.sleep(self.simulated_latency_s)

        if self._rng.random() < self.timeout_probability:
            raise UpstreamTimeout(
                f"Upstream account service timed out while fetching {customer_id}"
            )

        accounts = self._load_accounts()
        if customer_id not in accounts:
            raise CustomerNotFound(f"Customer '{customer_id}' not found")

        return dict(accounts[customer_id])

    def raise_service_request(
        self, customer_id: str, category: str, summary: str
    ) -> dict[str, Any]:
        """Create a service request for a recognised POL-SVC-006 queue.

        Raises:
            InvalidCategory: If category is not one of the POL-SVC-006 queues.
        """
        if category not in SERVICE_REQUEST_QUEUES:
            valid = ", ".join(sorted(SERVICE_REQUEST_QUEUES.keys()))
            raise InvalidCategory(
                f"Unrecognised category '{category}'. Must be one of: {valid}"
            )

        request_id = f"SR-{uuid.uuid4().hex[:8].upper()}"
        return {
            "request_id": request_id,
            "queue": category,
            "sla_hours": SERVICE_REQUEST_QUEUES[category],
        }


# Default module-level runtime and contract functions
_default_runtime = ToolRuntime()


def get_account_state(customer_id: str) -> dict[str, Any]:
    """Contract function: fetch customer account state from accounts.json."""
    return _default_runtime.get_account_state(customer_id)


def raise_service_request(
    customer_id: str, category: str, summary: str
) -> dict[str, Any]:
    """Contract function: raise a service request in a valid POL-SVC-006 queue."""
    return _default_runtime.raise_service_request(customer_id, category, summary)
