"""HTTP client and read-only SQLite mirror for the split-architecture Streamlit UI."""

from __future__ import annotations

import json
import os
import sqlite3
from decimal import Decimal
from typing import Any

import httpx

from bva.db.schema import init_db


class RemoteAPIError(RuntimeError):
    """Raised when a backend HTTP call fails or returns an error status."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RemoteAPIClient:
    """Synchronous HTTP client talking to the FastAPI backend over API_BASE_URL."""

    def __init__(
        self,
        base_url: str,
        *,
        session_id: str | None = None,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        clean_url = base_url.strip().rstrip("/")
        if not clean_url:
            raise ValueError("API_BASE_URL must not be empty.")
        self.base_url = clean_url
        self.session_id = session_id.strip() if session_id and session_id.strip() else None
        self.timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.Client:
        headers: dict[str, str] = {}
        if self.session_id is not None:
            headers["X-BVA-Session"] = self.session_id
        return httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=self.timeout,
            transport=self._transport,
        )

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            with self._client() as client:
                response = client.request(
                    method,
                    path,
                    json=json_body,
                    files=files,
                )
        except httpx.HTTPError as exc:
            raise RemoteAPIError(f"Backend request failed ({method} {path}): {exc}") from exc

        if response.status_code >= 400:
            detail: str | None = None
            try:
                err_data = response.json()
                if isinstance(err_data, dict):
                    raw_detail = err_data.get("detail")
                    if raw_detail is not None:
                        detail = str(raw_detail)
            except ValueError:
                detail = None
            msg = detail or f"HTTP {response.status_code} from {method} {path}"
            raise RemoteAPIError(msg, status_code=response.status_code)

        try:
            data = response.json()
        except ValueError as exc:
            raise RemoteAPIError(
                f"Invalid JSON response from {method} {path}"
            ) from exc
        if not isinstance(data, dict):
            raise RemoteAPIError(
                f"Unexpected JSON payload type from {method} {path}: expected object"
            )
        return data

    def get_snapshot(self) -> dict[str, Any]:
        """Fetch read-only snapshot (items, customers, transactions)."""
        return self._request_json("GET", "/snapshot")

    def create_proposal(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Stage an uncommitted proposal on the backend."""
        return self._request_json("POST", "/proposals", json_body=payload)

    def confirm_proposal(self, proposal_id: str) -> dict[str, Any]:
        """Confirm a pending proposal on the backend."""
        return self._request_json("POST", f"/proposals/{proposal_id}/confirm")

    def cancel_proposal(self, proposal_id: str) -> dict[str, Any]:
        """Cancel a pending proposal on the backend."""
        return self._request_json("POST", f"/proposals/{proposal_id}/cancel")

    def undo_preview(self, source_text: str = "undo") -> dict[str, Any]:
        """Stage an uncommitted undo proposal on the backend."""
        return self._request_json(
            "POST", "/undo/preview", json_body={"source_text": source_text}
        )

    def confirm_undo(self, proposal_id: str) -> dict[str, Any]:
        """Confirm a pending undo proposal on the backend."""
        return self._request_json("POST", f"/undo/{proposal_id}/confirm")

    def cancel_undo(self, proposal_id: str) -> dict[str, Any]:
        """Cancel a pending undo proposal on the backend."""
        return self._request_json("POST", f"/undo/{proposal_id}/cancel")

    def create_item(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a new catalogue item via POST /items."""
        return self._request_json("POST", "/items", json_body=payload)

    def update_stock(self, item_id: int, stock: Decimal | str) -> dict[str, Any]:
        """Update an item's stock quantity via PATCH /items/{item_id}/stock."""
        return self._request_json(
            "PATCH",
            f"/items/{item_id}/stock",
            json_body={"stock": str(stock)},
        )

    def archive_item(self, item_id: int) -> dict[str, Any]:
        """Delete or archive an item via POST /items/{item_id}/archive."""
        return self._request_json("POST", f"/items/{item_id}/archive")

    def transcribe(self, audio_bytes: bytes, *, filename: str) -> dict[str, Any]:
        """Upload recorded audio bytes to POST /transcribe using the exact recorder filename."""
        if not filename or not filename.strip():
            raise ValueError("filename must be provided from the recorder payload.")
        return self._request_json(
            "POST",
            "/transcribe",
            files={"file": (filename, audio_bytes, "application/octet-stream")},
        )


def get_remote_client_from_env(
    *, session_id: str | None = None
) -> RemoteAPIClient | None:
    """Return a RemoteAPIClient when API_BASE_URL is configured, else None (local mode)."""
    base_url = os.environ.get("API_BASE_URL", "").strip()
    if not base_url:
        return None
    return RemoteAPIClient(base_url, session_id=session_id)


def build_mirror_conn(snapshot: dict[str, Any]) -> sqlite3.Connection:
    """Hydrate an ephemeral read-only :memory: SQLite DB from GET /snapshot.

    Exact IDs from the backend snapshot are preserved so parser and resolver
    produce identical item_id and customer_id values.
    """
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_db(conn)

    with conn:
        for item in snapshot.get("items", []):
            conn.execute(
                """
                INSERT INTO items (id, name, aliases, unit, price, stock, reorder_level, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(item["id"]),
                    str(item["name"]),
                    json.dumps(list(item.get("aliases") or [])),
                    str(item["unit"]),
                    int(item["price"]),
                    str(item["stock"]),
                    str(item.get("reorder_level", "0")),
                    1 if item.get("is_active", True) else 0,
                ),
            )

        for cust in snapshot.get("customers", []):
            conn.execute(
                """
                INSERT INTO customers (id, name, aliases, phone)
                VALUES (?, ?, ?, ?);
                """,
                (
                    int(cust["id"]),
                    str(cust["name"]),
                    json.dumps(list(cust.get("aliases") or [])),
                    cust.get("phone"),
                ),
            )

        txs = sorted(snapshot.get("transactions", []), key=lambda t: int(t["id"]))
        for tx in txs:
            conn.execute(
                """
                INSERT INTO transactions (
                    id, timestamp, type, customer_id, total_amount, reverses_id, source_text, confirmed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(tx["id"]),
                    str(tx["timestamp"]),
                    str(tx["type"]),
                    int(tx["customer_id"]) if tx.get("customer_id") is not None else None,
                    int(tx["total_amount"]),
                    int(tx["reverses_id"]) if tx.get("reverses_id") is not None else None,
                    str(tx.get("source_text", "")),
                    str(tx["confirmed_at"]),
                ),
            )
            for line in tx.get("lines", []):
                conn.execute(
                    """
                    INSERT INTO transaction_lines (
                        id, transaction_id, item_id, quantity, unit_price, line_total
                    )
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        int(line["id"]),
                        int(line["transaction_id"]),
                        int(line["item_id"]),
                        str(line["quantity"]),
                        int(line["unit_price"]),
                        int(line["line_total"]),
                    ),
                )

    return conn
