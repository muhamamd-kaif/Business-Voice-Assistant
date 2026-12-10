"""Offline Phase 2 UI client & mirror tests using httpx.MockTransport."""

from __future__ import annotations

import json
from contextlib import closing

import httpx
import pytest

from bva.mcp_server.tools import UndoProposalStore
from bva.services import ProposalStore
from bva.ui.handlers import (
    add_stock_item_ui,
    cancel_ui_proposal,
    cancel_ui_undo,
    confirm_ui_proposal,
    confirm_ui_undo,
    delete_stock_item_ui,
    get_balances_view,
    process_command,
    process_command_agent,
    transcribe_audio,
    update_stock_quantity_ui,
)
from bva.ui.remote import (
    RemoteAPIClient,
    RemoteAPIError,
    build_mirror_conn,
    get_remote_client_from_env,
)


def _sample_snapshot() -> dict:
    return {
        "items": [
            {
                "id": 42,
                "name": "chawal",
                "aliases": ["rice"],
                "unit": "kg",
                "price": 280,
                "stock": "50",
                "reorder_level": "10",
                "is_active": True,
            },
            {
                "id": 43,
                "name": "doodh",
                "aliases": ["milk"],
                "unit": "litre",
                "price": 260,
                "stock": "24",
                "reorder_level": "6",
                "is_active": True,
            },
        ],
        "customers": [
            {
                "id": 77,
                "name": "Ali Raza",
                "aliases": ["Ali"],
                "phone": "0300-1234567",
            }
        ],
        "transactions": [
            {
                "id": 101,
                "timestamp": "2026-12-10T05:00:00Z",
                "type": "credit_sale",
                "customer_id": 77,
                "total_amount": 280,
                "reverses_id": None,
                "source_text": "Ali ko 1 kg chawal udhaar",
                "confirmed_at": "2026-12-10T05:00:05Z",
                "lines": [
                    {
                        "id": 201,
                        "transaction_id": 101,
                        "item_id": 42,
                        "quantity": "1",
                        "unit_price": 280,
                        "line_total": 280,
                    }
                ],
            }
        ],
    }


def test_mirror_ids_round_trip_to_remote_proposal_and_confirm_cancel() -> None:
    recorded_calls: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded_calls.append((request.method, request.url.path, body))

        if request.method == "GET" and request.url.path == "/snapshot":
            return httpx.Response(200, json=_sample_snapshot())
        if request.method == "POST" and request.url.path == "/proposals":
            assert body is not None
            assert body["type"] == "credit_sale"
            assert body["customer_id"] == 77
            assert body["lines"] == [
                {"item_id": 42, "quantity": "2", "unit": "kg"}
            ]
            return httpx.Response(
                201,
                json={
                    "proposal_id": "prop_remote_1",
                    "type": "credit_sale",
                    "customer_id": 77,
                    "customer_name": "Ali Raza",
                    "pending_customer_name": None,
                    "pending_customer_phone": None,
                    "lines": [
                        {
                            "item_id": 42,
                            "item_name": "chawal",
                            "unit": "kg",
                            "quantity": "2",
                            "unit_price": 280,
                            "line_total": 560,
                        }
                    ],
                    "total_amount": 560,
                    "source_text": body["source_text"],
                    "status": "pending",
                    "created_at": "2026-12-10T06:00:00Z",
                    "expires_at": "2026-12-10T06:05:00Z",
                    "transaction_id": None,
                },
            )
        if request.method == "POST" and request.url.path == "/proposals/prop_remote_1/confirm":
            return httpx.Response(
                200,
                json={
                    "proposal": {
                        "proposal_id": "prop_remote_1",
                        "type": "credit_sale",
                        "customer_id": 77,
                        "customer_name": "Ali Raza",
                        "pending_customer_name": None,
                        "pending_customer_phone": None,
                        "lines": [],
                        "total_amount": 560,
                        "source_text": "Ali ko 2 kg chawal udhaar",
                        "status": "confirmed",
                        "created_at": "2026-12-10T06:00:00Z",
                        "expires_at": "2026-12-10T06:05:00Z",
                        "transaction_id": 102,
                    },
                    "transaction": {
                        "id": 102,
                        "timestamp": "2026-12-10T06:00:10Z",
                        "type": "credit_sale",
                        "customer_id": 77,
                        "total_amount": 560,
                        "reverses_id": None,
                        "source_text": "Ali ko 2 kg chawal udhaar",
                        "confirmed_at": "2026-12-10T06:00:10Z",
                        "lines": [],
                    },
                    "low_stock_warnings": [],
                },
            )
        if request.method == "POST" and request.url.path == "/proposals/prop_remote_1/cancel":
            return httpx.Response(
                200,
                json={
                    "proposal_id": "prop_remote_1",
                    "type": "credit_sale",
                    "customer_id": 77,
                    "customer_name": "Ali Raza",
                    "pending_customer_name": None,
                    "pending_customer_phone": None,
                    "lines": [],
                    "total_amount": 560,
                    "source_text": "",
                    "status": "cancelled",
                    "created_at": "2026-12-10T06:00:00Z",
                    "expires_at": "2026-12-10T06:05:00Z",
                    "transaction_id": None,
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    client = RemoteAPIClient(
        "http://testserver", transport=httpx.MockTransport(handler)
    )
    snapshot = client.get_snapshot()
    with closing(build_mirror_conn(snapshot)) as mirror_conn:
        balances = get_balances_view(mirror_conn)
        assert len(balances) == 1
        assert balances[0].customer_id == 77
        assert balances[0].balance == 280

        store = ProposalStore()
        res = process_command(
            mirror_conn,
            store,
            "Ali ko 2 kilo chawal udhaar",
            selected_customer_id=77,
            remote_client=client,
        )
        assert res.error is None
        assert res.proposal is not None
        assert res.proposal.proposal_id == "prop_remote_1"
        assert res.proposal.customer_id == 77
        assert res.proposal.lines[0].item_id == 42
        # Mirror DB transactions count remains 1 before confirm
        assert (
            mirror_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
            == 1
        )

        conf = confirm_ui_proposal(
            mirror_conn, store, "prop_remote_1", remote_client=client
        )
        assert conf.ok is True
        assert conf.result is not None
        assert conf.result.transaction_result.transaction.id == 102

        canc = cancel_ui_proposal(store, "prop_remote_1", remote_client=client)
        assert canc.ok is True
        assert canc.proposal is not None
        assert canc.proposal.status == "cancelled"


def test_remote_undo_preview_confirm_cancel_stock_and_transcribe() -> None:
    calls: list[tuple[str, str]] = []
    uploaded_filenames: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/undo/preview":
            return httpx.Response(
                201,
                json={
                    "proposal_id": "undo_1",
                    "status": "pending",
                    "source_text": "undo",
                    "created_at": "2026-12-10T06:00:00Z",
                    "expires_at": "2026-12-10T06:05:00Z",
                    "transaction_id": None,
                },
            )
        if request.method == "POST" and request.url.path == "/undo/undo_1/confirm":
            return httpx.Response(
                200,
                json={
                    "transaction": {
                        "id": 103,
                        "timestamp": "2026-12-10T06:01:00Z",
                        "type": "reversal",
                        "customer_id": 77,
                        "total_amount": 280,
                        "reverses_id": 101,
                        "source_text": "undo",
                        "confirmed_at": "2026-12-10T06:01:00Z",
                        "lines": [],
                    }
                },
            )
        if request.method == "POST" and request.url.path == "/undo/undo_1/cancel":
            return httpx.Response(
                200,
                json={
                    "proposal_id": "undo_1",
                    "status": "cancelled",
                    "source_text": "undo",
                    "created_at": "2026-12-10T06:00:00Z",
                    "expires_at": "2026-12-10T06:05:00Z",
                    "transaction_id": None,
                },
            )
        if request.method == "POST" and request.url.path == "/items":
            return httpx.Response(
                201,
                json={
                    "id": 50,
                    "name": "namak",
                    "aliases": [],
                    "unit": "packet",
                    "price": 60,
                    "stock": "10",
                    "reorder_level": "0",
                    "is_active": True,
                },
            )
        if request.method == "PATCH" and request.url.path == "/items/42/stock":
            return httpx.Response(
                200,
                json={
                    "id": 42,
                    "name": "chawal",
                    "aliases": ["rice"],
                    "unit": "kg",
                    "price": 280,
                    "stock": "80",
                    "reorder_level": "10",
                    "is_active": True,
                },
            )
        if request.method == "POST" and request.url.path == "/items/42/archive":
            return httpx.Response(
                200,
                json={
                    "action": "archived",
                    "item": {
                        "id": 42,
                        "name": "chawal",
                        "aliases": ["rice"],
                        "unit": "kg",
                        "price": 280,
                        "stock": "80",
                        "reorder_level": "10",
                        "is_active": False,
                    },
                },
            )
        if request.method == "POST" and request.url.path == "/transcribe":
            raw_disp = request.content.decode("latin1")
            if 'filename="voice_note.ogg"' in raw_disp:
                uploaded_filenames.append("voice_note.ogg")
            return httpx.Response(
                200,
                json={"ok": True, "transcript": "Ali ko 1 kilo chawal udhaar", "error": None},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    client = RemoteAPIClient(
        "http://testserver", transport=httpx.MockTransport(handler)
    )
    with closing(build_mirror_conn(_sample_snapshot())) as mirror_conn:
        store = ProposalStore()
        undo_store = UndoProposalStore()

        undo_res = process_command_agent(
            mirror_conn,
            store,
            undo_store,
            "undo",
            llm_client=None,
            remote_client=client,
        )
        assert undo_res.error is None
        assert undo_res.undo_proposal is not None
        assert undo_res.undo_proposal.proposal_id == "undo_1"

        conf_undo = confirm_ui_undo(
            mirror_conn, undo_store, "undo_1", remote_client=client
        )
        assert conf_undo.ok is True
        assert conf_undo.result is not None
        assert conf_undo.result.transaction.reverses_id == 101

        canc_undo = cancel_ui_undo(undo_store, "undo_1", remote_client=client)
        assert canc_undo.ok is True

        add_res = add_stock_item_ui(
            mirror_conn, name="namak", unit="packet", price=60, stock="10", remote_client=client
        )
        assert add_res.ok is True and add_res.action == "added"

        upd_res = update_stock_quantity_ui(
            mirror_conn, item_id=42, new_stock="80", remote_client=client
        )
        assert upd_res.ok is True and upd_res.action == "updated"

        arch_res = delete_stock_item_ui(mirror_conn, item_id=42, remote_client=client)
        assert arch_res.ok is True and arch_res.action == "archived"

        tr_res = transcribe_audio(
            mirror_conn,
            b"fake-ogg-audio",
            None,
            filename="voice_note.ogg",
            remote_client=client,
        )
        assert tr_res.ok is True
        assert tr_res.transcript == "Ali ko 1 kilo chawal udhaar"
        assert uploaded_filenames == ["voice_note.ogg"]

    assert ("POST", "/undo/preview") in calls


def test_remote_client_errors_and_env_helper(monkeypatch) -> None:
    monkeypatch.delenv("API_BASE_URL", raising=False)
    assert get_remote_client_from_env() is None

    monkeypatch.setenv("API_BASE_URL", "https://api.example.com/")
    env_client = get_remote_client_from_env()
    assert env_client is not None
    assert env_client.base_url == "https://api.example.com"

    def err_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/snapshot":
            return httpx.Response(503, json={"detail": "Backend down"})
        raise httpx.ConnectError("connection refused", request=request)

    client = RemoteAPIClient(
        "http://testserver", transport=httpx.MockTransport(err_handler)
    )
    with pytest.raises(RemoteAPIError, match="Backend down"):
        client.get_snapshot()

    with pytest.raises(RemoteAPIError, match="Backend request failed"):
        client.archive_item(1)

    with pytest.raises(ValueError, match="filename"):
        client.transcribe(b"abc", filename="")


def test_remote_client_sends_x_bva_session_header(monkeypatch) -> None:
    seen_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-BVA-Session"))
        return httpx.Response(200, json=_sample_snapshot())

    client = RemoteAPIClient(
        "http://testserver",
        session_id="shop_xyz_999",
        transport=httpx.MockTransport(handler),
    )
    client.get_snapshot()
    assert seen_headers == ["shop_xyz_999"]

    monkeypatch.setenv("API_BASE_URL", "http://testserver")
    env_client = get_remote_client_from_env(session_id="shop_env_888")
    assert env_client is not None
    assert env_client.session_id == "shop_env_888"


def test_unknown_customer_save_shows_preview_with_new_customer_name_and_no_row_until_confirm() -> None:
    from bva.llm import FakeLLMClient

    snap = _sample_snapshot()
    snap["customers"] = []
    snap["transactions"] = []
    proposal_bodies: list[dict] = []
    confirmed_ids: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/proposals":
            body = json.loads(request.content.decode("utf-8"))
            proposal_bodies.append(body)
            return httpx.Response(
                201,
                json={
                    "proposal_id": "prop_new_ali",
                    "type": "credit_sale",
                    "customer_id": None,
                    "customer_name": None,
                    "pending_customer_name": body["new_customer_name"],
                    "pending_customer_phone": body.get("new_customer_phone"),
                    "lines": [
                        {
                            "item_id": 42,
                            "item_name": "chawal",
                            "unit": "kg",
                            "quantity": "2",
                            "unit_price": 280,
                            "line_total": 560,
                        }
                    ],
                    "total_amount": 560,
                    "source_text": body["source_text"],
                    "status": "pending",
                    "created_at": "2026-12-10T06:00:00Z",
                    "expires_at": "2026-12-10T06:05:00Z",
                    "transaction_id": None,
                },
            )
        if request.method == "POST" and request.url.path == "/proposals/prop_new_ali/confirm":
            confirmed_ids.append("prop_new_ali")
            return httpx.Response(
                200,
                json={
                    "proposal": {
                        "proposal_id": "prop_new_ali",
                        "type": "credit_sale",
                        "customer_id": 1,
                        "customer_name": "Ali",
                        "pending_customer_name": "Ali",
                        "pending_customer_phone": "0300-1234567",
                        "lines": [],
                        "total_amount": 560,
                        "source_text": "Ali ko 2 kilo chawal udhaar",
                        "status": "confirmed",
                        "created_at": "2026-12-10T06:00:00Z",
                        "expires_at": "2026-12-10T06:05:00Z",
                        "transaction_id": 1,
                    },
                    "transaction": {
                        "id": 1,
                        "timestamp": "2026-12-10T06:00:10Z",
                        "type": "credit_sale",
                        "customer_id": 1,
                        "total_amount": 560,
                        "reverses_id": None,
                        "source_text": "Ali ko 2 kilo chawal udhaar",
                        "confirmed_at": "2026-12-10T06:00:10Z",
                        "lines": [],
                    },
                    "low_stock_warnings": [],
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    fake_llm = FakeLLMClient(
        default_response={
            "intent": "credit_sale",
            "customer_name": "Ali",
            "items": [{"name": "chawal", "quantity": 2, "unit": "kg"}],
            "amount": None,
            "missing_slots": [],
            "questions": [],
        }
    )
    client = RemoteAPIClient(
        "http://testserver", transport=httpx.MockTransport(handler)
    )
    with closing(build_mirror_conn(snap)) as mirror_conn:
        store = ProposalStore()
        undo_store = UndoProposalStore()

        # Step 1: Initial Process asks unknown-customer question (no proposal yet)
        initial = process_command_agent(
            mirror_conn,
            store,
            undo_store,
            "Ali ko 2 kilo chawal udhaar",
            llm_client=fake_llm,
            allow_new_customer=False,
            disambiguate_existing_customer=True,
            remote_client=client,
        )
        assert initial.proposal is None
        assert initial.parsed.customer_name is not None
        assert initial.parsed.customer_name.lower() == "ali"
        assert proposal_bodies == []
        assert mirror_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 0

        # Step 2: Save with name+phone stages one preview with new_customer_name (no customer_id)
        saved = process_command_agent(
            mirror_conn,
            store,
            undo_store,
            "Ali ko 2 kilo chawal udhaar",
            llm_client=fake_llm,
            allow_new_customer=False,
            disambiguate_existing_customer=True,
            create_new_customer_name="Ali",
            new_customer_phone="0300-1234567",
            remote_client=client,
        )
        assert saved.error is None
        assert saved.proposal is not None
        assert saved.proposal.status == "pending"
        assert saved.proposal.pending_customer_name == "Ali"
        assert saved.proposal.pending_customer_phone == "0300-1234567"
        assert len(proposal_bodies) == 1
        assert "customer_id" not in proposal_bodies[0]
        assert proposal_bodies[0]["new_customer_name"] == "Ali"
        assert proposal_bodies[0]["new_customer_phone"] == "0300-1234567"
        assert mirror_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 0

        # Step 3: Confirm writes to backend
        conf = confirm_ui_proposal(
            mirror_conn, store, "prop_new_ali", remote_client=client
        )
        assert conf.ok is True
        assert confirmed_ids == ["prop_new_ali"]


def test_missing_quantity_shows_missing_qty_message_instead_of_customer_loop(
    tmp_path, monkeypatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("API_BASE_URL", raising=False)
    db_path = (tmp_path / "missing_qty.db").as_posix()
    at = AppTest.from_string(
        f"from pathlib import Path\nfrom bva.ui.app import render_app\nrender_app(Path({db_path!r}))",
        default_timeout=15,
    ).run()
    at.sidebar.radio(key="bva_parser_mode").set_value("Rules only").run()
    at.text_input(key="bva_command_text").set_value("Ali ko doodh udhaar").run()
    at.button(key="bva_process_btn").click().run()

    # Unknown customer prompt appears; click Haan -> Save
    at.button(key="bva_unres_cust_haan_btn").click().run()
    at.text_input(key="bva_new_cust_name").set_value("Ali").run()
    at.button(key="bva_new_cust_save_btn").click().run()

    warnings = [w.value for w in at.warning]
    assert any("Item aur quantity" in w for w in warnings)
    assert not any("Naya customer add karein?" in w for w in warnings)
