"""FastAPI TestClient tests for Phase 2 endpoints, proposals, and concurrency."""

from __future__ import annotations

import csv
import io
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from bva.api import create_app
from bva.db import connect


def _ledger_counts(db_path: Path) -> tuple[int, int, int]:
    conn = connect(db_path)
    try:
        tx_count = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
        line_count = conn.execute(
            "SELECT COUNT(*) FROM transaction_lines;"
        ).fetchone()[0]
        audit_count = conn.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0]
        return tx_count, line_count, audit_count
    finally:
        conn.close()


def test_items_and_customers_crud_search_and_strict_money(tmp_path: Path) -> None:
    db_path = tmp_path / "api_crud.db"
    client = TestClient(create_app(db_path))

    # Create items
    r1 = client.post(
        "/items",
        json={
            "name": "chawal",
            "aliases": ["rice"],
            "unit": "kg",
            "price": 280,
            "stock": 10,
            "reorder_level": 2,
        },
    )
    assert r1.status_code == 201
    chawal = r1.json()
    assert chawal["price"] == 280

    # Float money rejected at API boundary
    bad_item = client.post(
        "/items",
        json={"name": "oil", "unit": "litre", "price": 499.5, "stock": 5},
    )
    assert bad_item.status_code == 422

    # List & search items
    assert len(client.get("/items").json()) == 1
    assert [i["name"] for i in client.get("/items", params={"q": "RICE"}).json()] == [
        "chawal"
    ]
    assert client.get(f"/items/{chawal['id']}").json()["name"] == "chawal"
    assert client.get(f"/items/{chawal['id']}/stock").json()["stock"] == "10"

    # Create & query customer
    c_res = client.post(
        "/customers",
        json={"name": "Ali Raza", "aliases": ["Alee"], "phone": "03001234567"},
    )
    assert c_res.status_code == 201
    ali = c_res.json()
    assert [c["name"] for c in client.get("/customers", params={"q": "lee"}).json()] == [
        "Ali Raza"
    ]
    assert client.get(f"/customers/{ali['id']}").json()["name"] == "Ali Raza"
    assert client.get(f"/customers/{ali['id']}/balance").json()["balance"] == 0


def test_proposal_writes_nothing_before_confirm_and_cannot_confirm_twice(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "api_proposal.db"
    client = TestClient(create_app(db_path))

    chawal = client.post(
        "/items",
        json={"name": "chawal", "unit": "kg", "price": 280, "stock": 10},
    ).json()
    ali = client.post("/customers", json={"name": "Ali Raza"}).json()

    counts_before_proposal = _ledger_counts(db_path)
    assert counts_before_proposal == (0, 0, 2)  # only item + customer audit entries

    # Create credit_sale proposal: must preview catalogue unit_price & total without touching ledger
    prop_res = client.post(
        "/proposals",
        json={
            "type": "credit_sale",
            "customer_id": ali["id"],
            "lines": [{"item_id": chawal["id"], "quantity": "2.5"}],
            "source_text": "dhai kilo chawal Ali ke khate mein",
        },
    )
    assert prop_res.status_code == 201
    proposal = prop_res.json()
    assert proposal["status"] == "pending"
    assert proposal["lines"][0]["unit_price"] == 280
    assert proposal["lines"][0]["line_total"] == 700
    assert proposal["total_amount"] == 700

    # Prove NOTHING reached the ledger or audit log before confirm
    assert _ledger_counts(db_path) == counts_before_proposal
    assert client.get(f"/customers/{ali['id']}/balance").json()["balance"] == 0
    assert client.get(f"/items/{chawal['id']}/stock").json()["stock"] == "10"

    # Confirm once -> commits to ledger
    confirm_res = client.post(f"/proposals/{proposal['proposal_id']}/confirm")
    assert confirm_res.status_code == 200
    body = confirm_res.json()
    assert body["proposal"]["status"] == "confirmed"
    assert body["transaction"]["total_amount"] == 700
    assert client.get(f"/customers/{ali['id']}/balance").json()["balance"] == 700
    assert client.get(f"/items/{chawal['id']}/stock").json()["stock"] == "7.5"

    counts_after_confirm = _ledger_counts(db_path)
    assert counts_after_confirm == (1, 1, 3)

    # Confirming the same proposal a second time must fail with 409 and write nothing
    second_confirm = client.post(f"/proposals/{proposal['proposal_id']}/confirm")
    assert second_confirm.status_code == 409
    assert _ledger_counts(db_path) == counts_after_confirm
    assert client.get(f"/customers/{ali['id']}/balance").json()["balance"] == 700


def test_confirm_proposal_returns_409_with_fresh_preview_when_price_changes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "api_stale.db"
    client = TestClient(create_app(db_path))

    chawal = client.post(
        "/items",
        json={"name": "chawal", "unit": "kg", "price": 280, "stock": 10},
    ).json()
    ali = client.post("/customers", json={"name": "Ali Raza"}).json()

    proposal = client.post(
        "/proposals",
        json={
            "type": "credit_sale",
            "customer_id": ali["id"],
            "lines": [{"item_id": chawal["id"], "quantity": 2}],
        },
    ).json()
    assert proposal["total_amount"] == 560

    # Catalogue price increases before confirm
    conn = connect(db_path)
    try:
        conn.execute("UPDATE items SET price = 310 WHERE id = ?;", (chawal["id"],))
    finally:
        conn.close()

    stale_res = client.post(f"/proposals/{proposal['proposal_id']}/confirm")
    assert stale_res.status_code == 409
    stale_body = stale_res.json()
    assert "proposal" in stale_body
    assert stale_body["proposal"]["total_amount"] == 620
    assert stale_body["proposal"]["lines"][0]["unit_price"] == 310
    assert stale_body["proposal"]["status"] == "pending"

    # Nothing was committed on 409
    assert _ledger_counts(db_path) == (0, 0, 2)
    assert client.get(f"/customers/{ali['id']}/balance").json()["balance"] == 0


def test_cancel_and_expiry_of_proposals(tmp_path: Path) -> None:
    db_path = tmp_path / "api_expiry.db"
    now = datetime(2026, 12, 7, 6, 0, 0, tzinfo=timezone.utc)
    client = TestClient(
        create_app(db_path, proposal_ttl_seconds=30, now_fn=lambda: now)
    )

    item = client.post(
        "/items",
        json={"name": "anday", "unit": "dozen", "price": 360, "stock": 10},
    ).json()

    # Cancel discards proposal cleanly
    p_cancel = client.post(
        "/proposals",
        json={"type": "cash_sale", "lines": [{"item_id": item["id"], "quantity": 1}]},
    ).json()
    cancel_res = client.post(f"/proposals/{p_cancel['proposal_id']}/cancel")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "cancelled"
    assert client.post(f"/proposals/{p_cancel['proposal_id']}/confirm").status_code == 409

    # Expiry returns 410 and never commits
    p_exp = client.post(
        "/proposals",
        json={"type": "cash_sale", "lines": [{"item_id": item["id"], "quantity": 1}]},
    ).json()
    now = now + timedelta(seconds=31)
    exp_res = client.post(f"/proposals/{p_exp['proposal_id']}/confirm")
    assert exp_res.status_code == 410
    assert _ledger_counts(db_path) == (0, 0, 1)


def test_summary_undo_and_csv_export_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api_reports.db"
    client = TestClient(create_app(db_path))

    item = client.post(
        "/items",
        json={"name": "daal", "unit": "kg", "price": 300, "stock": 10},
    ).json()
    ali = client.post("/customers", json={"name": "Ali Raza"}).json()

    # Credit sale Rs 600
    p1 = client.post(
        "/proposals",
        json={
            "type": "credit_sale",
            "customer_id": ali["id"],
            "lines": [{"item_id": item["id"], "quantity": 2}],
        },
    ).json()
    assert client.post(f"/proposals/{p1['proposal_id']}/confirm").status_code == 200

    # Payment Rs 250
    p2 = client.post(
        "/proposals",
        json={
            "type": "payment_received",
            "customer_id": ali["id"],
            "amount": 250,
        },
    ).json()
    assert client.post(f"/proposals/{p2['proposal_id']}/confirm").status_code == 200

    summary = client.get("/summary/daily").json()
    assert summary["credit_given"] == 600
    assert summary["cash_sales"] == 0
    assert summary["total_sales"] == 600
    assert summary["payments_received"] == 250
    assert summary["transaction_count"] == 2

    # Undo reverses the payment
    undo_res = client.post("/undo")
    assert undo_res.status_code == 200
    assert undo_res.json()["transaction"]["type"] == "reversal"
    assert client.get(f"/customers/{ali['id']}/balance").json()["balance"] == 600

    # CSV export includes all 3 entries
    csv_res = client.get(f"/export/customer/{ali['id']}.csv")
    assert csv_res.status_code == 200
    assert csv_res.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(csv_res.text)))
    assert len(rows) == 3
    assert [int(r["running_balance_rs"]) for r in rows] == [600, 350, 600]


def test_multithreaded_api_requests_use_request_scoped_connections(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "api_threads.db"
    client = TestClient(create_app(db_path))

    item = client.post(
        "/items",
        json={"name": "chini", "unit": "kg", "price": 160, "stock": 100},
    ).json()

    def _run_cash_sale(idx: int) -> int:
        prop = client.post(
            "/proposals",
            json={
                "type": "cash_sale",
                "lines": [{"item_id": item["id"], "quantity": 1}],
                "source_text": f"thread sale {idx}",
            },
        )
        assert prop.status_code == 201
        pid = prop.json()["proposal_id"]
        conf = client.post(f"/proposals/{pid}/confirm")
        assert conf.status_code == 200
        # Interleave a read request in the same worker thread
        stock_res = client.get(f"/items/{item['id']}/stock")
        assert stock_res.status_code == 200
        return conf.json()["transaction"]["id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        tx_ids = list(pool.map(_run_cash_sale, range(12)))

    assert len(set(tx_ids)) == 12
    assert client.get(f"/items/{item['id']}/stock").json()["stock"] == "88"


def test_create_app_seed_defaults_flag_and_env(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("BVA_SEED_DEFAULTS", raising=False)

    # Default seed_defaults=False leaves items empty
    empty_db = tmp_path / "empty_default.db"
    empty_client = TestClient(create_app(empty_db))
    assert empty_client.get("/items").json() == []
    assert empty_client.get("/customers").json() == []

    # Explicit seed_defaults=True seeds items only (zero customers, zero transactions)
    seeded_db = tmp_path / "seeded_flag.db"
    seeded_client = TestClient(create_app(seeded_db, seed_defaults=True))
    items = seeded_client.get("/items").json()
    assert len(items) > 0
    assert seeded_client.get("/customers").json() == []
    conn = connect(seeded_db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 0
    finally:
        conn.close()

    # Calling create_app again with seed_defaults=True is idempotent (no duplicate items)
    re_client = TestClient(create_app(seeded_db, seed_defaults=True))
    assert len(re_client.get("/items").json()) == len(items)

    # Env var BVA_SEED_DEFAULTS=true also triggers seeding
    monkeypatch.setenv("BVA_SEED_DEFAULTS", "true")
    env_db = tmp_path / "seeded_env.db"
    env_client = TestClient(create_app(env_db))
    assert len(env_client.get("/items").json()) == len(items)
    assert env_client.get("/customers").json() == []


def test_phase1_snapshot_proposals_validation_undo_stock_and_transcribe(
    tmp_path: Path, monkeypatch
) -> None:
    from bva.asr import FakeTranscriber

    monkeypatch.delenv("BVA_SEED_DEFAULTS", raising=False)
    db_path = tmp_path / "phase1.db"
    client = TestClient(
        create_app(
            db_path,
            seed_defaults=True,
            transcriber=FakeTranscriber(transcript="Ali ko 2 kilo chawal udhaar"),
        )
    )

    snap0 = client.get("/snapshot")
    assert snap0.status_code == 200
    snap0_data = snap0.json()
    assert len(snap0_data["items"]) > 0
    assert all("is_active" in it for it in snap0_data["items"])
    assert snap0_data["customers"] == []
    assert snap0_data["transactions"] == []

    chawal = next(it for it in snap0_data["items"] if it["name"] == "chawal")
    namak = next(it for it in snap0_data["items"] if it["name"] == "namak")

    # POST /proposals validation: reject both customer_id and new_customer_name
    both_res = client.post(
        "/proposals",
        json={
            "type": "credit_sale",
            "customer_id": 1,
            "new_customer_name": "Bilal",
            "lines": [{"item_id": chawal["id"], "quantity": 1, "unit": "kg"}],
        },
    )
    assert both_res.status_code == 422

    # POST /proposals validation: credit_sale requires a customer
    no_cust_res = client.post(
        "/proposals",
        json={
            "type": "credit_sale",
            "lines": [{"item_id": chawal["id"], "quantity": 1, "unit": "kg"}],
        },
    )
    assert no_cust_res.status_code == 422

    # POST /proposals validation: unit_cost rejected by extra="forbid"
    unit_cost_res = client.post(
        "/proposals",
        json={
            "type": "cash_sale",
            "lines": [{"item_id": chawal["id"], "quantity": 1, "unit_cost": 100}],
        },
    )
    assert unit_cost_res.status_code == 422

    # POST /proposals validation: mismatched unit rejected
    bad_unit_res = client.post(
        "/proposals",
        json={
            "type": "cash_sale",
            "lines": [{"item_id": chawal["id"], "quantity": 1, "unit": "litre"}],
        },
    )
    assert bad_unit_res.status_code == 400

    # New customer on credit_sale: preview writes nothing until confirm
    prop_res = client.post(
        "/proposals",
        json={
            "type": "credit_sale",
            "new_customer_name": "Bilal",
            "new_customer_phone": "0300-1112223",
            "lines": [{"item_id": chawal["id"], "quantity": "2", "unit": "kg"}],
            "source_text": "Bilal ko 2 kg chawal udhaar",
        },
    )
    assert prop_res.status_code == 201
    prop = prop_res.json()
    assert prop["status"] == "pending"
    assert prop["pending_customer_name"] == "Bilal"
    assert prop["total_amount"] == chawal["price"] * 2
    assert client.get("/snapshot").json()["customers"] == []
    assert client.get("/snapshot").json()["transactions"] == []

    conf_res = client.post(f"/proposals/{prop['proposal_id']}/confirm")
    assert conf_res.status_code == 200
    assert conf_res.json()["transaction"]["total_amount"] == chawal["price"] * 2

    # Undo preview + cancel (no reversal), then preview + confirm (inserts reversal)
    up_cancel = client.post("/undo/preview", json={"source_text": "undo"})
    assert up_cancel.status_code == 201
    up_cancel_id = up_cancel.json()["proposal_id"]
    assert client.post(f"/undo/{up_cancel_id}/cancel").json()["status"] == "cancelled"
    assert len(client.get("/snapshot").json()["transactions"]) == 1

    up_ok = client.post("/undo/preview")
    assert up_ok.status_code == 201
    up_ok_id = up_ok.json()["proposal_id"]
    undo_conf = client.post(f"/undo/{up_ok_id}/confirm")
    assert undo_conf.status_code == 200
    assert undo_conf.json()["transaction"]["reverses_id"] is not None

    snap1 = client.get("/snapshot").json()
    assert len(snap1["transactions"]) == 2
    assert snap1["transactions"][1]["reverses_id"] == snap1["transactions"][0]["id"]

    # Stock: PATCH /items/{id}/stock and POST /items/{id}/archive (archive vs delete)
    upd_stock = client.patch(
        f"/items/{chawal['id']}/stock", json={"stock": "75.5"}
    )
    assert upd_stock.status_code == 200
    assert upd_stock.json()["stock"] == "75.5"

    arch_used = client.post(f"/items/{chawal['id']}/archive")
    assert arch_used.status_code == 200
    assert arch_used.json()["action"] == "archived"
    assert arch_used.json()["item"]["is_active"] is False

    arch_unused = client.post(f"/items/{namak['id']}/archive")
    assert arch_unused.status_code == 200
    assert arch_unused.json()["action"] == "deleted"

    # Transcribe: empty audio -> ok=False; valid audio -> ok=True
    empty_t = client.post(
        "/transcribe", files={"file": ("empty.webm", b"", "audio/webm")}
    )
    assert empty_t.status_code == 200
    assert empty_t.json()["ok"] is False

    ok_t = client.post(
        "/transcribe", files={"file": ("voice.webm", b"fake-audio-bytes", "audio/webm")}
    )
    assert ok_t.status_code == 200
    assert ok_t.json()["ok"] is True
    assert ok_t.json()["transcript"] == "Ali ko 2 kilo chawal udhaar"

    # Missing GROQ_API_KEY without fake transcriber returns ok=False safely
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    no_key_client = TestClient(create_app(db_path))
    no_key_t = no_key_client.post(
        "/transcribe", files={"file": ("voice.webm", b"fake-audio-bytes", "audio/webm")}
    )
    assert no_key_t.status_code == 200
    assert no_key_t.json()["ok"] is False


def test_session_isolation_across_customers_transactions_proposals_and_undo(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("BVA_SEED_DEFAULTS", raising=False)
    db_path = tmp_path / "shared_base.db"
    client = TestClient(create_app(db_path, seed_defaults=True))

    hdr_a = {"X-BVA-Session": "shop_alpha_001"}
    hdr_b = {"X-BVA-Session": "shop_beta_002"}

    # Invalid session headers rejected with 400 (path traversal / illegal chars / too short)
    for bad_sid in ("../escape", "a/b", "bad.id", "short", "has space"):
        bad_res = client.get("/snapshot", headers={"X-BVA-Session": bad_sid})
        assert bad_res.status_code == 400

    snap_a0 = client.get("/snapshot", headers=hdr_a).json()
    chawal_a = next(it for it in snap_a0["items"] if it["name"] == "chawal")

    # Session A creates and confirms a credit sale for Ali, then stages an undo preview
    prop_a = client.post(
        "/proposals",
        headers=hdr_a,
        json={
            "type": "credit_sale",
            "new_customer_name": "Ali",
            "lines": [{"item_id": chawal_a["id"], "quantity": 1, "unit": "kg"}],
        },
    ).json()

    # Session B cannot confirm Session A's proposal
    assert (
        client.post(
            f"/proposals/{prop_a['proposal_id']}/confirm", headers=hdr_b
        ).status_code
        == 404
    )

    assert (
        client.post(
            f"/proposals/{prop_a['proposal_id']}/confirm", headers=hdr_a
        ).status_code
        == 200
    )
    undo_a = client.post("/undo/preview", headers=hdr_a).json()

    # Session B cannot confirm Session A's undo proposal
    assert (
        client.post(
            f"/undo/{undo_a['proposal_id']}/confirm", headers=hdr_b
        ).status_code
        == 404
    )

    # Session B still has zero customers and zero transactions
    snap_b0 = client.get("/snapshot", headers=hdr_b).json()
    assert snap_b0["customers"] == []
    assert snap_b0["transactions"] == []

    # Session B creates its own customer Bilal
    prop_b = client.post(
        "/proposals",
        headers=hdr_b,
        json={
            "type": "credit_sale",
            "new_customer_name": "Bilal",
            "lines": [{"item_id": chawal_a["id"], "quantity": 2, "unit": "kg"}],
        },
    ).json()
    assert (
        client.post(
            f"/proposals/{prop_b['proposal_id']}/confirm", headers=hdr_b
        ).status_code
        == 200
    )

    # Session A confirms its undo; Session B is completely unaffected
    assert (
        client.post(
            f"/undo/{undo_a['proposal_id']}/confirm", headers=hdr_a
        ).status_code
        == 200
    )

    snap_a1 = client.get("/snapshot", headers=hdr_a).json()
    snap_b1 = client.get("/snapshot", headers=hdr_b).json()
    assert [c["name"] for c in snap_a1["customers"]] == ["Ali"]
    assert len(snap_a1["transactions"]) == 2
    assert [c["name"] for c in snap_b1["customers"]] == ["Bilal"]
    assert len(snap_b1["transactions"]) == 1

    # Omitting X-BVA-Session still uses the isolated default DB
    snap_default = client.get("/snapshot").json()
    assert snap_default["customers"] == []
    assert snap_default["transactions"] == []


def test_session_manager_lru_and_ttl_cleanup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("BVA_SEED_DEFAULTS", raising=False)
    clock = [100.0]
    db_path = tmp_path / "base.db"
    app = create_app(
        db_path,
        seed_defaults=True,
        max_sessions=2,
        session_ttl_seconds=10.0,
        session_clock_fn=lambda: clock[0],
    )
    client = TestClient(app)

    client.get("/snapshot", headers={"X-BVA-Session": "sess_one_111"})
    clock[0] = 101.0
    client.get("/snapshot", headers={"X-BVA-Session": "sess_two_222"})
    assert (tmp_path / "sessions" / "sess_one_111.db").exists()
    assert (tmp_path / "sessions" / "sess_two_222.db").exists()

    # Adding a 3rd session evicts LRU sess_one_111
    clock[0] = 102.0
    client.get("/snapshot", headers={"X-BVA-Session": "sess_three_333"})
    assert not (tmp_path / "sessions" / "sess_one_111.db").exists()
    assert (tmp_path / "sessions" / "sess_two_222.db").exists()
    assert (tmp_path / "sessions" / "sess_three_333.db").exists()

    # Advancing clock past TTL evicts expired sessions on next request
    clock[0] = 120.0
    client.get("/snapshot", headers={"X-BVA-Session": "sess_four_444"})
    assert not (tmp_path / "sessions" / "sess_two_222.db").exists()
    assert not (tmp_path / "sessions" / "sess_three_333.db").exists()
    assert (tmp_path / "sessions" / "sess_four_444.db").exists()
