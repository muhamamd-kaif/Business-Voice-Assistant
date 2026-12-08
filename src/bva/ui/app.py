"""Streamlit UI for the Business Voice Assistant (Phase 5)."""

from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import streamlit as st

from bva.asr import ASRError, GroqWhisperTranscriber, Transcriber
from bva.db import connect, init_db
from bva.llm import GroqLLMClient, LLMClient, LLMError
from bva.services import ProposalStore
from bva.ui.handlers import (
    ProcessUIResult,
    build_followup_phrase,
    cancel_ui_proposal,
    confirm_ui_proposal,
    execute_undo,
    get_balances_view,
    get_stock_view,
    process_command,
    transcribe_audio,
)


def _get_store() -> ProposalStore:
    if "bva_proposal_store" not in st.session_state:
        st.session_state["bva_proposal_store"] = ProposalStore()
    return st.session_state["bva_proposal_store"]


def _get_llm_client() -> LLMClient | None:
    if "bva_llm_client" not in st.session_state:
        try:
            st.session_state["bva_llm_client"] = GroqLLMClient()
        except LLMError:
            st.session_state["bva_llm_client"] = None
    return st.session_state["bva_llm_client"]


def _get_transcriber() -> Transcriber | None:
    if "bva_transcriber" not in st.session_state:
        try:
            st.session_state["bva_transcriber"] = GroqWhisperTranscriber()
        except ASRError:
            st.session_state["bva_transcriber"] = None
    return st.session_state["bva_transcriber"]


def _on_transcribe_audio(db_path: Path) -> None:
    """Callback run before widgets instantiate: transcribe recorded audio into command box."""
    audio_file = st.session_state.get("bva_audio_input")
    if audio_file is None:
        st.session_state["bva_action_message"] = (
            "warning",
            "Please record audio first.",
        )
        return

    audio_bytes = audio_file.getvalue()
    filename = getattr(audio_file, "name", "recording.wav") or "recording.wav"
    with closing(connect(db_path)) as cb_conn:
        init_db(cb_conn)
        res = transcribe_audio(
            cb_conn,
            audio_bytes,
            _get_transcriber(),
            filename=filename,
        )
    if res.ok:
        st.session_state["bva_command_text"] = res.transcript
        st.session_state["bva_last_result"] = None
        st.session_state["bva_action_message"] = (
            "info",
            "Transcribed. Review/edit the text below, then click Process.",
        )
    else:
        st.session_state["bva_action_message"] = (
            "error",
            res.error or "Transcription failed.",
        )


def _on_resubmit_with_answer(original_text: str, db_path: Path) -> None:
    """Callback run before widgets instantiate: combine phrase, clear answer, re-process."""
    answer = st.session_state.get("bva_followup_answer", "")
    combined = build_followup_phrase(original_text, answer)
    st.session_state["bva_command_text"] = combined
    st.session_state["bva_followup_answer"] = ""
    with closing(connect(db_path)) as cb_conn:
        init_db(cb_conn)
        st.session_state["bva_last_result"] = process_command(
            cb_conn,
            _get_store(),
            combined,
            llm_client=_get_llm_client(),
        )


def _render_process_result(
    conn, store: ProposalStore, res: ProcessUIResult, db_path: Path
) -> None:
    parsed = res.parsed
    col1, col2, col3 = st.columns(3)
    col1.metric("Intent", parsed.intent)
    col2.metric("Source", res.source)
    col3.metric("Amount", f"Rs {parsed.amount}" if parsed.amount is not None else "-")

    if parsed.customer_name:
        resolved_name = (
            parsed.customer_resolution.match.name
            if parsed.customer_resolution and parsed.customer_resolution.match
            else parsed.customer_name
        )
        st.write(f"**Customer:** {resolved_name}")

    if parsed.items:
        st.write("**Items:**")
        for slot in parsed.items:
            matched = (
                slot.resolution.match.name
                if slot.resolution and slot.resolution.match
                else slot.raw_name
            )
            qty = slot.quantity if slot.quantity is not None else "?"
            unit = slot.unit or ""
            st.write(f"- {matched}: {qty} {unit}".strip())

    if res.error:
        st.error(res.error)

    if res.answer:
        st.success(res.answer)

    if parsed.questions:
        for question in parsed.questions:
            st.warning(question)
        st.text_input(
            "Answer / clarification",
            key="bva_followup_answer",
            placeholder="e.g. cash, udhaar, or 2 litre",
        )
        st.button(
            "Re-submit with answer",
            key="bva_resubmit_btn",
            on_click=_on_resubmit_with_answer,
            args=(parsed.raw_text, db_path),
        )

    if res.proposal is not None and res.proposal.status == "pending":
        prop = res.proposal
        st.subheader("Proposal Preview — Sahi hai?")
        if prop.customer_name:
            st.write(f"**Customer:** {prop.customer_name}")
        for line in prop.lines:
            st.write(
                f"- {line.item_name}: {line.quantity} {line.unit} "
                f"× Rs {line.unit_price} = Rs {line.line_total}"
            )
        st.write(f"**Total:** Rs {prop.total_amount} ({prop.type})")

        c_confirm, c_cancel = st.columns(2)
        if c_confirm.button("Haan, confirm", type="primary", key="bva_confirm_btn"):
            outcome = confirm_ui_proposal(conn, store, prop.proposal_id)
            if outcome.ok and outcome.result is not None:
                st.session_state["bva_action_message"] = (
                    "success",
                    f"Committed transaction #{outcome.result.transaction_result.transaction.id} "
                    f"(Rs {outcome.result.transaction_result.transaction.total_amount}).",
                )
                st.session_state["bva_last_result"] = None
            else:
                st.session_state["bva_action_message"] = (
                    "error",
                    outcome.error or "Confirmation failed.",
                )
            st.rerun()

        if c_cancel.button("Cancel", key="bva_cancel_btn"):
            outcome = cancel_ui_proposal(store, prop.proposal_id)
            if outcome.ok:
                st.session_state["bva_action_message"] = (
                    "info",
                    "Proposal cancelled. Nothing written to ledger.",
                )
                st.session_state["bva_last_result"] = None
            else:
                st.session_state["bva_action_message"] = (
                    "error",
                    outcome.error or "Cancel failed.",
                )
            st.rerun()


def render_app(db_path: Path | None = None) -> None:
    """Render the Streamlit BVA shopkeeper interface."""
    st.set_page_config(page_title="Business Voice Assistant", layout="centered")
    st.title("Business Voice Assistant (Kirana Ledger)")

    resolved_db = db_path or Path(os.environ.get("BVA_DB_PATH", "bva.db"))
    store = _get_store()

    with closing(connect(resolved_db)) as conn:
        init_db(conn)

        action_msg = st.session_state.pop("bva_action_message", None)
        if action_msg is not None:
            level, text = action_msg
            getattr(st, level)(text)

        tab_cmd, tab_bal, tab_stock, tab_undo = st.tabs(
            ["Command", "Balances", "Stock", "Undo"]
        )

        with tab_cmd:
            st.audio_input("Record voice command", key="bva_audio_input")
            st.button(
                "Transcribe",
                key="bva_transcribe_btn",
                on_click=_on_transcribe_audio,
                args=(resolved_db,),
            )
            cmd_text = st.text_input(
                "Shopkeeper command (Roman-Urdu / Urdu / English)",
                key="bva_command_text",
                placeholder="e.g. do kilo chawal Ali ke khate mein likh do",
            )
            if st.button("Process", type="primary", key="bva_process_btn"):
                st.session_state["bva_last_result"] = process_command(
                    conn,
                    store,
                    cmd_text,
                    llm_client=_get_llm_client(),
                )

            last_result = st.session_state.get("bva_last_result")
            if last_result is not None:
                _render_process_result(conn, store, last_result, resolved_db)

        with tab_bal:
            bal_search = st.text_input("Search customer", key="bva_bal_search")
            rows = get_balances_view(conn, bal_search)
            if rows:
                st.table(
                    [
                        {
                            "ID": r.customer_id,
                            "Customer": r.name,
                            "Phone": r.phone or "-",
                            "Balance (Rs)": r.balance,
                        }
                        for r in rows
                    ]
                )
            else:
                st.info("No customers found.")

        with tab_stock:
            stock_search = st.text_input("Search item", key="bva_stock_search")
            items = get_stock_view(conn, stock_search)
            if items:
                st.table(
                    [
                        {
                            "ID": it.item_id,
                            "Item": it.name,
                            "Unit": it.unit,
                            "Price (Rs)": it.price,
                            "Stock": str(it.stock),
                            "Low Stock": "YES" if it.is_low_stock else "No",
                        }
                        for it in items
                    ]
                )
            else:
                st.info("No items found.")

        with tab_undo:
            st.write("Reverse the last non-reversed transaction via a reversal entry.")
            if st.button("Undo last transaction", key="bva_undo_request_btn"):
                st.session_state["bva_undo_pending_confirm"] = True

            if st.session_state.get("bva_undo_pending_confirm"):
                st.warning("Are you sure you want to undo the last transaction?")
                u_confirm, u_cancel = st.columns(2)
                if u_confirm.button("Confirm Undo", type="primary", key="bva_undo_confirm_btn"):
                    undo_res = execute_undo(conn)
                    st.session_state["bva_undo_pending_confirm"] = False
                    if undo_res.ok and undo_res.result is not None:
                        st.session_state["bva_action_message"] = (
                            "success",
                            f"Reversed via transaction #{undo_res.result.transaction.id}.",
                        )
                    else:
                        st.session_state["bva_action_message"] = (
                            "error",
                            undo_res.error or "Undo failed.",
                        )
                    st.rerun()

                if u_cancel.button("Cancel Undo", key="bva_undo_cancel_btn"):
                    st.session_state["bva_undo_pending_confirm"] = False
                    st.rerun()
