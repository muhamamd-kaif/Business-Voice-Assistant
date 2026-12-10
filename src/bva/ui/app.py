"""Streamlit UI for the Business Voice Assistant (Phase 5)."""

from __future__ import annotations

import os
import re
import secrets
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from bva.asr import ASRError, GroqWhisperTranscriber, Transcriber
from bva.db import connect, init_db
from bva.llm import GroqLLMClient, LLMClient, LLMError
from bva.mcp_server.tools import (
    SHARED_PROPOSAL_STORE,
    SHARED_UNDO_STORE,
    UndoProposalStore,
)
from bva.nlp.parser import ParsedCommand
from bva.services import ProposalStore, get_item, list_items
from bva.ui.handlers import (
    CorrectionResult,
    CustomerDisambiguation,
    FuzzySuggestion,
    ProcessUIResult,
    RewriteResult,
    add_stock_item_ui,
    apply_word_replacement,
    build_resubmit_phrase,
    cancel_ui_proposal,
    cancel_ui_undo,
    confirm_ui_proposal,
    confirm_ui_undo,
    decode_recorded_audio_payload,
    delete_stock_item_ui,
    ensure_default_items_seeded,
    execute_undo,
    find_fuzzy_suggestions,
    get_balances_view,
    get_catalogue_names,
    get_customer_ledger_entries,
    get_stock_view,
    get_todays_collection_view,
    process_command,
    process_command_agent,
    rewrite_command,
    suggest_corrections,
    transcribe_audio,
    update_stock_quantity_ui,
)
from bva.ui.remote import (
    RemoteAPIClient,
    RemoteAPIError,
    build_mirror_conn,
    get_remote_client_from_env,
)


def _get_store() -> ProposalStore:
    return SHARED_PROPOSAL_STORE


_MIC_COMPONENT_DIR = Path(__file__).resolve().parent / "components" / "mic_recorder"
_bva_mic_recorder = components.declare_component(
    "bva_mic_recorder",
    path=str(_MIC_COMPONENT_DIR),
)


def _get_undo_store() -> UndoProposalStore:
    return SHARED_UNDO_STORE


def _get_llm_client() -> LLMClient | None:
    if "bva_llm_client" not in st.session_state:
        try:
            st.session_state["bva_llm_client"] = GroqLLMClient()
            st.session_state["bva_llm_warning"] = None
        except LLMError as exc:
            st.session_state["bva_llm_client"] = None
            st.session_state["bva_llm_warning"] = (
                f"LLM unavailable ({exc}); falling back to rules-only parsing."
            )
    return st.session_state["bva_llm_client"]


def _get_transcriber() -> Transcriber | None:
    if "bva_transcriber" not in st.session_state:
        try:
            st.session_state["bva_transcriber"] = GroqWhisperTranscriber()
        except ASRError:
            st.session_state["bva_transcriber"] = None
    return st.session_state["bva_transcriber"]


_SHOP_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _get_or_create_shop_session_id() -> str:
    """Return a URL-safe per-visitor shop session ID, synced to st.query_params['shop']."""
    raw_qp = st.query_params.get("shop") or st.query_params.get("session")
    if isinstance(raw_qp, list):
        raw_qp = raw_qp[0] if raw_qp else None
    if isinstance(raw_qp, str) and _SHOP_SESSION_RE.fullmatch(raw_qp.strip()):
        session_id = raw_qp.strip()
    else:
        existing = st.session_state.get("bva_shop_session_id")
        if isinstance(existing, str) and _SHOP_SESSION_RE.fullmatch(existing):
            session_id = existing
        else:
            session_id = secrets.token_urlsafe(12)

    st.session_state["bva_shop_session_id"] = session_id
    if st.query_params.get("shop") != session_id:
        st.query_params["shop"] = session_id
    return session_id


def _ui_remote_client() -> RemoteAPIClient | None:
    """Return a session-scoped RemoteAPIClient when API_BASE_URL is configured."""
    return get_remote_client_from_env(
        session_id=_get_or_create_shop_session_id()
    )


def _open_ui_conn(db_path: Path):
    """Open either a remote snapshot mirror (:memory:) or the local SQLite DB."""
    remote_client = _ui_remote_client()
    if remote_client is not None:
        snapshot = remote_client.get_snapshot()
        return build_mirror_conn(snapshot)
    conn = connect(db_path)
    init_db(conn)
    ensure_default_items_seeded(conn)
    return conn


def _run_selected_parser(
    conn,
    text: str,
    *,
    allow_new_customer: bool = False,
    selected_customer_id: int | None = None,
    create_new_customer_name: str | None = None,
    new_customer_phone: str | None = None,
) -> ProcessUIResult:
    mode = st.session_state.get("bva_parser_mode", "Agent (LLM)")
    remote_client = _ui_remote_client()
    if mode == "Rules only":
        return process_command(
            conn,
            _get_store(),
            text,
            llm_client=None,
            allow_new_customer=allow_new_customer,
            disambiguate_existing_customer=True,
            selected_customer_id=selected_customer_id,
            create_new_customer_name=create_new_customer_name,
            new_customer_phone=new_customer_phone,
            remote_client=remote_client,
        )
    return process_command_agent(
        conn,
        _get_store(),
        _get_undo_store(),
        text,
        llm_client=_get_llm_client(),
        allow_new_customer=allow_new_customer,
        disambiguate_existing_customer=True,
        selected_customer_id=selected_customer_id,
        create_new_customer_name=create_new_customer_name,
        new_customer_phone=new_customer_phone,
        remote_client=remote_client,
    )


def _fetch_or_get_cached_rewrite(conn, original_text: str) -> RewriteResult:
    """Call rewrite_command once per distinct original_text.strip() and cache in session state."""
    key = original_text.strip()
    cache: dict[str, RewriteResult] = st.session_state.setdefault(
        "bva_rewrite_cache", {}
    )
    if key not in cache:
        cache[key] = rewrite_command(conn, _get_llm_client(), original_text)
    return cache[key]


def _reset_flow_substates(*, clear_saved_customer: bool = True) -> None:
    """Clear transient one-question-at-a-time UI form states."""
    st.session_state["bva_new_customer_form_name"] = None
    st.session_state["bva_sahi_naam_open"] = False
    if clear_saved_customer:
        st.session_state["bva_saved_new_customer"] = None


def _on_stock_upd_search_change() -> None:
    """Clear Update Stock radio selection when its search text changes."""
    st.session_state["bva_stock_upd_pick"] = None


def _on_stock_del_search_change() -> None:
    """Clear Delete/Archive radio selection when its search text changes."""
    st.session_state["bva_stock_del_pick"] = None


def _sync_stock_search_pick(
    search_key: str, last_search_key: str, pick_key: str
) -> str:
    """Ensure radio pick is reset to None whenever the search query changes."""
    raw_query = str(st.session_state.get(search_key, ""))
    norm_query = raw_query.strip().casefold()
    if st.session_state.get(last_search_key) != norm_query:
        st.session_state[last_search_key] = norm_query
        st.session_state[pick_key] = None
    return raw_query.strip()


def _on_process_command(db_path: Path) -> None:
    """Process callback: rewrite command via LLM (cached by original_text.strip()), update box, and parse."""
    raw_text = st.session_state.get("bva_command_text", "")
    st.session_state["bva_dismissed_suggestions"] = set()
    _reset_flow_substates()
    try:
        with closing(_open_ui_conn(db_path)) as cb_conn:
            rewrite_res = _fetch_or_get_cached_rewrite(cb_conn, raw_text)
            st.session_state["bva_last_rewrite"] = rewrite_res
            effective_text = (
                rewrite_res.corrected_text
                if rewrite_res.error is None and rewrite_res.corrected_text
                else raw_text
            )
            st.session_state["bva_command_text"] = effective_text
            st.session_state["bva_last_result"] = _run_selected_parser(
                cb_conn, effective_text
            )
    except RemoteAPIError as exc:
        st.session_state["bva_action_message"] = ("error", str(exc))


def _on_restore_original_text(original_text: str, db_path: Path) -> None:
    """Restore original_text into bva_command_text and re-parse without re-rewriting."""
    st.session_state["bva_command_text"] = original_text
    st.session_state["bva_last_rewrite"] = None
    st.session_state["bva_dismissed_suggestions"] = set()
    _reset_flow_substates()
    try:
        with closing(_open_ui_conn(db_path)) as cb_conn:
            st.session_state["bva_last_result"] = _run_selected_parser(
                cb_conn, original_text
            )
    except RemoteAPIError as exc:
        st.session_state["bva_action_message"] = ("error", str(exc))


def _reprocess_command(updated_text: str, db_path: Path) -> None:
    """Update command text box state, clear dismissed suggestions, and re-run parser."""
    st.session_state["bva_command_text"] = updated_text
    st.session_state["bva_dismissed_suggestions"] = set()
    _reset_flow_substates()
    try:
        with closing(_open_ui_conn(db_path)) as cb_conn:
            st.session_state["bva_last_result"] = _run_selected_parser(
                cb_conn, updated_text
            )
    except RemoteAPIError as exc:
        st.session_state["bva_action_message"] = ("error", str(exc))


def _on_quick_answer(
    answer: str, db_path: Path, item_name: str | None = None
) -> None:
    """Callback for quick-answer buttons: combine current command box text via build_resubmit_phrase and re-process."""
    current_text = st.session_state.get("bva_command_text", "")
    combined = build_resubmit_phrase(current_text, answer, item_name=item_name)
    _reprocess_command(combined, db_path)


def _on_apply_suggestion(target: str, replacement: str, db_path: Path) -> None:
    """Callback for confirmed fuzzy suggestion: replace target word in command box and re-process."""
    current_text = st.session_state.get("bva_command_text", "")
    updated = apply_word_replacement(current_text, target, replacement)
    _reprocess_command(updated, db_path)


def _on_replace_customer(old_name: str, db_path: Path) -> None:
    """Callback for manual unresolved-customer correction input."""
    new_name = st.session_state.get("bva_customer_correction_input", "").strip()
    st.session_state["bva_customer_correction_input"] = ""
    if not new_name:
        return
    current_text = st.session_state.get("bva_command_text", "")
    updated = apply_word_replacement(current_text, old_name, new_name)
    _reprocess_command(updated, db_path)


def _on_dismiss_suggestion(dismiss_key: str) -> None:
    """Hide a dismissed fuzzy suggestion without modifying the command text."""
    dismissed = set(st.session_state.get("bva_dismissed_suggestions", set()))
    dismissed.add(dismiss_key)
    st.session_state["bva_dismissed_suggestions"] = dismissed


def _on_dismiss_llm_correction(
    cmd_key: str, from_word: str, to_word: str
) -> None:
    """Dismiss an LLM spelling suggestion keyed by (from_word, to_word) for cmd_key only."""
    dismissed_map: dict[str, set[tuple[str, str]]] = st.session_state.setdefault(
        "bva_dismissed_llm_corrections", {}
    )
    dismissed_for_text = set(dismissed_map.get(cmd_key, set()))
    dismissed_for_text.add((from_word.casefold(), to_word.casefold()))
    dismissed_map[cmd_key] = dismissed_for_text


def _render_llm_corrections(command_text: str, db_path: Path) -> None:
    """Render cached LLM spelling suggestions (confirmed-only) or an unavailable caption."""
    cmd_key = command_text.strip()
    cache: dict[str, CorrectionResult] = st.session_state.get(
        "bva_llm_corrections_cache", {}
    )
    result = cache.get(cmd_key)
    if result is None:
        return
    if result.error:
        st.caption("Spelling suggestions unavailable")
        return

    dismissed_map: dict[str, set[tuple[str, str]]] = st.session_state.get(
        "bva_dismissed_llm_corrections", {}
    )
    dismissed = dismissed_map.get(cmd_key, set())

    for idx, (from_word, to_word, reason) in enumerate(result.corrections):
        pair_key = (from_word.casefold(), to_word.casefold())
        if pair_key in dismissed:
            continue
        st.info(f"Did you mean '{to_word}' instead of '{from_word}'?")
        if reason:
            st.caption(reason)
        c_yes, c_no = st.columns(2)
        c_yes.button(
            "Yes, replace",
            type="primary",
            key=f"bva_llm_corr_yes_{idx}_{pair_key[0]}_{pair_key[1]}",
            on_click=_on_apply_suggestion,
            args=(from_word, to_word, db_path),
            use_container_width=True,
        )
        c_no.button(
            "No",
            key=f"bva_llm_corr_no_{idx}_{pair_key[0]}_{pair_key[1]}",
            on_click=_on_dismiss_llm_correction,
            args=(cmd_key, from_word, to_word),
            use_container_width=True,
        )


def _on_clear_last_result() -> None:
    """Clear the active clarification/preview state without writing to the ledger."""
    st.session_state["bva_last_result"] = None
    _reset_flow_substates()


def _format_decimal(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _suggested_unit_answers(
    conn, parsed: ParsedCommand
) -> list[tuple[str, str, str, str]]:
    """Build (catalogue_name, raw_name, catalogue_unit, suggestion_label) for unit-mismatch slots."""
    suggestions: list[tuple[str, str, str, str]] = []
    for slot in parsed.items:
        match = slot.resolution.match if slot.resolution else None
        if match is None:
            continue
        catalogue_item = get_item(conn, match.id)
        if slot.unit and slot.unit.lower() != catalogue_item.unit.lower():
            if slot.quantity is not None:
                label = f"{_format_decimal(slot.quantity)} {catalogue_item.unit}"
            else:
                label = catalogue_item.unit
            suggestions.append(
                (catalogue_item.name, slot.raw_name, catalogue_item.unit, label)
            )
    return suggestions


def _render_single_suggestion(
    suggestion: FuzzySuggestion,
    db_path: Path,
    *,
    key_prefix: str,
    target_override: str | None = None,
) -> None:
    target = target_override or suggestion.token
    dismiss_key = f"{suggestion.entity_kind}:{target.casefold()}"
    kind_label = "Customer" if suggestion.entity_kind == "customer" else "Item"

    if len(suggestion.candidates) == 1:
        cand = suggestion.candidates[0]
        st.info(f"**{kind_label}:** Did you mean '{cand}' instead of '{target}'?")
        c_yes, c_no = st.columns(2)
        c_yes.button(
            "Yes, replace",
            type="primary",
            key=f"{key_prefix}_yes",
            on_click=_on_apply_suggestion,
            args=(target, cand, db_path),
            use_container_width=True,
        )
        c_no.button(
            "No",
            key=f"{key_prefix}_no",
            on_click=_on_dismiss_suggestion,
            args=(dismiss_key,),
            use_container_width=True,
        )
    else:
        st.info(f"**{kind_label} — Which one?** ('{target}')")
        cols = st.columns(len(suggestion.candidates) + 1)
        for c_idx, cand in enumerate(suggestion.candidates):
            cols[c_idx].button(
                cand,
                key=f"{key_prefix}_cand_{c_idx}",
                on_click=_on_apply_suggestion,
                args=(target, cand, db_path),
                use_container_width=True,
            )
        cols[-1].button(
            "Cancel",
            key=f"{key_prefix}_cancel",
            on_click=_on_dismiss_suggestion,
            args=(dismiss_key,),
            use_container_width=True,
        )


def _on_open_new_customer_form(spoken_name: str) -> None:
    """Open the two-field New customer form (writes nothing to DB)."""
    st.session_state["bva_new_customer_form_name"] = spoken_name.strip()
    st.session_state["bva_sahi_naam_open"] = False


def _on_open_sahi_naam() -> None:
    """Reveal fuzzy customer candidates and manual customer name input."""
    st.session_state["bva_sahi_naam_open"] = True
    st.session_state["bva_new_customer_form_name"] = None


def _on_save_new_customer_form(db_path: Path) -> None:
    """Build a pending proposal with the new customer's Naam and optional Phone (no DB write yet)."""
    naam = st.session_state.get("bva_new_cust_name", "").strip()
    if not naam:
        st.session_state["bva_new_cust_form_error"] = "Naam zaroori hai."
        return
    phone = st.session_state.get("bva_new_cust_phone", "").strip()
    st.session_state["bva_new_cust_form_error"] = None
    _reset_flow_substates(clear_saved_customer=False)
    st.session_state["bva_saved_new_customer"] = (naam, phone or None)
    current_text = st.session_state.get("bva_command_text", "")
    try:
        with closing(_open_ui_conn(db_path)) as cb_conn:
            st.session_state["bva_last_result"] = _run_selected_parser(
                cb_conn,
                current_text,
                create_new_customer_name=naam,
                new_customer_phone=phone or None,
            )
    except RemoteAPIError as exc:
        st.session_state["bva_action_message"] = ("error", str(exc))


def _render_new_customer_form(default_name: str, db_path: Path) -> None:
    """Render the two-field New customer form (Naam required, Phone optional, Save)."""
    with st.container(border=True):
        st.markdown("**Naya customer add karein**")
        if st.session_state.get("bva_new_cust_form_error"):
            st.error(st.session_state["bva_new_cust_form_error"])
        st.text_input(
            "Naam *",
            value=default_name,
            key="bva_new_cust_name",
            placeholder="Customer ka naam likhein",
        )
        st.text_input(
            "Phone (optional)",
            key="bva_new_cust_phone",
            placeholder="e.g. 0300-1234567",
        )
        c_save, c_cancel = st.columns(2)
        c_save.button(
            "Save",
            type="primary",
            key="bva_new_cust_save_btn",
            on_click=_on_save_new_customer_form,
            args=(db_path,),
            use_container_width=True,
        )
        c_cancel.button(
            "Cancel",
            key="bva_new_cust_cancel_btn",
            on_click=_on_clear_last_result,
            use_container_width=True,
        )


def _render_details_expander(res: ProcessUIResult, db_path: Path) -> None:
    """Render Intent, Source, Fallback, and rewrite details inside a collapsed expander."""
    parsed = res.parsed
    rewrite_res: RewriteResult | None = st.session_state.get("bva_last_rewrite")
    with st.expander("Details", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Intent", parsed.intent)
        col2.metric("Source", res.source)
        col3.metric("Fallback", "Yes" if res.used_fallback else "No")
        col4.metric("Amount", f"Rs {parsed.amount}" if parsed.amount is not None else "-")

        if rewrite_res is not None:
            if rewrite_res.error:
                st.caption("Spelling suggestions unavailable")
            else:
                if (
                    rewrite_res.changes
                    or rewrite_res.corrected_text != rewrite_res.original_text
                ):
                    st.markdown("**Changes made:**")
                    for ch in rewrite_res.changes:
                        reason_part = f" — {ch.reason}" if ch.reason else ""
                        st.write(f"- `{ch.from_word}` → `{ch.to_word}`{reason_part}")
                    st.button(
                        "Restore original text",
                        key="bva_restore_original_btn",
                        on_click=_on_restore_original_text,
                        args=(rewrite_res.original_text, db_path),
                    )
                for word in rewrite_res.unknown_words:
                    st.caption(f"'{word}' — not in catalogue")


def _on_select_existing_customer(customer_id: int, db_path: Path) -> None:
    """Resolve duplicate-name disambiguation by selecting an existing customer."""
    _reset_flow_substates()
    current_text = st.session_state.get("bva_command_text", "")
    try:
        with closing(_open_ui_conn(db_path)) as cb_conn:
            st.session_state["bva_last_result"] = _run_selected_parser(
                cb_conn,
                current_text,
                selected_customer_id=customer_id,
            )
    except RemoteAPIError as exc:
        st.session_state["bva_action_message"] = ("error", str(exc))


def _render_customer_disambiguation(
    disambig: CustomerDisambiguation, db_path: Path
) -> None:
    """Render duplicate/existing customer disambiguation (buttons + Naya customer)."""
    form_name = st.session_state.get("bva_new_customer_form_name")
    if form_name is not None:
        _render_new_customer_form(form_name or disambig.spoken_name, db_path)
        return

    with st.container(border=True):
        st.warning(
            f"Customer '{disambig.spoken_name}' ke liye kaunsa account select karein?"
        )
        for cand in disambig.candidates:
            note_part = f" ({cand.phone})" if cand.phone else ""
            label = f"{cand.name}{note_part} — Balance: Rs {cand.balance}"
            st.button(
                label,
                key=f"bva_disambig_exist_{cand.customer_id}",
                on_click=_on_select_existing_customer,
                args=(cand.customer_id, db_path),
                use_container_width=True,
            )

        c_new, c_cancel = st.columns(2)
        c_new.button(
            "Naya customer",
            type="primary",
            key="bva_disambig_create_new_btn",
            on_click=_on_open_new_customer_form,
            args=(disambig.spoken_name,),
            use_container_width=True,
        )
        c_cancel.button(
            "Cancel",
            key="bva_disambig_cancel_btn",
            on_click=_on_clear_last_result,
            use_container_width=True,
        )


def _render_unknown_customer_step(
    conn, parsed: ParsedCommand, db_path: Path
) -> None:
    """Render Step c: unknown customer prompt with [Haan] and [Sahi naam likhein]."""
    unresolved_name = (parsed.customer_name or "").strip()
    form_name = st.session_state.get("bva_new_customer_form_name")
    if form_name is not None:
        _render_new_customer_form(form_name or unresolved_name.title(), db_path)
        return

    with st.container(border=True):
        if st.session_state.get("bva_sahi_naam_open"):
            st.warning(f"'{unresolved_name}' ki jagah sahi customer select ya likhein:")
            cust_suggestions = [
                s
                for s in find_fuzzy_suggestions(conn, unresolved_name)
                if s.entity_kind == "customer"
            ]
            for s_idx, suggestion in enumerate(cust_suggestions):
                for c_idx, cand in enumerate(suggestion.candidates):
                    st.button(
                        cand,
                        type="primary" if (s_idx == 0 and c_idx == 0) else "secondary",
                        key=f"bva_unres_cust_{s_idx}_cand_{c_idx}",
                        on_click=_on_apply_suggestion,
                        args=(unresolved_name, cand, db_path),
                        use_container_width=True,
                    )

            c_inp, c_btn = st.columns([3, 1])
            c_inp.text_input(
                "Correct customer name",
                key="bva_customer_correction_input",
                placeholder="Sahi naam likhein",
                label_visibility="collapsed",
            )
            c_btn.button(
                "Update",
                key="bva_customer_correction_btn",
                on_click=_on_replace_customer,
                args=(unresolved_name, db_path),
                use_container_width=True,
            )
            st.button(
                "Cancel",
                key="bva_unres_cust_cancel_btn",
                on_click=_on_clear_last_result,
                use_container_width=True,
            )
            return

        st.warning(
            f"Ye naam ('{unresolved_name}') record mein nahi hai. Naya customer add karein?"
        )
        c_yes, c_fix, c_cancel = st.columns(3)
        c_yes.button(
            "Haan",
            type="primary",
            key="bva_unres_cust_haan_btn",
            on_click=_on_open_new_customer_form,
            args=(unresolved_name.title(),),
            use_container_width=True,
        )
        c_fix.button(
            "Sahi naam likhein",
            key="bva_unres_cust_fix_btn",
            on_click=_on_open_sahi_naam,
            use_container_width=True,
        )
        c_cancel.button(
            "Cancel",
            key="bva_unres_cust_cancel_btn",
            on_click=_on_clear_last_result,
            use_container_width=True,
        )


def _render_process_result(
    conn, store: ProposalStore, res: ProcessUIResult, db_path: Path
) -> None:
    parsed = res.parsed
    current_cmd = st.session_state.get("bva_command_text", parsed.raw_text)

    if res.answer:
        st.success(res.answer)
        _render_details_expander(res, db_path)
        return

    if res.undo_proposal is not None and res.undo_proposal.status == "pending":
        undo_prop = res.undo_proposal
        with st.container(border=True):
            st.subheader("Undo Preview — Confirm?")
            st.write(
                "Reverse the last non-reversed transaction via an append-only reversal."
            )
            u_confirm, u_cancel = st.columns(2)
            if u_confirm.button(
                "Confirm Undo",
                type="primary",
                key="bva_agent_undo_confirm_btn",
                use_container_width=True,
            ):
                outcome = confirm_ui_undo(
                    conn,
                    _get_undo_store(),
                    undo_prop.proposal_id,
                    remote_client=_ui_remote_client(),
                )
                if outcome.ok and outcome.result is not None:
                    st.session_state["bva_action_message"] = (
                        "success",
                        f"Reversed via transaction #{outcome.result.transaction.id}.",
                    )
                    st.session_state["bva_last_result"] = None
                else:
                    st.session_state["bva_action_message"] = (
                        "error",
                        outcome.error or "Undo failed.",
                    )
                st.rerun()

            if u_cancel.button(
                "Cancel",
                key="bva_agent_undo_cancel_btn",
                use_container_width=True,
            ):
                outcome = cancel_ui_undo(
                    _get_undo_store(),
                    undo_prop.proposal_id,
                    remote_client=_ui_remote_client(),
                )
                if outcome.ok:
                    st.session_state["bva_action_message"] = (
                        "info",
                        "Undo cancelled. Ledger unchanged.",
                    )
                    st.session_state["bva_last_result"] = None
                else:
                    st.session_state["bva_action_message"] = (
                        "error",
                        outcome.error or "Cancel failed.",
                    )
                st.rerun()
        _render_details_expander(res, db_path)
        return

    # Priority 3a: Unknown item or unit mismatch (single suggested fix button)
    unit_mismatches = _suggested_unit_answers(conn, parsed)
    if unit_mismatches:
        cat_name, raw_name, _, label = unit_mismatches[0]
        target_item = (
            raw_name
            if raw_name and raw_name.lower() in current_cmd.casefold()
            else cat_name
        )
        with st.container(border=True):
            st.warning(f"'{target_item}' ke liye '{label}' istemal karein?")
            c_unit, c_cancel = st.columns(2)
            c_unit.button(
                label,
                type="primary",
                key="bva_qa_unit_0",
                on_click=_on_quick_answer,
                args=(label, db_path, target_item),
                use_container_width=True,
            )
            c_cancel.button(
                "Cancel",
                key="bva_qa_unit_cancel_0",
                on_click=_on_clear_last_result,
                use_container_width=True,
            )
        _render_details_expander(res, db_path)
        return

    item_suggestions = [
        s for s in find_fuzzy_suggestions(conn, current_cmd) if s.entity_kind == "item"
    ]
    if item_suggestions:
        s = item_suggestions[0]
        suggested = s.candidates[0]
        with st.container(border=True):
            st.warning(f"Kya aapka matlab '{suggested}' tha ('{s.token}' ki jagah)?")
            c_fix, c_cancel = st.columns(2)
            c_fix.button(
                suggested,
                type="primary",
                key="bva_fuzzy_0_0_item_yes",
                on_click=_on_apply_suggestion,
                args=(s.token, suggested, db_path),
                use_container_width=True,
            )
            c_cancel.button(
                "Cancel",
                key="bva_fuzzy_0_0_item_cancel",
                on_click=_on_clear_last_result,
                use_container_width=True,
            )
        _render_details_expander(res, db_path)
        return

    unresolved_items = [
        slot
        for slot in parsed.items
        if slot.resolution is None or slot.resolution.match is None
    ]
    if unresolved_items:
        with st.container(border=True):
            st.warning(
                f"Item '{unresolved_items[0].raw_name}' catalogue mein nahi mila. "
                "Upar sahi naam likh kar dubara Process karein."
            )
            st.button(
                "Cancel",
                key="bva_item_unknown_cancel_btn",
                on_click=_on_clear_last_result,
                use_container_width=True,
            )
        _render_details_expander(res, db_path)
        return

    saved_new_customer = st.session_state.get("bva_saved_new_customer")
    missing_qty_or_item = (
        parsed.intent in ("credit_sale", "cash_sale", "stock_purchase")
        and (
            not parsed.items
            or any(slot.quantity is None for slot in parsed.items)
            or "quantity" in parsed.missing_slots
            or "items" in parsed.missing_slots
        )
    ) or (bool(saved_new_customer) and not res.error and not parsed.items)
    if missing_qty_or_item and res.proposal is None:
        with st.container(border=True):
            st.warning(
                "Item aur quantity (maslan: '1 litre doodh' ya '2 kilo chawal') "
                "likh kar dubara Process karein."
            )
            st.button(
                "Cancel",
                key="bva_item_unknown_cancel_btn",
                on_click=_on_clear_last_result,
                use_container_width=True,
            )
        _render_details_expander(res, db_path)
        return

    # Priority 3b: Multiple matching customers
    if res.customer_disambiguation is not None:
        _render_customer_disambiguation(res.customer_disambiguation, db_path)
        _render_details_expander(res, db_path)
        return

    # Priority 3c: Unknown customer name (never shown for cash_sale or after Save)
    if (
        parsed.intent != "cash_sale"
        and parsed.customer_name
        and (parsed.customer_resolution is None or parsed.customer_resolution.match is None)
        and (res.proposal is None or not res.proposal.pending_customer_name)
        and not saved_new_customer
    ):
        _render_unknown_customer_step(conn, parsed, db_path)
        _render_details_expander(res, db_path)
        return

    # Priority 3d: Cash or credit missing
    has_payment_q = any(
        "cash" in q.lower() and "udhaar" in q.lower() for q in parsed.questions
    ) or (parsed.intent == "unknown" and "payment_type" in parsed.missing_slots)
    if has_payment_q:
        with st.container(border=True):
            st.warning("Ye cash sale hai ya udhaar?")
            c_udhaar, c_cash, c_cancel = st.columns(3)
            c_udhaar.button(
                "Udhaar",
                type="primary",
                key="bva_qa_udhaar_0",
                on_click=_on_quick_answer,
                args=("udhaar", db_path),
                use_container_width=True,
            )
            c_cash.button(
                "Cash",
                key="bva_qa_cash_0",
                on_click=_on_quick_answer,
                args=("cash", db_path),
                use_container_width=True,
            )
            c_cancel.button(
                "Cancel",
                key="bva_qa_pay_cancel_0",
                on_click=_on_clear_last_result,
                use_container_width=True,
            )
        _render_details_expander(res, db_path)
        return

    # Any remaining non-proposal question/error
    if res.proposal is None or res.proposal.status != "pending":
        if parsed.questions:
            st.warning(parsed.questions[0])
        elif res.error:
            st.error(res.error)
        _render_details_expander(res, db_path)
        return

    # Final Step: ONE Summary Card with [Confirm] and [Cancel]
    prop = res.proposal
    with st.container(border=True):
        st.subheader("Invoice Preview — Confirm?")
        if prop.pending_customer_name:
            note_suffix = (
                f" ({prop.pending_customer_phone})"
                if prop.pending_customer_phone
                else ""
            )
            customer_label = (
                f"{prop.pending_customer_name}{note_suffix} "
                "(new — added to Udhaar Khata on Confirm)"
            )
        else:
            customer_label = prop.customer_name or "Walk-in"
        type_label = {
            "cash_sale": "Cash",
            "credit_sale": "Udhaar",
            "payment_received": "Payment Received",
            "stock_purchase": "Stock Purchase",
        }.get(prop.type, prop.type)
        st.markdown(
            f"**Customer:** {customer_label} &nbsp;|&nbsp; **Type:** {type_label}"
        )
        if prop.lines:
            st.table(
                [
                    {
                        "Item": line.item_name,
                        "Qty": _format_decimal(line.quantity),
                        "Unit": line.unit,
                        "Rate (Rs)": line.unit_price,
                        "Line Total (Rs)": line.line_total,
                    }
                    for line in prop.lines
                ]
            )
        st.markdown(f"### **Total: Rs {prop.total_amount}**")

        c_confirm, c_cancel = st.columns(2)
        if c_confirm.button(
            "Confirm",
            type="primary",
            key="bva_confirm_btn",
            use_container_width=True,
        ):
            outcome = confirm_ui_proposal(
                conn,
                store,
                prop.proposal_id,
                remote_client=_ui_remote_client(),
            )
            if outcome.ok and outcome.result is not None:
                st.session_state["bva_action_message"] = (
                    "success",
                    f"Committed transaction #{outcome.result.transaction_result.transaction.id} "
                    f"(Rs {outcome.result.transaction_result.transaction.total_amount}).",
                )
                st.session_state["bva_last_result"] = None
                _reset_flow_substates()
            else:
                st.session_state["bva_action_message"] = (
                    "error",
                    outcome.error or "Confirmation failed.",
                )
            st.rerun()

        if c_cancel.button(
            "Cancel",
            key="bva_cancel_btn",
            use_container_width=True,
        ):
            outcome = cancel_ui_proposal(
                store,
                prop.proposal_id,
                remote_client=_ui_remote_client(),
            )
            if outcome.ok:
                st.session_state["bva_action_message"] = (
                    "info",
                    "Proposal cancelled. Nothing written to ledger.",
                )
                st.session_state["bva_last_result"] = None
                _reset_flow_substates()
            else:
                st.session_state["bva_action_message"] = (
                    "error",
                    outcome.error or "Cancel failed.",
                )
            st.rerun()

    _render_details_expander(res, db_path)


def render_app(db_path: Path | None = None) -> None:
    """Render the Streamlit BVA shopkeeper interface."""
    st.set_page_config(page_title="Business Voice Assistant", layout="wide")
    st.markdown(
        """
        <style>
        html, body, [data-testid="stAppViewContainer"],
        h1, h2, h3, h4, p, label, button, input, table, th, td {
            font-family: Inter, "Segoe UI", system-ui, sans-serif;
        }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #EEF2FF 0%, #F5F7FB 100%);
            color: #1E293B;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        .stMainBlockContainer,
        .block-container {
            padding-top: 3.75rem;
            padding-bottom: 2.5rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
            max-width: 1180px;
        }
        .bva-header {
            margin-bottom: 1.1rem;
        }
        .bva-header::before {
            content: "";
            display: block;
            width: 48px;
            height: 3px;
            border-radius: 3px;
            background-color: #5271FF;
            margin-bottom: 0.55rem;
        }
        .bva-header h1 {
            font-size: 1.95rem;
            font-weight: 700;
            line-height: 1.3;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
            color: #0F172A;
        }
        .bva-subtitle {
            font-size: 0.95rem;
            color: #64748B;
            margin: 0;
        }
        div[data-testid="stTabs"] [role="tablist"] {
            gap: 12px !important;
            background-color: #FFFFFF !important;
            padding: 0.4rem 0.5rem !important;
            border-radius: 12px !important;
            border: 1px solid rgba(226, 232, 240, 0.75) !important;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08) !important;
            margin-bottom: 1.1rem !important;
            flex-wrap: wrap;
        }
        div[data-testid="stTabs"] [role="tablist"]::after {
            display: none !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"] {
            border-radius: 9px !important;
            padding: 0.55rem 1.1rem !important;
            height: auto !important;
            font-weight: 500 !important;
            color: #475569 !important;
            background: transparent !important;
            border: none !important;
            transition: color 0.15s ease, background-color 0.15s ease;
        }
        div[data-testid="stTabs"] [data-testid="stTab"] p {
            color: inherit !important;
            font-weight: inherit !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator {
            display: none !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"]:not([aria-selected="true"]):not([data-selected]):hover,
        div[data-testid="stTabs"] [data-testid="stTab"][data-hovered]:not([aria-selected="true"]):not([data-selected]) {
            color: #5271FF !important;
            background-color: rgba(82, 113, 255, 0.07) !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
        div[data-testid="stTabs"] [data-testid="stTab"][data-selected] {
            background-color: #5271FF !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p,
        div[data-testid="stTabs"] [data-testid="stTab"][data-selected] p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"],
        [data-testid="stVerticalBlockBorderWrapper"] {
            position: relative;
            z-index: 1;
            background-color: #FFFFFF !important;
            border: 1px solid rgba(226, 232, 240, 0.7) !important;
            border-radius: 12px !important;
            padding: 1.15rem 1.35rem !important;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08) !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"],
        div[role="listbox"] {
            z-index: 1000050 !important;
            background-color: #FFFFFF !important;
        }
        div[data-baseweb="popover"] {
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14) !important;
            border-radius: 10px !important;
        }
        div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"]:has(.st-key-bva_mic_recorder, [data-testid="stCustomComponentV1"]) {
            background-color: #F5F7FF !important;
            border: 1px solid rgba(82, 113, 255, 0.16) !important;
        }
        div[data-testid="stButton"] button[kind="primary"] {
            background-color: #5271FF;
            border-color: #5271FF;
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
        }
        div[data-testid="stButton"] button[kind="primary"]:hover {
            background-color: #405EE8;
            border-color: #405EE8;
        }
        div[data-testid="stButton"] button:focus-visible {
            outline: none;
            box-shadow: 0 0 0 3px rgba(82, 113, 255, 0.28);
        }
        div[data-testid="stButton"] button[kind="secondary"] {
            background-color: #FFFFFF;
            color: #1E293B;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            font-weight: 500;
        }
        div[data-testid="stButton"] button[kind="secondary"]:hover {
            border-color: #5271FF;
            color: #5271FF;
        }
        .st-key-bva_cancel_btn button,
        .st-key-bva_agent_undo_cancel_btn button,
        .st-key-bva_undo_cancel_btn button,
        .st-key-bva_new_cust_cancel_btn button,
        .st-key-bva_unres_cust_cancel_btn button,
        .st-key-bva_disambig_cancel_btn button,
        .st-key-bva_item_unknown_cancel_btn button,
        [class^="st-key-bva_qa_pay_cancel_"] button,
        [class*=" st-key-bva_qa_pay_cancel_"] button,
        [class^="st-key-bva_qa_unit_cancel_"] button,
        [class*=" st-key-bva_qa_unit_cancel_"] button,
        [class^="st-key-bva_fuzzy_"][class*="_item_cancel"] button,
        [class*=" st-key-bva_fuzzy_"][class*="_item_cancel"] button {
            border: 1px solid #E53935 !important;
            color: #E53935 !important;
            background-color: #FFFFFF !important;
        }
        .st-key-bva_cancel_btn button:hover,
        .st-key-bva_agent_undo_cancel_btn button:hover,
        .st-key-bva_undo_cancel_btn button:hover,
        .st-key-bva_new_cust_cancel_btn button:hover,
        .st-key-bva_unres_cust_cancel_btn button:hover,
        .st-key-bva_disambig_cancel_btn button:hover,
        .st-key-bva_item_unknown_cancel_btn button:hover,
        [class^="st-key-bva_qa_pay_cancel_"] button:hover,
        [class*=" st-key-bva_qa_pay_cancel_"] button:hover,
        [class^="st-key-bva_qa_unit_cancel_"] button:hover,
        [class*=" st-key-bva_qa_unit_cancel_"] button:hover,
        [class^="st-key-bva_fuzzy_"][class*="_item_cancel"] button:hover,
        [class*=" st-key-bva_fuzzy_"][class*="_item_cancel"] button:hover {
            background-color: #FEF2F2 !important;
            border-color: #D32F2F !important;
        }
        .st-key-bva_command_text input:focus,
        .st-key-bva_bal_search input:focus,
        .st-key-bva_stock_search input:focus,
        .st-key-bva_stock_upd_search input:focus,
        .st-key-bva_stock_del_search input:focus {
            border-color: #5271FF !important;
            box-shadow: 0 0 0 2px rgba(82, 113, 255, 0.22) !important;
        }
        [data-testid="stTable"] table {
            border-radius: 10px;
            overflow: hidden;
        }
        [data-testid="stTable"] th {
            font-weight: 600;
            background-color: #F5F7FF;
            color: #1E293B;
        }
        </style>
        <div class="bva-header">
            <h1>Business Voice Assistant</h1>
            <p class="bva-subtitle">Kirana Ledger — Voice &amp; text ledger assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    parser_mode = st.sidebar.radio(
        "Parser Mode",
        options=("Agent (LLM)", "Rules only"),
        index=0,
        key="bva_parser_mode",
    )
    if parser_mode == "Agent (LLM)":
        _get_llm_client()
        llm_warning = st.session_state.get("bva_llm_warning")
        if llm_warning:
            st.sidebar.warning(llm_warning)

    resolved_db = db_path or Path(os.environ.get("BVA_DB_PATH", "bva.db"))
    store = _get_store()
    remote_client = _ui_remote_client()

    try:
        conn_ctx = closing(_open_ui_conn(resolved_db))
    except RemoteAPIError as exc:
        st.error(f"Backend unavailable: {exc}")
        return

    with conn_ctx as conn:

        action_msg = st.session_state.pop("bva_action_message", None)
        if action_msg is not None:
            level, text = action_msg
            getattr(st, level)(text)

        tab_cmd, tab_bal, tab_stock, tab_undo, tab_coll = st.tabs(
            ["Voice Command", "Udhaar Khata", "Stock", "Undo", "Today's Collection"],
            key="bva_active_tab",
            on_change="rerun",
        )

        with tab_cmd:
            with st.container(border=True):
                mic_payload = _bva_mic_recorder(key="bva_mic_recorder", default=None)
                if mic_payload is not None:
                    mic_sig = (
                        (
                            str(mic_payload.get("audio_b64", ""))[:64],
                            len(str(mic_payload.get("audio_b64", ""))),
                            str(mic_payload.get("mime_type", "")),
                            mic_payload.get("duration"),
                        )
                        if isinstance(mic_payload, dict)
                        else repr(mic_payload)[:128]
                    )
                    if mic_sig != st.session_state.get("bva_last_mic_payload_sig"):
                        st.session_state["bva_last_mic_payload_sig"] = mic_sig
                        decoded = decode_recorded_audio_payload(mic_payload)
                        if decoded.ok:
                            st.session_state["bva_recorded_audio"] = decoded.audio_bytes
                            st.session_state["bva_recorded_audio_name"] = decoded.filename
                        else:
                            st.error(decoded.error or "Invalid audio recording.")

                if st.session_state.get("bva_recorded_audio"):
                    st.audio(st.session_state["bva_recorded_audio"])

                if st.button("Transcribe", key="bva_transcribe_btn", use_container_width=True):
                    audio_bytes = st.session_state.get("bva_recorded_audio")
                    audio_name = st.session_state.get("bva_recorded_audio_name")
                    if not audio_bytes:
                        st.warning("Please record audio first.")
                    elif not audio_name:
                        st.warning("Recorded audio filename missing; please record again.")
                    else:
                        result = transcribe_audio(
                            conn,
                            audio_bytes,
                            _get_transcriber(),
                            filename=audio_name,
                            remote_client=remote_client,
                        )
                        if result.ok:
                            st.session_state["bva_command_text"] = result.transcript
                            st.session_state["bva_last_result"] = None
                            st.info(
                                "Transcribed. Review or edit the text below, then click Process."
                            )
                        else:
                            st.error(result.error or "Transcription failed.")

            with st.container(border=True):
                st.text_input(
                    "Shopkeeper command",
                    key="bva_command_text",
                    placeholder="e.g. do kilo chawal Ali ke khate mein likh do",
                )
                st.button(
                    "Process",
                    type="primary",
                    key="bva_process_btn",
                    on_click=_on_process_command,
                    args=(resolved_db,),
                    use_container_width=True,
                )

            last_result = st.session_state.get("bva_last_result")
            if last_result is not None:
                _render_process_result(conn, store, last_result, resolved_db)

        with tab_bal:
            with st.container(border=True):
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
                    for r in rows:
                        with st.expander(f"{r.name} — Ledger (Balance: Rs {r.balance})"):
                            entries = get_customer_ledger_entries(conn, r.customer_id)
                            if entries:
                                st.table(
                                    [
                                        {
                                            "Date": e.date_str,
                                            "Description": e.description,
                                            "Amount (Rs)": e.amount,
                                            "Running Balance (Rs)": e.running_balance,
                                        }
                                        for e in entries
                                    ]
                                )
                            else:
                                st.info("No ledger entries for this customer yet.")
                else:
                    st.info("No customers found.")

        with tab_stock:
            with st.container(border=True):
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

            with st.container(border=True):
                st.subheader("Add New Item / Stock")
                with st.form("bva_add_stock_form", clear_on_submit=True):
                    c1, c2 = st.columns(2)
                    new_name = c1.text_input("Item name", key="bva_stock_add_name")
                    new_unit = c2.selectbox(
                        "Unit",
                        options=("kg", "litre", "packet", "piece"),
                        key="bva_stock_add_unit",
                    )
                    c3, c4 = st.columns(2)
                    new_price = c3.number_input(
                        "Catalogue price (Rs)",
                        min_value=0,
                        step=1,
                        value=0,
                        key="bva_stock_add_price",
                    )
                    new_qty = c4.number_input(
                        "Initial stock quantity",
                        min_value=0.0,
                        step=1.0,
                        value=0.0,
                        key="bva_stock_add_qty",
                    )
                    if st.form_submit_button(
                        "Add Item", type="primary", use_container_width=True
                    ):
                        add_res = add_stock_item_ui(
                            conn,
                            name=new_name,
                            unit=new_unit,
                            price=int(new_price),
                            stock=str(new_qty),
                            remote_client=remote_client,
                        )
                        if add_res.ok:
                            st.session_state["bva_action_message"] = (
                                "success",
                                add_res.message,
                            )
                            st.rerun()
                        else:
                            st.error(add_res.error or "Could not add item.")

            if list_items(conn):
                with st.container(border=True):
                    st.subheader("Update Stock Quantity")
                    st.text_input(
                        "Item naam likhein",
                        key="bva_stock_upd_search",
                        on_change=_on_stock_upd_search_change,
                        placeholder="e.g. chawal, doodh, brush",
                    )
                    upd_query = _sync_stock_search_pick(
                        "bva_stock_upd_search",
                        "bva_stock_upd_last_search",
                        "bva_stock_upd_pick",
                    )
                    if not upd_query:
                        st.caption("Item search karne ke liye upar naam likhein.")
                    else:
                        upd_matches = list_items(conn, upd_query)[:8]
                        if not upd_matches:
                            st.info("Koi matching item nahi mila.")
                        else:
                            upd_by_id = {it.id: it for it in upd_matches}
                            upd_labels = {
                                it.id: (
                                    f"{it.name} — {_format_decimal(it.stock)} {it.unit}, "
                                    f"Rs {it.price}"
                                )
                                for it in upd_matches
                            }
                            upd_id = st.radio(
                                "Matching items",
                                options=list(upd_by_id.keys()),
                                index=None,
                                format_func=lambda iid: upd_labels[iid],
                                key="bva_stock_upd_pick",
                            )
                            if upd_id in upd_by_id:
                                current_item = upd_by_id[upd_id]
                                if (
                                    st.session_state.get("bva_stock_upd_qty_item_id")
                                    != current_item.id
                                    or "bva_stock_update_qty" not in st.session_state
                                ):
                                    st.session_state["bva_stock_upd_qty_item_id"] = (
                                        current_item.id
                                    )
                                    st.session_state["bva_stock_update_qty"] = float(
                                        current_item.stock
                                    )
                                st.markdown(
                                    f"**{current_item.name}** — Current stock: "
                                    f"`{_format_decimal(current_item.stock)} {current_item.unit}` "
                                    f"| Price: **Rs {current_item.price}**"
                                )
                                upd_qty = st.number_input(
                                    f"New stock quantity ({current_item.unit})",
                                    min_value=0.0,
                                    step=1.0,
                                    key="bva_stock_update_qty",
                                )
                                if st.button(
                                    "Update Stock",
                                    key="bva_stock_update_btn",
                                    use_container_width=True,
                                ):
                                    upd_res = update_stock_quantity_ui(
                                        conn,
                                        item_id=current_item.id,
                                        new_stock=str(upd_qty),
                                        remote_client=remote_client,
                                    )
                                    if upd_res.ok:
                                        st.session_state["bva_action_message"] = (
                                            "success",
                                            upd_res.message,
                                        )
                                        st.rerun()
                                    else:
                                        st.error(
                                            upd_res.error or "Could not update stock."
                                        )

                with st.container(border=True):
                    st.subheader("Delete / Archive Stock Item")
                    st.text_input(
                        "Item naam likhein",
                        key="bva_stock_del_search",
                        on_change=_on_stock_del_search_change,
                        placeholder="e.g. chawal, doodh, brush",
                    )
                    del_query = _sync_stock_search_pick(
                        "bva_stock_del_search",
                        "bva_stock_del_last_search",
                        "bva_stock_del_pick",
                    )
                    if not del_query:
                        st.caption("Item search karne ke liye upar naam likhein.")
                    else:
                        del_matches = list_items(conn, del_query)[:8]
                        if not del_matches:
                            st.info("Koi matching item nahi mila.")
                        else:
                            del_by_id = {it.id: it for it in del_matches}
                            del_labels = {
                                it.id: (
                                    f"{it.name} — {_format_decimal(it.stock)} {it.unit}, "
                                    f"Rs {it.price}"
                                )
                                for it in del_matches
                            }
                            del_id = st.radio(
                                "Matching items",
                                options=list(del_by_id.keys()),
                                index=None,
                                format_func=lambda iid: del_labels[iid],
                                key="bva_stock_del_pick",
                            )
                            if del_id in del_by_id:
                                del_item = del_by_id[del_id]
                                st.markdown(
                                    f"**{del_item.name}** — Current stock: "
                                    f"`{_format_decimal(del_item.stock)} {del_item.unit}` "
                                    f"| Price: **Rs {del_item.price}**"
                                )
                                if st.button(
                                    "Delete / Archive Item",
                                    key="bva_stock_delete_btn",
                                    use_container_width=True,
                                ):
                                    del_res = delete_stock_item_ui(
                                        conn,
                                        item_id=del_item.id,
                                        remote_client=remote_client,
                                    )
                                    if del_res.ok:
                                        st.session_state["bva_action_message"] = (
                                            "info"
                                            if del_res.action == "archived"
                                            else "success",
                                            del_res.message,
                                        )
                                        st.rerun()
                                    else:
                                        st.error(
                                            del_res.error or "Could not remove item."
                                        )

        with tab_undo:
            with st.container(border=True):
                st.write("Reverse the last non-reversed transaction via a reversal entry.")
                if st.button("Undo last transaction", key="bva_undo_request_btn"):
                    st.session_state["bva_undo_pending_confirm"] = True

                if st.session_state.get("bva_undo_pending_confirm"):
                    st.warning("Are you sure you want to undo the last transaction?")
                    u_confirm, u_cancel = st.columns(2)
                    if u_confirm.button(
                        "Confirm Undo", type="primary", key="bva_undo_confirm_btn"
                    ):
                        undo_res = execute_undo(conn, remote_client=remote_client)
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

        with tab_coll:
            with st.container(border=True):
                collection = get_todays_collection_view(conn)
                c_total, c_cash, c_pay = st.columns(3)
                c_total.metric(
                    f"Today's Collection ({collection.date} PKT)",
                    f"Rs {collection.total_collection}",
                )
                c_cash.metric("Cash Sales", f"Rs {collection.cash_sales}")
                c_pay.metric("Payments Received", f"Rs {collection.payments_received}")

                if collection.has_reversal_today:
                    st.info(
                        "Note: One or more of today's cash entries were reversed via undo; "
                        "the total above reflects the reversal."
                    )

                if collection.entries:
                    st.table(
                        [
                            {
                                "Time (PKT)": e.time_str,
                                "Customer": e.customer_name,
                                "Items / Description": e.description,
                                "Amount (Rs)": e.amount,
                            }
                            for e in collection.entries
                        ]
                    )
                else:
                    st.info("No cash entries recorded today.")
