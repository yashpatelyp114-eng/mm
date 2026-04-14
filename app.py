from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from takeoff_engine import (
    DrawingTakeoffResult,
    EngineConfig,
    TakeoffEngine,
    to_editable_rows,
)


load_dotenv()

st.set_page_config(page_title="Earthwork & Site Servicing Estimator", layout="wide")


DEFAULT_ESTIMATE: Dict[str, Any] = {
    "earthwork": {
        "total_site_area_m2": 0.0,
        "topsoil_stripping_area_m2": 0.0,
        "topsoil_stripping_volume_m3": 0.0,
        "cut_volume_m3_bank": 0.0,
        "fill_volume_m3_compacted": 0.0,
        "net_cut_fill_balance_m3_adjusted": 0.0,
        "existing_average_grade_m": 0.0,
        "proposed_average_grade_m": 0.0,
        "stockpile_volume_m3": 0.0,
        "haul_distance_km": 0.0,
        "rock_area_m2": 0.0,
        "contaminated_soil_area_m2": 0.0,
    },
    "servicing": {},
}


def ensure_state() -> None:
    st.session_state.setdefault("estimate", deepcopy(DEFAULT_ESTIMATE))
    st.session_state.setdefault("takeoff_rows", [])
    st.session_state.setdefault("takeoff_audit", [])
    st.session_state.setdefault("uploaded_pages", [])
    st.session_state.setdefault("last_takeoff", None)


ensure_state()


def apply_row_to_estimate(path: str, value: Any) -> None:
    keys = path.split(".")
    node = st.session_state["estimate"]
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = float(value) if value is not None else 0.0


def render_main_estimator_tab() -> None:
    st.header("Earthwork & Site Servicing Estimator")
    st.caption("Use manual input, AI takeoff, or both. All values remain editable.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Earthwork Quantities")
        for key, val in st.session_state["estimate"]["earthwork"].items():
            st.session_state["estimate"]["earthwork"][key] = st.number_input(
                key.replace("_", " ").title(),
                value=float(val),
                key=f"ew_{key}",
            )

    with col2:
        st.subheader("Site Servicing (AI-populated + editable)")
        servicing = st.session_state["estimate"].get("servicing", {})
        if not servicing:
            st.info("No utility quantities yet. Run AI takeoff and click Apply.")
        for util, util_vals in servicing.items():
            st.markdown(f"**{util.title()}**")
            for field, value in util_vals.items():
                new_val = st.number_input(
                    f"{util.title()} - {field}",
                    value=float(value),
                    key=f"sv_{util}_{field}",
                )
                st.session_state["estimate"]["servicing"][util][field] = new_val

    st.subheader("What-if Controls")
    swell = st.slider("Swell / Shrink factor adjustment (%)", -20, 20, 0)
    haul_rate = st.slider("Haul cost sensitivity (%)", -30, 30, 0)
    st.caption(f"Scenario modifiers active → swell/shrink: {swell}%, haul rate: {haul_rate}%")


def render_takeoff_tab() -> None:
    st.header("Upload Drawings & AI Takeoff")
    st.caption("Upload PDFs or images, run AI quantity extraction, review confidence, and apply to estimate.")

    provider = st.selectbox("Vision Provider", ["openai", "anthropic"], index=0)
    model = st.selectbox(
        "Model",
        ["gpt-4o", "gpt-4o-mini", "claude-3-5-sonnet-latest", "claude-4-sonnet"],
        index=0,
    )

    uploads = st.file_uploader(
        "Drop site drawings (PDF/PNG/JPG/TIFF)",
        type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"],
        accept_multiple_files=True,
    )

    if uploads:
        total_size_mb = sum(u.size for u in uploads) / (1024 * 1024)
        if total_size_mb > 50:
            st.error(f"Total upload size is {total_size_mb:.1f} MB. Limit is 50 MB.")
            return

    col_left, col_right = st.columns([1.2, 1.4])

    with col_left:
        st.subheader("Drawing Preview")
        if uploads:
            engine = TakeoffEngine(EngineConfig(provider=provider, model=model))
            pages = engine.process_uploads(uploads)
            st.session_state["uploaded_pages"] = pages
            zoom = st.slider("Preview zoom", 25, 200, 100)
            for p in pages:
                st.markdown(f"**{p.source_name} — {p.page_label}**")
                width = max(120, int(p.image.width * (zoom / 100) * 0.3))
                st.image(p.image, width=width)
        else:
            st.info("No drawings uploaded yet.")

    with col_right:
        st.subheader("AI Extracted Quantities")
        run_clicked = st.button("Run AI Quantity Takeoff", type="primary", use_container_width=True)

        if run_clicked:
            pages = st.session_state.get("uploaded_pages", [])
            if not pages:
                st.warning("Upload drawings first.")
            else:
                engine = TakeoffEngine(EngineConfig(provider=provider, model=model))
                progress = st.progress(0)
                status = st.empty()
                try:
                    status.info("Preparing pages and text layers...")
                    progress.progress(20)
                    status.info("Sending drawings to vision model...")
                    result, audit = engine.run_takeoff(pages)
                    progress.progress(90)
                    rows = to_editable_rows(result)
                    st.session_state["takeoff_rows"] = rows
                    st.session_state["last_takeoff"] = result
                    st.session_state["takeoff_audit"].append(audit)
                    progress.progress(100)
                    status.success("Takeoff complete. Review and apply quantities below.")
                except Exception as exc:
                    status.error(f"Takeoff failed: {exc}")

        rows: List[Dict[str, Any]] = st.session_state.get("takeoff_rows", [])
        if rows:
            df = pd.DataFrame(rows)
            styled = df.copy()
            styled["status"] = styled["status"].map(
                {"high": "🟢 high", "medium": "🟡 medium", "low": "🔴 low"}
            )
            edited_df = st.data_editor(
                styled,
                use_container_width=True,
                hide_index=True,
                disabled=["quantity", "unit", "confidence", "rationale"],
                key="takeoff_editor",
            )

            c1, c2 = st.columns(2)
            with c1:
                if st.button("Apply All to Estimate", use_container_width=True):
                    for _, row in edited_df.iterrows():
                        apply_row_to_estimate(row["key"], row["value"])
                    st.success("All reviewed quantities applied to estimate.")

            with c2:
                if st.button("Reject & Manual Override", use_container_width=True):
                    st.session_state["takeoff_rows"] = []
                    st.warning("AI values cleared. Continue with manual entry.")

            last: DrawingTakeoffResult | None = st.session_state.get("last_takeoff")
            if last:
                st.markdown("**Scale detection**")
                st.write(f"Detected scale: {last.detected_scale_text} (confidence: {last.scale_confidence:.0%})")
                if last.assumptions:
                    st.markdown("**Assumptions**")
                    for a in last.assumptions:
                        st.write(f"- {a}")

        if st.session_state["takeoff_audit"]:
            st.markdown("### Audit Log")
            for i, entry in enumerate(reversed(st.session_state["takeoff_audit"]), start=1):
                ts = datetime.fromisoformat(entry["timestamp_utc"]).strftime("%Y-%m-%d %H:%M UTC")
                src = ", ".join(entry["sources"])
                st.write(f"{i}. Extracted from {src} using {entry['model']} ({entry['provider']}) on {ts}")


st.title("Ontario Earthwork & Site Servicing Estimator")

tab1, tab2 = st.tabs(["Estimator", "Upload Drawings & AI Takeoff"])
with tab1:
    render_main_estimator_tab()
with tab2:
    render_takeoff_tab()

with st.expander("API Key Setup"):
    st.markdown(
        """
        1. Create a `.env` file in the project root (or export variables in your shell).
        2. Add keys as needed:
           - `OPENAI_API_KEY=...`
           - `ANTHROPIC_API_KEY=...`
        3. Launch app: `streamlit run app.py`
        """
    )
