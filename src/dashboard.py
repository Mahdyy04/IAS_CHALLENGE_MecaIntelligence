"""MecaIntelligence Safety Operations Center — real-time Streamlit dashboard."""

from __future__ import annotations

import html
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import init_db, list_events, update_status
from src.live_monitor import LiveMonitorEngine, MonitorConfig, render_zone_map
from src.zones import load_config

DEFAULT_DB_PATH = "events.db"
DEFAULT_CONFIG_PATH = "config/zones.yaml"


st.set_page_config(
    page_title="MecaIntelligence · Safety Operations Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_live_engine() -> LiveMonitorEngine:
    return LiveMonitorEngine()


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Layout & typography polish */
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1480px;
        }

        /* Hero bar */
        .hero-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #163a52 100%);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1.05rem 1.4rem;
            margin-bottom: 0.85rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .hero-title {
            color: #f8fafc;
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .hero-sub {
            color: #94a3b8;
            font-size: 0.86rem;
            margin: 0.15rem 0 0 0;
        }
        .hero-badges {
            display: flex;
            gap: 0.5rem;
            align-items: center;
            flex-wrap: wrap;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        .pill-live {
            background: rgba(220, 38, 38, 0.18);
            color: #fca5a5;
            border: 1px solid rgba(239, 68, 68, 0.55);
        }
        .pill-standby {
            background: rgba(100, 116, 139, 0.22);
            color: #cbd5e1;
            border: 1px solid rgba(148, 163, 184, 0.35);
        }
        .pill-model {
            background: rgba(14, 165, 233, 0.16);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.4);
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #ef4444;
            display: inline-block;
            animation: pulse 1.3s infinite;
        }
        @keyframes pulse {
            0% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.35; transform: scale(0.85); }
            100% { opacity: 1; transform: scale(1); }
        }

        /* Safety banner */
        .safety-notice {
            background: rgba(245, 158, 11, 0.10);
            border-left: 4px solid #f59e0b;
            border-radius: 6px;
            padding: 0.55rem 0.9rem;
            font-size: 0.85rem;
            margin-bottom: 1rem;
        }

        /* Live telemetry console */
        .log-console {
            background: #0b1120;
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 0.7rem 0.8rem;
            height: 350px;
            overflow-y: auto;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.77rem;
            line-height: 1.48;
            color: #e2e8f0;
        }
        .log-row {
            padding: 0.2rem 0;
            border-bottom: 1px solid rgba(30, 41, 59, 0.75);
            word-break: break-word;
        }
        .log-time {
            color: #64748b;
            margin-right: 0.4rem;
        }
        .log-tag {
            display: inline-block;
            min-width: 68px;
            text-align: center;
            padding: 0.05rem 0.35rem;
            border-radius: 4px;
            font-weight: 700;
            font-size: 0.69rem;
            margin-right: 0.45rem;
        }
        .tag-SYSTEM   { background: #1e293b; color: #94a3b8; }
        .tag-ZONE     { background: #1e3a5f; color: #7dd3fc; }
        .tag-DEBOUNCE { background: #451a03; color: #fbbf24; }
        .tag-DB       { background: #052e16; color: #4ade80; }
        .tag-SNAPSHOT { background: #3b0764; color: #d8b4fe; }
        .tag-COOLDOWN { background: #334155; color: #cbd5e1; }
        .tag-WARN     { background: #451a03; color: #fb923c; }
        .tag-ERROR    { background: #450a0a; color: #f87171; }
        .log-detail {
            color: #94a3b8;
            margin-left: 0.35rem;
        }

        /* Status & priority badges */
        .badge {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .st-pending     { background: #fef3c7; color: #92400e; }
        .st-new         { background: #fef3c7; color: #92400e; }
        .st-in_progress { background: #dbeafe; color: #1e40af; }
        .st-verified    { background: #dcfce7; color: #166534; }
        .st-rejected    { background: #fee2e2; color: #991b1b; }
        .st-closed      { background: #e2e8f0; color: #334155; }
        .pr-high        { background: #fee2e2; color: #991b1b; }
        .pr-medium      { background: #ffedd5; color: #9a3412; }
        .pr-low         { background: #dcfce7; color: #166534; }

        /* Action buttons */
        .st-key-confirm_event button {
            background-color: #15803d;
            border-color: #15803d;
            color: white;
        }
        .st-key-confirm_event button:hover {
            background-color: #166534;
            border-color: #166534;
            color: white;
        }
        .st-key-reject_event button {
            background-color: #b91c1c;
            border-color: #b91c1c;
            color: white;
        }
        .st-key-reject_event button:hover {
            background-color: #991b1b;
            border-color: #991b1b;
            color: white;
        }
        .st-key-close_event button {
            background-color: #475569;
            border-color: #475569;
            color: white;
        }
        .st-key-close_event button:hover {
            background-color: #334155;
            border-color: #334155;
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _discover_videos() -> list[str]:
    videos_dir = ROOT / "data" / "videos"
    if not videos_dir.exists():
        return []
    found = sorted(
        str(p.relative_to(ROOT))
        for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    )
    return found


def _render_log_console(logs: list[dict[str, str]], stage_filter: list[str]) -> None:
    filtered = [entry for entry in logs if not stage_filter or entry["stage"] in stage_filter]
    if not filtered:
        st.markdown(
            '<div class="log-console"><div class="log-row" style="color:#64748b;">'
            "Waiting for live stream events… Start the camera or sample video to watch "
            "ZONE → DEBOUNCE → SNAPSHOT → DB INSERT steps in real time.</div></div>",
            unsafe_allow_html=True,
        )
        return

    rows_html = []
    for entry in filtered[:120]:
        t = html.escape(entry["time"])
        stage = html.escape(entry["stage"])
        msg = html.escape(entry["message"])
        detail = f'<span class="log-detail">· {html.escape(entry["detail"])}</span>' if entry.get("detail") else ""
        rows_html.append(
            f'<div class="log-row">'
            f'<span class="log-time">{t}</span>'
            f'<span class="log-tag tag-{stage}">{stage}</span>'
            f'<span>{msg}</span>{detail}'
            f"</div>"
        )
    st.markdown(f'<div class="log-console">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def _resolve_image_path(image_path: str | None) -> Path | None:
    if not image_path:
        return None
    p = Path(str(image_path))
    if p.exists():
        return p
    alt = ROOT / p
    return alt if alt.exists() else None


def _render_live_panel(engine: LiveMonitorEngine, db_path: str, zones_config: dict | None) -> None:
    snap = engine.get_snapshot()
    stats = snap.stats

    # Top live KPI bar
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Stream", snap.status, stats.get("source_label", "—"))
    k2.metric("Inference FPS", f"{stats.get('fps', 0.0):.1f}", f"Frame #{stats.get('frames_processed', 0)}")
    k3.metric("People in Frame", int(stats.get("people_count", 0)), stats.get("resolution", "—"))
    occ_text = " · ".join(f"{z}:{c}" for z, c in snap.zone_occupancy.items()) if snap.zone_occupancy else "—"
    k4.metric("Zone Occupancy", sum(snap.zone_occupancy.values()), occ_text)
    k5.metric("Session Logged", int(stats.get("session_events", 0)), f"t={stats.get('video_time_s', 0.0):.1f}s")

    if snap.error:
        st.error(f"Stream error: {snap.error}")

    feed_col, telemetry_col = st.columns([1.6, 1.0], gap="medium")

    with feed_col:
        st.subheader("Live Camera & Detection Feed")
        if snap.frame_jpeg is not None:
            st.image(snap.frame_jpeg, width="stretch")
        else:
            if zones_config:
                st.image(
                    render_zone_map(zones_config),
                    caption="Standby — Zone geometry preview. Select Webcam or Sample Video in the sidebar and click Start Live Monitor.",
                    width="stretch",
                )
            else:
                st.info("Select a source in the sidebar and click **Start Live Monitor** to open the camera or video stream.")

    with telemetry_col:
        st.subheader("Active Rule & Debounce Gauges")
        if snap.active_rules:
            for rule_state in snap.active_rules:
                tid = rule_state["track_id"]
                ev = rule_state["event_type"]
                zid = rule_state["zone_id"]
                frames = int(rule_state["frames"])
                threshold = max(1, int(rule_state["threshold"]))
                cd = float(rule_state["cooldown_remaining_s"])

                if cd > 0:
                    st.caption(f"Track **#{tid}** · `{zid}` · `{ev}` — Cooldown **{cd:.1f}s** remaining")
                    st.progress(1.0)
                else:
                    ratio = min(1.0, frames / threshold)
                    st.caption(f"Track **#{tid}** · `{zid}` · `{ev}` — **{frames}/{threshold}** consecutive frames")
                    st.progress(ratio)
        else:
            st.caption("No active violation timers. When a tracked person enters a restricted or PPE-required zone, live debounce progress appears here.")

        st.subheader("Real-Time Pipeline & DB Log")
        stage_filter = st.multiselect(
            "Filter log stages",
            options=["SYSTEM", "ZONE", "DEBOUNCE", "SNAPSHOT", "DB", "COOLDOWN", "WARN", "ERROR"],
            default=[],
            key="live_log_stage_filter",
            label_visibility="collapsed",
            placeholder="All stages (SYSTEM, ZONE, DEBOUNCE, SNAPSHOT, DB…)",
        )
        _render_log_console(snap.logs, stage_filter)

    # Auto-updating latest logged SQLite events strip
    st.markdown("---")
    st.subheader("Live Event Feed (SQLite)")
    latest_events = list_events(path=db_path)[:6]
    if not latest_events:
        st.info("No events logged in the database yet. Start the live stream to watch new events appear here automatically.")
        return

    cards = st.columns(3)
    for idx, ev in enumerate(latest_events):
        with cards[idx % 3]:
            with st.container(border=True):
                ev_id = int(ev["id"])
                status = str(ev.get("status") or "pending")
                priority = str(ev.get("priority") or "medium")
                st.markdown(
                    f"**#{ev_id} · `{ev['event_type']}`** "
                    f'<span class="badge pr-{priority}">{priority}</span> '
                    f'<span class="badge st-{status}">{status}</span>',
                    unsafe_allow_html=True,
                )
                conf = ev.get("confidence")
                conf_txt = f"{conf:.0%}" if isinstance(conf, (int, float)) else "—"
                vt = ev.get("video_time_s")
                vt_txt = f"{vt:.1f}s" if isinstance(vt, (int, float)) else "—"
                st.caption(
                    f"Zone `{ev.get('zone_id')}` · Track `#{ev.get('track_id')}` · "
                    f"Conf `{conf_txt}` · t=`{vt_txt}` · `{ev.get('source')}`"
                )
                img = _resolve_image_path(ev.get("image_path"))
                if img is not None:
                    st.image(str(img), width="stretch")

                b1, b2, b3 = st.columns(3)
                if b1.button("Confirm", key=f"live_confirm_{ev_id}", width="stretch"):
                    update_status(ev_id, "verified", ev.get("comment"), db_path)
                    st.rerun()
                if b2.button("Reject", key=f"live_reject_{ev_id}", width="stretch"):
                    update_status(ev_id, "rejected", ev.get("comment"), db_path)
                    st.rerun()
                if b3.button("Close", key=f"live_close_{ev_id}", width="stretch"):
                    update_status(ev_id, "closed", ev.get("comment"), db_path)
                    st.rerun()


def _render_triage_tab(db_path: str) -> None:
    events = list_events(path=db_path)
    data = pd.DataFrame(events)

    if data.empty:
        st.info("No safety events yet. Open the **Live Monitor** tab or run `python -m src.pipeline` to generate events.")
        return

    # Filters
    f1, f2, f3, f4, f5 = st.columns([1, 1, 1, 1, 0.8])
    status_filter = f1.multiselect("Status", options=sorted(data["status"].dropna().unique()))
    zone_filter = f2.multiselect("Zone", options=sorted(data["zone_id"].dropna().unique()))
    priority_filter = f3.multiselect("Priority", options=sorted(data["priority"].dropna().unique()))
    type_filter = f4.multiselect("Event type", options=sorted(data["event_type"].dropna().unique()))

    filtered = data.copy()
    if status_filter:
        filtered = filtered[filtered["status"].isin(status_filter)]
    if zone_filter:
        filtered = filtered[filtered["zone_id"].isin(zone_filter)]
    if priority_filter:
        filtered = filtered[filtered["priority"].isin(priority_filter)]
    if type_filter:
        filtered = filtered[filtered["event_type"].isin(type_filter)]

    with f5:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "Export CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="mecaintelligence_events.csv",
            mime="text/csv",
            width="stretch",
        )

    # KPI metrics (preserves core KPIs + adds breakdown)
    open_count = int(filtered["status"].isin(["pending", "new", "verified", "in_progress"]).sum())
    verified_count = int((filtered["status"] == "verified").sum())
    rejected_count = int((filtered["status"] == "rejected").sum())
    closed_count = int((filtered["status"] == "closed").sum())
    rejected_ratio = rejected_count / len(filtered) if len(filtered) else 0.0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total events", len(filtered))
    m2.metric("Open events", open_count)
    m3.metric("Verified", verified_count)
    m4.metric("Rejected ratio", f"{rejected_ratio:.1%}")
    m5.metric("Closed", closed_count)

    left, right = st.columns([1.65, 1.0], gap="medium")
    with left:
        st.subheader("Safety events queue")
        columns = [
            "id",
            "timestamp",
            "source",
            "video_time_s",
            "event_type",
            "zone_id",
            "priority",
            "confidence",
            "status",
        ]
        if "selected_event_id" not in st.session_state:
            st.session_state.selected_event_id = None
        if "event_table_version" not in st.session_state:
            st.session_state.event_table_version = 0

        visible_events = filtered.reset_index(drop=True)
        event_table = st.dataframe(
            visible_events[[c for c in columns if c in visible_events]],
            width="stretch",
            hide_index=True,
            key=f"safety_events_{st.session_state.event_table_version}",
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "id": st.column_config.NumberColumn("ID", width="small"),
                "video_time_s": st.column_config.NumberColumn("Video (s)", format="%.1f s"),
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.0%%"),
            },
        )
        selected_rows = event_table.selection.rows
        if selected_rows:
            st.session_state.selected_event_id = int(visible_events.iloc[selected_rows[0]]["id"])

    with right:
        st.subheader("Event inspector")
        selected_id = st.session_state.selected_event_id
        selected_events = filtered[filtered["id"] == selected_id]
        if selected_events.empty:
            st.session_state.selected_event_id = None
            st.info("Select a row from the safety events queue to inspect its evidence snapshot and record a decision.")
        else:
            selected = selected_events.iloc[0]
            status = str(selected.get("status") or "pending")
            priority = str(selected.get("priority") or "medium")
            st.markdown(
                f"### Event #{selected_id} · `{selected['event_type']}`  \n"
                f'<span class="badge pr-{priority}">Priority: {priority}</span> '
                f'<span class="badge st-{status}">Status: {status}</span>',
                unsafe_allow_html=True,
            )

            img_path = _resolve_image_path(selected.get("image_path"))
            if img_path is not None:
                st.image(str(img_path), caption=f"Evidence snapshot — {img_path.name}", width="stretch")
            else:
                st.caption("No evidence snapshot image available on disk for this event.")

            with st.expander("Full event metadata", expanded=True):
                meta_cols = st.columns(2)
                meta_cols[0].markdown(
                    f"**Source:** `{selected.get('source')}`  \n"
                    f"**Zone:** `{selected.get('zone_id')}`  \n"
                    f"**Track ID:** `{selected.get('track_id')}`"
                )
                conf_v = selected.get("confidence")
                vt_v = selected.get("video_time_s")
                meta_cols[1].markdown(
                    f"**Confidence:** `{f'{conf_v:.1%}' if pd.notna(conf_v) else '—'}`  \n"
                    f"**Video time:** `{f'{vt_v:.2f}s' if pd.notna(vt_v) else '—'}`  \n"
                    f"**Logged at:** `{selected.get('timestamp')}`"
                )
                if pd.notna(selected.get("status_updated")) and selected.get("status_updated"):
                    st.caption(f"Last status update: `{selected.get('status_updated')}`")

            comment = st.text_input(
                "Operator comment",
                value=str(selected.get("comment") or ""),
                key=f"event_comment_{selected_id}",
                placeholder="Add verification note or corrective action…",
            )

            def save_status(new_status: str) -> None:
                update_status(selected_id, new_status, comment, db_path)
                st.session_state.event_table_version += 1
                if new_status in {"verified", "closed", "rejected"}:
                    st.session_state.selected_event_id = None
                st.rerun()

            b1, b2, b3 = st.columns(3)
            if b1.button("Confirm", key="confirm_event", width="stretch"):
                save_status("verified")
            if b2.button("Reject", key="reject_event", width="stretch"):
                save_status("rejected")
            if b3.button("Close", key="close_event", width="stretch"):
                save_status("closed")


def _render_analytics_tab(db_path: str, zones_config: dict | None, config_path: str) -> None:
    events = list_events(path=db_path)
    data = pd.DataFrame(events)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.subheader("Events by Zone")
        if not data.empty and "zone_id" in data:
            st.bar_chart(data["zone_id"].fillna("unknown").value_counts())
        else:
            st.info("No events yet to chart by zone.")

    with c2:
        st.subheader("Events by Review Status")
        if not data.empty and "status" in data:
            st.bar_chart(data["status"].fillna("unknown").value_counts())
        else:
            st.info("No events yet to chart by status.")

    st.markdown("---")
    z1, z2 = st.columns([1.15, 1.0], gap="medium")
    with z1:
        st.subheader(f"Configured Zone Geometry (`{config_path}`)")
        if zones_config:
            st.image(render_zone_map(zones_config), width="stretch")
        else:
            st.warning(f"Could not load zone configuration from `{config_path}`.")

    with z2:
        st.subheader("Zone Rules & PPE Mapping")
        if zones_config:
            zone_rows = [
                {
                    "id": z["id"],
                    "level": z.get("level"),
                    "priority": zones_config.get("priority_by_level", {}).get(z.get("level"), "—"),
                    "required_ppe": ", ".join(z.get("required_ppe", [])) or "none",
                    "restricted": bool(z.get("restricted", False)),
                }
                for z in zones_config.get("zones", [])
            ]
            st.dataframe(pd.DataFrame(zone_rows), width="stretch", hide_index=True)
            ppe_cfg = zones_config.get("ppe_model", {})
            weights_path = ppe_cfg.get("weights")
            exists = bool(weights_path and Path(weights_path).is_file())
            st.caption(
                f"Configured PPE checkpoint: `{weights_path or 'none'}` "
                f"({'Found' if exists else 'Not present on disk'}) · "
                f"Helmet classes: `{ppe_cfg.get('helmet_classes', [])}`"
            )

    st.markdown("---")
    st.subheader("SQLite Database Utilities")
    u1, u2 = st.columns([2, 1])
    with u1:
        st.caption(f"Active SQLite database: `{Path(db_path).resolve()}` ({len(events)} total rows)")
    with u2:
        confirm_clear = st.checkbox("Confirm clear all events", key="confirm_clear_db")
        if st.button("Reset Events DB", disabled=not confirm_clear, width="stretch"):
            init_db(db_path)
            with sqlite3.connect(db_path) as conn:
                conn.execute("DELETE FROM events")
                conn.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
                conn.commit()
            st.session_state.selected_event_id = None
            st.success("Cleared all rows in events table.")
            st.rerun()


def main() -> None:
    inject_custom_css()
    engine = get_live_engine()
    snap = engine.get_snapshot()

    # Sidebar control deck
    with st.sidebar:
        st.header("Control Deck")

        st.subheader("1. Live Video Source")
        source_mode = st.radio(
            "Source type",
            options=["Webcam", "Sample Video", "Upload Video"],
            horizontal=True,
        )

        selected_source = "0"
        loop_video = True
        if source_mode == "Webcam":
            cam_index = st.number_input("Camera index", min_value=0, max_value=8, value=0, step=1)
            selected_source = str(int(cam_index))
            loop_video = False
            st.caption("Uses your local camera via OpenCV. On macOS, allow Camera access for your terminal/IDE if prompted.")
        elif source_mode == "Sample Video":
            videos = _discover_videos()
            if videos:
                selected_source = st.selectbox("Select clip", options=videos)
            else:
                selected_source = st.text_input("Video file path", value="data/videos/untitled.mp4")
            loop_video = st.checkbox("Loop playback", value=True)
        else:
            uploaded = st.file_uploader("Upload MP4 / MOV / AVI", type=["mp4", "mov", "avi", "mkv"])
            loop_video = st.checkbox("Loop playback", value=True)
            if uploaded is not None:
                if (
                    "uploaded_video_path" not in st.session_state
                    or st.session_state.get("uploaded_video_name") != uploaded.name
                ):
                    suffix = Path(uploaded.name).suffix or ".mp4"
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                    tmp.write(uploaded.getbuffer())
                    tmp.close()
                    st.session_state.uploaded_video_path = tmp.name
                    st.session_state.uploaded_video_name = uploaded.name
                selected_source = st.session_state.uploaded_video_path
            else:
                selected_source = ""

        st.subheader("2. YOLO26 & Rules")
        model_choice = st.selectbox(
            "Person detector",
            options=["yolo26n.pt", "yolo26s.pt", "yolo26m.pt"],
            index=0,
            help="yolo26n.pt is fastest on CPU; yolo26s.pt / yolo26m.pt increase accuracy.",
        )
        confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)
        stride = st.slider("Frame stride (CPU speed)", 1, 6, 2, 1)
        debounce = st.slider("Debounce frames", 1, 60, 15, 1)
        cooldown = st.slider("Cooldown (seconds)", 0.0, 120.0, 30.0, 5.0)
        disable_ppe = st.checkbox("Disable PPE model", value=False)
        show_zone_fill = st.checkbox("Show tinted zone overlays", value=True)

        st.subheader("3. Storage & Config")
        db_path = st.text_input("Database path", value=DEFAULT_DB_PATH)
        config_path = st.text_input("Zones config", value=DEFAULT_CONFIG_PATH)
        if st.button("Refresh dashboard", width="stretch"):
            st.rerun()

    # Load zones config safely
    zones_config = None
    try:
        zones_config = load_config(config_path)
    except Exception:
        zones_config = None

    # Hero header
    is_live = snap.running
    live_badge = (
        '<span class="pill pill-live"><span class="pulse-dot"></span> LIVE STREAM</span>'
        if is_live
        else '<span class="pill pill-standby">○ STANDBY</span>'
    )
    st.markdown(
        f"""
        <div class="hero-header">
            <div>
                <p class="hero-title">MecaIntelligence · Safety Operations Center</p>
                <p class="hero-sub">Real-time industrial vision monitoring, live rule telemetry, and human-in-the-loop event review</p>
            </div>
            <div class="hero-badges">
                {live_badge}
                <span class="pill pill-model">{html.escape(model_choice)} + ByteTrack</span>
            </div>
        </div>
        <div class="safety-notice">
            <strong>Human-in-the-loop notice:</strong> AI detections are potential safety reports and must be verified by a competent person. Never connect this prototype to machine controls.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_triage, tab_analytics = st.tabs(
        ["📹 Live Monitor & Real-Time Log", "🛡️ Event Triage & Review", "📊 Analytics & Zone Config"]
    )

    with tab_live:
        c_start, c_stop, c_clear, c_hint = st.columns([1.2, 1.0, 1.0, 2.8])
        start_disabled = not bool(selected_source)
        if c_start.button(
            "▶ Start Live Monitor" if not is_live else "↻ Restart Stream",
            type="primary",
            disabled=start_disabled,
            width="stretch",
        ):
            engine.start(
                MonitorConfig(
                    source=selected_source,
                    model_path=model_choice,
                    disable_ppe=disable_ppe,
                    zones_config_path=config_path,
                    db_path=db_path,
                    confidence=confidence,
                    stride=stride,
                    debounce=debounce,
                    cooldown=cooldown,
                    loop_video=loop_video,
                    show_zone_fill=show_zone_fill,
                )
            )
            st.rerun()

        if c_stop.button("■ Stop Stream", disabled=not is_live, width="stretch"):
            engine.stop()
            st.rerun()

        if c_clear.button("Clear Log", width="stretch"):
            engine.clear_logs()
            st.rerun()

        c_hint.caption(
            "The vision engine runs in a background thread so you can inspect live debounce gauges, "
            "watch SQLite inserts happen in real time, and confirm/reject events without freezing the camera."
        )

        # Auto-refresh fragment ONLY while live stream is active (0% idle CPU when stopped!)
        refresh_interval = 0.35 if engine.is_running() else None

        @st.fragment(run_every=refresh_interval)
        def live_viewport() -> None:
            _render_live_panel(engine, db_path, zones_config)

        live_viewport()

    with tab_triage:
        _render_triage_tab(db_path)

    with tab_analytics:
        _render_analytics_tab(db_path, zones_config, config_path)


if __name__ == "__main__":
    main()
