from pathlib import Path

import pandas as pd
import streamlit as st

if __package__:
    from .db import list_events, update_status
else:
    from db import list_events, update_status


DB_PATH = "events.db"


st.set_page_config(page_title="MecaIntelligence", layout="wide")
st.title("MecaIntelligence Safety Monitor")
st.warning(
    "AI detections are potential reports and must be verified by a competent person."
)
st.markdown(
    """
    <style>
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

events = list_events(path=DB_PATH)
data = pd.DataFrame(events)

if data.empty:
    st.info("No safety events yet.")
    st.stop()

status_filter = st.sidebar.multiselect(
    "Status",
    options=sorted(data["status"].dropna().unique()),
)
zone_filter = st.sidebar.multiselect(
    "Zone",
    options=sorted(data["zone_id"].dropna().unique()),
)
priority_filter = st.sidebar.multiselect(
    "Priority",
    options=sorted(data["priority"].dropna().unique()),
)

filtered = data.copy()
if status_filter:
    filtered = filtered[filtered["status"].isin(status_filter)]
if zone_filter:
    filtered = filtered[filtered["zone_id"].isin(zone_filter)]
if priority_filter:
    filtered = filtered[filtered["priority"].isin(priority_filter)]

open_count = filtered["status"].isin(
    ["pending", "new", "verified", "in_progress"]
).sum()
rejected_count = (filtered["status"] == "rejected").sum()
rejected_ratio = rejected_count / len(filtered) if len(filtered) else 0.0

metric_columns = st.columns(3)
metric_columns[0].metric("Total events", len(filtered))
metric_columns[1].metric("Open events", open_count)
metric_columns[2].metric("Rejected ratio", f"{rejected_ratio:.1%}")

left, right = st.columns([2, 1])
with left:
    st.subheader("Safety events")
    columns = [
        "id",
        "timestamp",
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
        visible_events[[column for column in columns if column in visible_events]],
        use_container_width=True,
        hide_index=True,
        key=f"safety_events_{st.session_state.event_table_version}",
        on_select="rerun",
        selection_mode="single-row",
    )
    selected_rows = event_table.selection.rows
    if selected_rows:
        st.session_state.selected_event_id = int(
            visible_events.iloc[selected_rows[0]]["id"]
        )

with right:
    st.subheader("Event details")
    selected_id = st.session_state.selected_event_id
    selected_events = filtered[filtered["id"] == selected_id]
    if selected_events.empty:
        st.session_state.selected_event_id = None
    if not selected_events.empty:
        selected = selected_events.iloc[0]
        st.write(selected.drop(labels=["id"]).to_dict())

        image_path = selected.get("image_path")
        if image_path and Path(str(image_path)).exists():
            st.image(image_path, caption=f"Evidence for event {selected_id}")

        comment = st.text_input(
            "Comment",
            value=str(selected.get("comment") or ""),
            key=f"event_comment_{selected_id}",
        )

        def save_status(new_status: str) -> None:
            update_status(selected_id, new_status, comment, DB_PATH)
            st.session_state.event_table_version += 1
            if new_status in {"verified", "closed", "rejected"}:
                st.session_state.selected_event_id = None
            st.rerun()

        button_columns = st.columns(3)
        if button_columns[0].button(
            "Confirm", key="confirm_event", use_container_width=True
        ):
            save_status("verified")
        if button_columns[1].button(
            "Reject", key="reject_event", use_container_width=True
        ):
            save_status("rejected")
        if button_columns[2].button(
            "Close", key="close_event", use_container_width=True
        ):
            save_status("closed")
    else:
        st.info("Select an event from the list to see its details.")
