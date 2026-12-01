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

open_count = filtered["status"].isin(["new", "in_progress"]).sum()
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
    st.dataframe(
        filtered[[column for column in columns if column in filtered]],
        use_container_width=True,
        hide_index=True,
    )

with right:
    st.subheader("Event details")
    event_ids = filtered["id"].tolist()
    if event_ids:
        selected_id = st.selectbox("Event ID", event_ids)
        selected = filtered[filtered["id"] == selected_id].iloc[0]
        st.write(selected.drop(labels=["id"]).to_dict())

        image_path = selected.get("image_path")
        if image_path and Path(str(image_path)).exists():
            st.image(image_path, caption=f"Evidence for event {selected_id}")

        comment = st.text_input("Comment", value=str(selected.get("comment") or ""))
        button_columns = st.columns(2)
        if button_columns[0].button("In progress"):
            update_status(selected_id, "in_progress", comment, DB_PATH)
            st.rerun()
        if button_columns[1].button("Reject"):
            update_status(selected_id, "rejected", comment, DB_PATH)
            st.rerun()
        if st.button("Confirm"):
            update_status(selected_id, "verified", comment, DB_PATH)
            st.rerun()
        if st.button("Close"):
            update_status(selected_id, "closed", comment, DB_PATH)
            st.rerun()
