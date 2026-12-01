# Intelligent Industrial Safety Monitoring System (MecaIntelligence)

> **Agent handoff document.** Read this entirely before writing any code.
> Team: **Blue Forge** · Competition: **IEEE IAS Challenge – TSYP14 (Phase 2: Technical Report + Proof of Concept)**

---

## 0. TL;DR for the agent

- We are building a **software Proof of Concept (PoC)** that uses **computer vision (YOLO)** to analyse workshop video, detect **people and safety helmets**, check whether a person is in a **configured hazard zone**, create a **safety event** in a **SQLite** database, and show/manage events in a **Streamlit dashboard** (confirm / reject / close).
- **Hard time constraint: the technical submission is due ~24 hours from now.** Target a **working, honestly-measured medium-quality PoC**, not a perfect system. Prefer 2–3 features that work and are measured over many features half-done.
- The human lead is a beginner in computer vision. **Keep code simple, commented, and runnable with one command.** Do not over-engineer.
- **Never invent performance numbers.** Only report numbers produced by `evaluate.py` on our own test clips.

---

## 1. Project context

| Item | Detail |
|---|---|
| Challenge | IEEE IAS Challenge, TSYP14 Technical Challenge (IEEE IAS Tunisia Section Chapter) |
| Team | Blue Forge (max 4 members) |
| Project name | MecaIntelligence / Intelligent Industrial Safety Monitoring System |
| Focus area | Intelligent & Adaptive / Digitalised Industrial Systems, industrial safety |
| Industrial partner | MecanPrécis (proposed application context, subject to authorization) |
| Status | Phase 1 (poster) **accepted**. Now in Phase 2 (report + PoC). |
| Phase 2 scoring (45 pts) | Technical report rigor 15 · PoC implementation 15 · Technical presentation 15 |
| Phase 2 deliverables | 5–7 page technical report + PoC (prototype / simulation / demo) + technical presentation |
| Required narrative | The report and PoC must show the **progression from AS-IS to TO-BE** |
| Phase 3 (later, finalists) | Mature MVP, quantified technical/economic/environmental impact, 5 min English pitch + 5 min Q&A |

Jury emphasis: industrial relevance, research quality, technical feasibility, innovation, engineering methodology, implementation maturity, quantitative impact.

---

## 2. The problem and the proposed solution

### 2.1 Problem (industrial safety monitoring in a workshop)
Supervisors currently spot hazards by eye: missing PPE (helmets, vests), workers in dangerous zones, obstructed walkways. This is slow, inconsistent and poorly traceable.

### 2.2 AS-IS process (from the poster)
`Hazard Identification → Hazard Reporting → Risk Assessment → Corrective Action → Verification & Closure`

Bottlenecks:
1. Hazard detection depends on human observation (delays, missed hazards).
2. Reporting and communication are slow.
3. Risk assessment is manual and slow.
4. Corrective-action follow-up is weak and not tracked.

### 2.3 Selected solution: "Approach C – Integrated AI safety management"
Three approaches were compared on the poster: **A** AI video monitoring only, **B** sensor-based (IoT) monitoring, **C** integrated AI safety management (camera detection + alerts + corrective-action tracking). **C was selected** (weighted score about 4.05/5 per the poster; verify exact figures against the original poster, the extracted text was partly garbled). Stated trade-off: integration complexity, mitigated by starting with a camera-based prototype plus dashboard and notifications.

### 2.4 TO-BE process
`AI Detection → Alerts & Notification → Risk Assessment/Prioritization → Corrective Action → Verification → Continuous Monitoring`

The PoC concretely implements: **AI detection → pending safety event with evidence → human review in the dashboard → confirm, reject, or close**. New events start as `pending`. The operator selects an event from the list to inspect its details and evidence, then chooses **Confirm** (sets `verified`), **Reject** (sets `rejected`), or **Close** (sets `closed`). After an action, the detail panel clears; the event remains in the list and can be selected again. These actions record a human workflow decision and do not automatically perform or verify a corrective action.

### 2.5 Important framing (from the AI development guide)
- The AI **does not replace** HSE officers, specialised inspections or certified safety devices. A detection is a **potential report to be verified by a human**, never a final HSE decision.
- The camera cannot confirm the internal electrical state of a cable or predict part lifetime. Do not claim that.

---

## 3. Scope

| Priority | Feature | Status for this 24h sprint |
|---|---|---|
| P1 | Detect **persons** and **helmets** on recorded video, then webcam | **MUST** |
| P2 | **Zone localisation** (configured polygons, e.g. green/orange/red) + rule "person without helmet in zone X" | **MUST** |
| P2 | **Event creation** + SQLite storage + evidence snapshot | **MUST** |
| P2 | **Streamlit dashboard** with status workflow (confirm/reject/close) | **MUST** |
| P2 | **Evaluation** on 3–5 short clips (precision, recall, false alerts, misses, delay) | **MUST** |
| P3 | Floor obstacle detection (2–3 defined classes) | **SKIP** unless everything else is done; document as future work |
| P3 | Vest / safety-shoe detection | Optional only if the chosen PPE model already supports it |
| Later | Fall detection | **OUT OF SCOPE**, future work (a low posture is not always a fall) |
| Later | Telegram/email notification | Optional; "notification" can be the DB insert + dashboard refresh |

Explicit non-goals: training a network from scratch, face recognition, connecting to any machine control, hardware prototype.

---

## 4. System architecture

```
 ┌────────────┐   frames   ┌────────────┐  boxes/classes/IDs  ┌──────────────┐
 │ Video file │ ─────────► │ YOLO       │ ──────────────────► │ Rules engine │
 │ or webcam  │            │ (+tracking)│                     │ - zone check │
 └────────────┘            └────────────┘                     │ - PPE check  │
                                                              │ - debounce   │
                                                              └──────┬───────┘
                                                                     │ violation
                                                                     ▼
                           ┌────────────┐   read/update    ┌──────────────────┐
                           │ Streamlit  │ ◄──────────────► │ SQLite events.db │
                           │ dashboard  │                  │ + snapshots/*.jpg│
                           └────────────┘                  └──────────────────┘
```

**Division of responsibility:** the AI detects *positions in the image*; **plain code** decides which zone a person is in and whether a rule is violated.

---

## 5. Tech stack

| Layer | Tool | Notes |
|---|---|---|
| Language | Python 3.9–3.12 | |
| Detection / tracking | **Ultralytics YOLO** (`ultralytics>=8.4`, PyTorch backend) | Start with `yolo26n.pt` (fast on CPU) |
| Video I/O, drawing | **OpenCV** (`opencv-python`) | |
| Geometry / annotation helpers | `supervision` (optional) | Its API changes between versions; for point-in-polygon prefer `cv2.pointPolygonTest` |
| Storage | **SQLite** (`sqlite3`, stdlib) | single file `events.db` |
| Dashboard | **Streamlit** | reads/writes the same SQLite file |
| Config | YAML (`pyyaml`) | zones and rules |
| Annotation / datasets | Roboflow (Universe), Kaggle | **check dataset licenses** |
| Training fallback | Google Colab (free GPU) | only if no usable pretrained PPE model |

`requirements.txt` (starting point):
```
ultralytics
opencv-python
supervision
streamlit
pyyaml
pandas
```

Hardware/OS of the human is **unknown**: assume a normal laptop, possibly CPU only. Keep it CPU-friendly (small model, `imgsz=640`, process every 2nd or 3rd frame if needed).

---

## 6. Repository layout

```
IAS_CHALLENGE_MecaIntelligence/
├── README.md
├── pyproject.toml            # package metadata, optional extras, platform pins
├── requirements.txt          # runtime dependencies (ultralytics>=8.4 for YOLO26)
├── config/
│   └── zones.yaml            # zones + required PPE per zone
├── data/
│   ├── videos/               # test clips (note source/license of each)
│   └── ground_truth.csv      # manual labels for evaluation
├── models/                   # external PPE weights (.pt, not bundled)
├── snapshots/                # evidence images
├── events.db                 # created at first run
├── outputs/                  # annotated videos, eval results, project report
├── scripts/
│   └── build_report.py       # Markdown -> ReportLab PDF generator
├── tests/                    # pytest suite (DB, rules, pipeline, evaluate, live monitor)
└── src/
    ├── db.py                 # DB init + insert/update/query (THE shared contract)
    ├── database.py           # backward-compatible alias for db.py
    ├── detector.py           # load YOLO26/PPE model(s), run inference/tracking
    ├── zones.py              # load zones, resolution-aware scaling, point-in-polygon
    ├── rules.py              # PPE association + debounce/cooldown + live telemetry state
    ├── pipeline.py           # CLI: python -m src.pipeline --source data/videos/untitled.mp4
    ├── cli.py                # compatibility CLI entrypoint
    ├── live_monitor.py       # thread-safe webcam/video engine for real-time dashboard streaming
    ├── evaluate.py           # compares events.db against ground_truth.csv intervals
    └── dashboard.py          # streamlit run src/dashboard.py (Safety Operations Center)
```

---

## 7. Data contract (shared by all components)

Required fields per event (from the AI guide): detection type, date/time, zone, priority, evidence image if allowed, model confidence, processing status.

```sql
CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type    TEXT NOT NULL,        -- e.g. 'no_helmet', 'zone_intrusion'
    timestamp     TEXT NOT NULL,        -- ISO 8601, e.g. 2026-12-01T09:30:12
    video_time_s  REAL,                 -- seconds in the source video (needed for evaluation)
    source        TEXT,                 -- video filename or 'webcam'
    zone_id       TEXT,                 -- e.g. 'red_1'
    priority      TEXT NOT NULL,        -- 'low' | 'medium' | 'high'
    confidence    REAL,                 -- model confidence 0..1
    track_id      INTEGER,              -- tracker id if available
    image_path    TEXT,                 -- evidence snapshot path
    status        TEXT NOT NULL DEFAULT 'pending',  -- 'pending' | 'verified' | 'closed' | 'rejected'
    status_updated TEXT,                -- ISO time of last status change (to measure time-to-close)
    comment       TEXT
);
```

Status workflow: new detections start as `pending` (awaiting human review). **Confirm** changes the status to `verified`; **Reject** records a false alert as `rejected`; **Close** marks the follow-up as `closed`. The dashboard uses green, red, and slate buttons for these actions, respectively. Selecting an event displays its details and evidence; after an action, the detail panel clears while the event remains available in the list. Existing database rows may retain legacy `new` or `in_progress` statuses.

`db.py` must expose at least:
```python
init_db(path="events.db")
insert_event(event: dict) -> int
list_events(status=None, zone=None) -> list[dict]
update_status(event_id: int, new_status: str, comment: str | None = None)
```
**This module is the interface between the pipeline and the dashboard. Do not change the schema without updating both sides.**

---

## 8. Detection and rule logic (technical details)

### 8.1 Models
- A standard COCO YOLO (`yolo26n.pt`) detects **persons** (class id `0`) but **does NOT detect helmets**.
- Helmet/PPE detection needs either:
  1. **A pretrained PPE/hard-hat YOLO model** (`.pt` weights from Roboflow Universe, Kaggle, or Hugging Face; check license). **Preferred, fastest.**
  2. **Fine-tuning** `yolo26n.pt` on a public hard-hat dataset in Google Colab (about 20–40 min for a small dataset). Fallback only.
- Inspect `model.names` to learn the class names of the chosen PPE model (they vary: for example `helmet`, `no-helmet`, `head`, `hard-hat`...). **Do not hardcode names before checking.** Put the mapping in config.
- The locally supplied checkpoint has embedded classes `Helmet`, `Goggles`, `Jacket`, `Gloves`, and `Footwear`; its metadata identifies a YOLOv8s detection model. It has no `person` or explicit `no-helmet` class, so the pipeline combines it with the separate COCO person detector and associates detected helmets geometrically. The config must use the exact class spelling `Helmet`.
- The checkpoint is not included in this repository because its dataset, license, and accuracy are unknown. Obtain a licensed PPE checkpoint and set its path with `--ppe-model` or in `config/zones.yaml`; update the class mapping to match its labels. Do not treat metadata findings as evidence of detection performance.
- Two possible setups: (a) one PPE model that also detects persons; (b) COCO model for persons + PPE model for helmets (run both per frame).

### 8.2 Person–helmet association
If the PPE model has an explicit "no helmet" / "bare head" class, use it directly. Otherwise associate helmets to persons geometrically:

```python
def has_helmet(person_xyxy, helmet_boxes, head_ratio=0.30):
    x1, y1, x2, y2 = person_xyxy
    head_bottom = y1 + head_ratio * (y2 - y1)
    for hx1, hy1, hx2, hy2 in helmet_boxes:
        cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
        if x1 <= cx <= x2 and y1 <= cy <= head_bottom:
            return True
    return False
```
A person without an associated helmet is a **candidate violation**.

### 8.3 Zone check
- Zones are polygons in **image pixel coordinates**, drawn per camera view and stored in `config/zones.yaml`.
- Test point = **bottom-center of the person box** (the feet): `((x1+x2)/2, y2)`.
- Use `cv2.pointPolygonTest(polygon, point, False) >= 0`.
- Provide a small helper script/mode to click polygon points on the first video frame and print the coordinates for the YAML (a few lines of OpenCV mouse callback).

Example `config/zones.yaml`:
```yaml
camera_resolution: [1280, 720]
zones:
  - id: green_1
    level: green          # access according to rules
    polygon: [[0,0],[400,0],[400,720],[0,720]]
    required_ppe: []      # no mandatory PPE
  - id: orange_1
    level: orange         # reinforced vigilance
    polygon: [[400,0],[850,0],[850,720],[400,720]]
    required_ppe: [helmet]
  - id: red_1
    level: red            # regulated access
    polygon: [[850,0],[1280,0],[1280,720],[850,720]]
    required_ppe: [helmet]
    restricted: true      # any person presence = intrusion event
ppe_model:
  weights: models/ppe.pt
  helmet_classes: [helmet]        # fill after inspecting model.names
  no_helmet_classes: []           # fill if the model has one
priority_by_level: {green: low, orange: medium, red: high}
```
(The guide stresses that zones are an *example*; they must reflect the real workshop plan and validated HSE rules. In the PoC, state that zones are configured for the test scene.)

### 8.4 Event creation with debouncing (avoid false-alarm floods)
- Use tracking: `model.track(source=..., persist=True, tracker="bytetrack.yaml", stream=True)` to get a `track_id` per person.
- Per `(track_id, event_type, zone_id)` keep a counter of **consecutive violating frames**.
- Emit an event only when the counter reaches **N frames (about 1.0–1.5 seconds of video)**, then apply a **cooldown (for example 30 s)** so the same person does not generate a stream of duplicate events.
- Track IDs may switch (occlusion). Accept this; mention it as a limitation.
- On emission: save an annotated frame to `snapshots/`, store `video_time_s`, confidence (of the person/helmet detection involved), zone, priority, then `insert_event(...)`.
- Event types for the PoC: `no_helmet` (person in a zone whose `required_ppe` includes helmet, without helmet) and `zone_intrusion` (person inside a `restricted` zone).

### 8.5 Performance tips (CPU)
`yolo26n`, `imgsz=640`, `vid_stride=2` or `3`, resize large frames, no `show=True` in batch/eval runs.

---

## 9. Running the PoC and dashboard

Create a Python 3.10–3.12 virtual environment and install dependencies from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[test,report]"
```

*(Or `python -m pip install -r requirements.txt` for runtime dependencies only. Intel macOS compatibility pins for `numpy<2`, `opencv-python<4.12`, `pandas<3`, and `pyarrow<20` are handled automatically via environment markers.)*

### Option A — Launch the Real-Time Safety Operations Center (recommended)

You can open your **webcam**, play a **sample video** (with loop playback), or **upload a video** directly inside the Streamlit dashboard — no separate CLI terminal required:

```bash
streamlit run src/dashboard.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`), choose **Webcam**, **Sample Video**, or **Upload Video** in the sidebar Control Deck, and click **▶ Start Live Monitor**.

### Option B — Run the Batch / CLI Detection Pipeline

Put a test clip in `data/videos/`, then run the detection pipeline:

```bash
python -m src.pipeline --source data/videos/untitled.mp4 --output outputs/untitled_yolo26_annotated.mp4
```

Or use the installed console entrypoint `safety-monitor --source ...`. For a webcam from the CLI, use `--source 0` (stop with `Ctrl+C`).

Key CLI options:
- `--model yolo26n.pt` — default person detector (`ultralytics>=8.4`; auto-downloads on first use; `yolo26s.pt` / `yolo26m.pt` also supported)
- `--ppe-model <path>` / `--no-ppe` — override or explicitly disable PPE helmet detection. If the default checkpoint in `config/zones.yaml` (`models/yolov8s_ppe.pt`) is absent, the pipeline logs a warning and skips `no_helmet` checks to avoid false alerts while keeping `zone_intrusion` active.
- `--stride 2` — process every Nth frame for CPU speed
- `--debounce 15` — consecutive violating processed frames (~1.0 s at 30 fps with `stride=2`) required before emitting an event
- `--cooldown 30.0` — cooldown seconds before re-emitting the same violation for a track/zone
- `--db events.db`, `--snapshots-dir snapshots`, `--config config/zones.yaml`

Pipeline events go to `events.db`, evidence snapshots to `snapshots/`, and annotated video to `outputs/`. Bogus VFR video FPS metadata (e.g., `1000 fps`) is automatically resolved to the clip's effective frame rate.

### Dashboard features (Safety Operations Center)

The upgraded multi-tab dashboard (`src/dashboard.py` + `src/live_monitor.py`) provides:
- **Live Monitor & Real-Time Log** (background vision worker + `@st.fragment` live refresh, 0% idle CPU when stopped):
  - In-dashboard **Webcam**, **Sample Video**, and **Upload Video** streaming with live YOLO26 model selection (`yolo26n.pt` / `yolo26s.pt` / `yolo26m.pt`) and rule sliders (confidence, stride, debounce, cooldown, zone tint, PPE toggle).
  - Automatic resolution-aware polygon scaling (`scale_config`) so zones align on webcams and videos of any resolution.
  - Live KPI strip (stream status, inference FPS, people detected, per-zone occupancy, session events logged).
  - **Active Rule & Debounce Gauges**: live per-track progress bars (`frames / threshold`) and cooldown timers showing why and when an event is about to fire.
  - **Real-Time Pipeline & DB Log Console**: millisecond-stamped structured trace (`SYSTEM`, `ZONE`, `DEBOUNCE`, `SNAPSHOT`, `DB`, `COOLDOWN`, `WARN`, `ERROR`) with stage filters showing every SQLite insert and snapshot write live.
  - Auto-updating **Live Event Feed** cards with snapshot thumbnails and 1-click Confirm / Reject / Close buttons.
- **Event Triage & Review**:
  - Full KPI bar (Total, Open, Verified, Rejected ratio, Closed), multi-select filters (Status, Zone, Priority, Event type), and **CSV export**.
  - Selectable event queue with confidence bars and a detail inspector displaying full metadata, evidence snapshot, operator comment, and **Confirm** (`verified`), **Reject** (`rejected`), and **Close** (`closed`) actions.
- **Analytics & Zone Config**:
  - Live charts by zone and review status, rendered zone schematic preview (`render_zone_map`), zone rules/PPE status table, and a guarded **Reset Events DB** utility for clean demos.
- Persistent human-in-the-loop safety banner: *"AI detections are potential safety reports and must be verified by a competent person. Never connect this prototype to machine controls."*

### Running tests

```bash
pytest -v
```

---

## 10. Evaluation (required: this gives the report its rigor)

Rules from the guide: prepare videos **with and without** the target situations; measure **precision, recall, false alerts, missed hazards, detection delay, notification delay**; test different **lighting, camera angles, distances, occlusions**; **do not announce performance percentages before running the tests.**

Plan:
1. Collect **3–5 short clips** (30–90 s each): helmet on, helmet off, person entering/leaving a zone, one harder case (low light, occlusion or distance).
2. Create `data/ground_truth.csv`: `clip,start_s,end_s,event_type,zone_id` (manual labels of real violations).
3. `evaluate.py`: run the pipeline on each clip, then match emitted events to ground-truth intervals (tolerance of about ±2 s).
   - TP = event matched to a real violation; FP = event with no real violation; FN = real violation with no event.
   - `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`.
   - **Detection delay** = event `video_time_s` − ground-truth `start_s`.
   - **Notification delay** = DB insert time − detection time (near zero here; report honestly).
4. Output `outputs/eval_results.csv` and a short markdown table ready to paste in the report, plus a note of conditions per clip.

**Report ONLY the measured values.** The poster contains projected targets (for example a detection target of about 85 percent and savings estimates). These are projections, not results; the report must show measured numbers and clearly label any remaining estimate with its assumptions.

---

## Project report

The current project report is available as `outputs/MecaIntelligence_Project_Report.pdf`, with an editable Markdown source beside it. To regenerate the PDF:

```bash
pip install -e ".[report]"
python scripts/build_report.py
```

The report records implementation status and limitations; it contains no unmeasured performance claims.

---

## 11. Ethics and safety constraints (must be reflected in code and report)

- Get authorization before filming people in a workshop. For the PoC prefer **self-filmed clips with consenting teammates** or properly sourced videos (record source and license).
- **No facial recognition** (not needed, and out of scope).
- Keep recordings and snapshots to the strict minimum.
- A detection is a **signal to verify**, not an HSE decision.
- **Never connect the prototype to critical machine control.**

---

## 12. Report and presentation material to produce (5–7 pages)

Structure aligned with the challenge methodology and the poster:
1. Industrial problem and context
2. AS-IS process mapping (5 steps, 4 bottlenecks)
3. Research and state of the art (ISO 45001 occupational H&S; ISO 12100 machinery risk assessment; AI vision, CCTV, IoT)
4. Solution exploration and comparative analysis (Approaches A/B/C, selection of C)
5. Solution development: architecture diagram, models, rules, data contract, dashboard (use screenshots)
6. Validation: evaluation protocol and **measured** results, limitations
7. TO-BE process and impact assessment (technical, economic, environmental; every number with its assumptions)
8. Limitations, ethics, future work (obstacles, falls, vests, notifications, multi-camera)

The agent should **save every useful artefact into `outputs/`** as it works: annotated frames, annotated demo video, DB screenshots, evaluation tables, architecture diagram source. These feed the report and slides directly.

---

## 13. Suggested parallel work split

| Track | Owner | Deliverable | Depends on |
|---|---|---|---|
| A. Core pipeline | Agent/human 1 | `detector.py`, `zones.py`, `rules.py`, `pipeline.py`; annotated video; events written to DB | `db.py` contract |
| B. Data layer + dashboard | Agent 2 | `db.py` first (15 min, unblocks A), then `dashboard.py` | none (can use fake events) |
| C. Evaluation + docs | Agent 3 / human | `ground_truth.csv`, `evaluate.py`, report tables, figures | A produces events |

**Do `db.py` first** (Track B) so the other tracks can integrate. Track B can develop the dashboard against **synthetic seeded events** without waiting for the real pipeline.

---

## 14. Definition of done (minimum)

- [ ] `python -m src.pipeline --source data/videos/<clip>.mp4` runs end to end and writes an annotated video to `outputs/`
- [ ] Persons and helmets are detected on at least one realistic clip
- [ ] At least one zone is configured and `no_helmet` events are created only for violations in that zone
- [ ] Events (with snapshot images) are stored in `events.db` using the schema in section 7
- [ ] `streamlit run src/dashboard.py` shows events and statuses can be changed
- [ ] `evaluate.py` produces a precision/recall/delay table on at least 3 clips
- [ ] Screenshots and a short screen-recorded demo saved in `outputs/`
- [ ] All known limitations written down honestly

## 15. Do and don't

**Do:** keep it simple; comment the code; make every script runnable with clear CLI args; log what each stage does; fail with readable errors; pin nothing exotic.
**Don't:** train from scratch; add features outside the scope table; hardcode PPE class names before inspecting the model; invent metrics; add face recognition; spend time on UI polish before the evaluation exists.

## 16. Known unknowns (check the repo/human before assuming)

- Human's OS and whether a GPU is available (assume CPU).
- Which PPE model/weights will be used (not chosen yet; see 8.1).
- Which test videos are available and their licenses.
- Whether the human already ran the initial person-detection test (`yolov8n.pt` on `test.mp4` with `classes=[0]`); check the repo state first.
- Exact Phase 2 submission format and deadline: the official challenge document lists final submission as 12/12/2026, but the team lead states the technical submission is due the next day. Treat the nearer date as binding.
