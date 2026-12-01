# MecaIntelligence
## Intelligent Industrial Safety Monitoring System

**Project report · Proof-of-concept status · 1 December 2026**

**Team:** Blue Forge

**Challenge context:** IEEE IAS Challenge – TSYP14, Phase 2
**Project repository:** `Mahdyy04/IAS_CHALLENGE_MecaIntelligence`

> **Evidence and status note.** This report describes the repository as reviewed at commit `48c3129` (`Fix pipeline database initialization`). It distinguishes the intended design from what the current code demonstrably implements. No detection-performance results are reported: the PPE checkpoint is not distributed with the repository, the ground-truth CSV contains only its header, and the evaluation has not been run on labeled clips.

## Executive summary

MecaIntelligence is a software proof of concept for supporting workshop safety monitoring. The proposed system analyzes video for people and safety helmets, checks people’s locations against camera-specific hazard-zone polygons, records potential safety events, and presents those events for human review in a Streamlit dashboard.

The project addresses four process weaknesses in manual monitoring: hazards may be missed or noticed late, reporting may be delayed, risk prioritization is manual, and corrective-action follow-up can be difficult to trace. Its intended TO-BE process adds an AI-assisted observation and event-recording layer to the existing human safety process. AI output is a **potential report for verification**, not a safety verdict.

The repository contains a Python pipeline, zone configuration, SQLite event schema and helper functions, a dashboard, and a preliminary evaluation utility. Important PoC elements remain incomplete or unvalidated. In particular, PPE weights are not included; the supplied zone coordinates are examples; the evaluation data has no labels; and code-level testing does not establish that the video pipeline works end to end. The project is therefore an early prototype, not a validated industrial safety product.

## 1. Industrial problem and context

### 1.1 Problem statement

Workshop supervisors may need to observe whether personnel wear required personal protective equipment (PPE), stay out of restricted areas, and avoid other visible hazards. Manual observation is valuable, but it can be inconsistent across people and shifts. Reporting and communication may also take time, and an identified issue can be difficult to track through corrective action and closure.

The project focuses its initial proof of concept on two camera-visible conditions:

1. A person is in a zone where a helmet is required but no helmet is detected on that person.
2. A person is present in a configured restricted zone.

The prototype does not assess every workplace hazard. It cannot determine hidden equipment states, establish the underlying cause of an incident, or decide whether a worker has violated a legally binding rule.

### 1.2 AS-IS process

The process described in the project brief is:

**Hazard identification → hazard reporting → risk assessment → corrective action → verification and closure**

Potential bottlenecks include reliance on human observation for detection, slow reporting and communication, manual risk assessment, and weak tracking of corrective actions. These are the problem hypotheses motivating the project; the current prototype has not measured their frequency or cost at a specific facility.

### 1.3 Objectives and boundaries

The PoC aims to demonstrate a software-only workflow on recorded video, with webcam use as a later or optional input:

- Detect and track people using a pretrained YOLO model.
- Detect helmets using a separate compatible PPE model.
- Locate people within configured image-space zones.
- Create database events for configured conditions and save evidence snapshots.
- Let a human review, reject, confirm, and track events through status changes.
- Establish an evaluation protocol using manually annotated clips.

The project does **not** train a detector from scratch, perform facial recognition, control machinery, replace HSE personnel or certified safety systems, or claim fall detection. Obstacle, vest, footwear, email, and messaging integrations are outside the initial essential scope unless added and validated later.

## 2. Proposed solution and process change

Three broad solution approaches were considered in the project brief:

- **A — AI video monitoring:** use cameras and computer vision to identify visible conditions.
- **B — Sensor-based monitoring:** use IoT or other sensors to measure selected conditions.
- **C — Integrated AI safety management:** combine camera-based detection with alert/event handling and corrective-action tracking.

The brief selects **Approach C**. The PoC takes a deliberately limited first step: a camera/video pipeline, configurable rules, event persistence, and a human-operated dashboard. It does not yet integrate physical sensors, automated escalation, or enterprise safety systems.

The proposed TO-BE process is:

**AI detection → event creation / dashboard alert → human risk review and prioritization → corrective action tracking → human verification and closure → continued monitoring**

In the current implementation, detection and event creation are connected in `src/pipeline.py`; zone and PPE rules are in `src/rules.py` and `src/zones.py`; event storage is in `src/db.py`; and review actions are in `src/dashboard.py`. Risk priority is currently a configured mapping from zone level to `low`, `medium`, or `high`. The dashboard supports status updates, but does not assign an owner, deadline, or corrective-action plan.

## 3. Technical solution and architecture

### 3.1 Components

| Component | Current role |
|---|---|
| Video input | OpenCV reads video properties and validates the input; Ultralytics processes the selected video or webcam source. |
| Person detector/tracker | Ultralytics YOLO, default `yolov8n.pt`, restricted to COCO class 0 (person), with ByteTrack tracking and frame stride. |
| PPE detector | Optional second Ultralytics model, configured at `models/yolov8s_ppe.pt`; current config expects the class name `Helmet`. The weights are not included. |
| Zone and rules layer | Plain Python checks the bottom-center of a person box against configured polygons, associates helmet boxes geometrically, and applies event rules. |
| Event database | SQLite `events.db`, with fields for event type, time, video time, source, zone, priority, confidence, track, evidence path, status, status time, and comment. |
| Dashboard | Streamlit reads the event database, filters events, displays details and evidence when available, and writes review status/comments. |
| Evaluation utility | `src/evaluate.py` compares existing database events with a CSV of manually labeled event intervals; it does not run inference on clips. |

### 3.2 End-to-end data flow

```text
Video / webcam
     │
     ├── YOLO person detection + tracking
     └── PPE YOLO helmet detections (requires external checkpoint)
                  │
                  ▼
       Associate helmet boxes to person heads
                  │
       Person bottom-center → configured zone
                  │
       Violation rule + debounce/cooldown
                  │
       SQLite event + evidence snapshot
                  │
       Streamlit human review and status update
```

The AI estimates image locations and classes. The zone and event rules are ordinary code, separate from the model. That separation makes zone definitions and event rules inspectable and editable, but their correctness depends on camera calibration, model outputs, and validated safety requirements.

### 3.3 Detection and PPE association

The default person model is `yolov8n.pt`, intended as a relatively small pretrained model. It is not a helmet detector. The pipeline therefore uses a second model for PPE when a model path is configured. The current configuration expects `Helmet`, with exact spelling, as a PPE class.

For each detected person, `has_helmet` checks whether the center of any helmet box falls inside the upper 30% of the person’s bounding box. This is a geometric heuristic, not identity tracking between a helmet and a specific person. Crowding, occlusion, perspective, small person boxes, and detector errors can cause incorrect associations.

If no PPE model is loaded, the helmet box list is empty. Consequently, people in helmet-required zones can be treated as missing a helmet. Since the configuration points to a weights file absent from the repository, provide a compatible, appropriately licensed checkpoint locally before attempting a meaningful PPE scan.

### 3.4 Zone checks and event rules

`config/zones.yaml` defines example polygons in pixel coordinates for green, orange, and red zones. The test point is the bottom-center (“feet”) of each person detection. OpenCV’s point-in-polygon operation selects the first matching zone.

The example rules require a helmet in orange and red zones and mark the red zone as restricted. Zone levels map to priority labels. The actual polygons and rules must be confirmed for the test scene by someone competent to define the camera view and applicable safety requirements; the example geometry is not a real workshop plan.

The rule class maintains a per-track counter and cooldown to reduce repeated events. This logic requires further verification: in the current code, the counter is not cleared using the same key when a violation stops, so non-consecutive violating frames may accumulate. Treat debounce behavior as unverified until this is fixed and covered by tests.

### 3.5 Database and dashboard workflow

Each event is intended to begin with status `new`. The dashboard can change status to `in_progress`, `verified`, `rejected`, or `closed` and store a comment. A saved snapshot path can be displayed as evidence.

The dashboard is a review interface, not the detector. It reads `events.db` from the directory in which Streamlit is launched. If the pipeline used another `--db` path, or was run from a different working directory, the dashboard may display “No safety events yet” even when events exist elsewhere. The dashboard currently has no automatic refresh, so rerun or refresh it after the pipeline adds events.

## 4. Data processing and information management

### 4.1 Input and processing steps

1. **Acquire:** select an authorized video or webcam source. Record its origin and license/consent status.
2. **Decode:** OpenCV/Ultralytics reads frames. The pipeline defaults to a stride of two for reduced processing load.
3. **Infer:** the person detector outputs boxes, confidence values, and tracker IDs; the PPE detector outputs PPE boxes and classes if its weights are available.
4. **Associate:** compare helmet-box centers with each person’s head region.
5. **Locate:** calculate the person’s bottom-center and test it against configured zone polygons.
6. **Apply rules:** determine whether the person meets an event condition and debounce rule.
7. **Persist:** save event metadata in SQLite and an annotated evidence frame in `snapshots/`.
8. **Review:** present the event to a human in the dashboard and preserve status/comment updates.

### 4.2 Data contract

The SQLite `events` table stores:

`id`, `event_type`, `timestamp`, `video_time_s`, `source`, `zone_id`, `priority`, `confidence`, `track_id`, `image_path`, `status`, `status_updated`, and `comment`.

The source video, frames, model weights, database, and snapshots may contain sensitive workplace information. The project should retain only authorized, necessary material, restrict access, document retention, and avoid publishing identifiable images without permission. No face recognition is used or in scope.

### 4.3 Dataset status

The repository contains a sample video at `data/videos/untitled.mp4`, but its provenance/permission and representativeness must be documented before using it as report evidence. `data/ground_truth.csv` currently contains only column headers (`clip,start_s,end_s,event_type,zone_id`); it contains no labeled ground truth. The PPE checkpoint is absent. Thus, there is not yet a reproducible, labeled evaluation dataset in the repository.

## 5. Evaluation and validation plan

### 5.1 Required test design

Prepare several short, authorized clips representing both compliant and violation conditions. Include conditions such as helmet present/absent, zone entry/exit, distance, occlusion, lighting, and camera angle. Manually label each real event with clip, start/end time, event type, and zone in `data/ground_truth.csv`.

For an event-matching tolerance (the project brief suggests approximately ±2 seconds), calculate:

- **TP:** emitted event matches a labeled event.
- **FP:** emitted event has no corresponding labeled event.
- **FN:** labeled event has no corresponding emitted event.
- **Precision:** `TP / (TP + FP)`.
- **Recall:** `TP / (TP + FN)`.
- **Detection delay:** emitted event video time minus labeled event start time.
- **Notification delay:** database/event notification time minus detection time, if both timestamps are captured.

Report clip conditions and all measured counts alongside any derived metrics. Do not present projected targets or unmeasured estimates as results.

### 5.2 Current validation status

No precision, recall, false-alert, missed-event, or delay result is available. The current evaluation utility only reads previously created database events and compares their video timestamps to ground-truth start times; it does not launch the inference pipeline, does not use the labeled `end_s` interval, and does not compute notification delay. Its matching behavior must be validated before its output is used in a technical report.

Existing tests cover database behavior and the helmet-box geometry, and a newly added pipeline test mocks the capture, model, and writer. These are useful component/regression checks but do not establish successful inference on the sample clip. Full test collection also depends on installed project packages, including Ultralytics and PyYAML.

## 6. Ethics, safety, and risk controls

- Obtain authorization before recording people in a workplace; use consenting participants or properly licensed media.
- Treat every model output as a **potential report requiring competent human verification**.
- Do not use the prototype as a certified alarm, sole safety control, disciplinary system, or replacement for HSE inspections.
- Do not connect it to machine controls or use it to initiate hazardous operations.
- Minimize retention of video and snapshots; control access and document deletion.
- Disclose model, dataset, and zone limitations. Do not claim that a camera can infer hidden electrical state, predict component lifetime, or determine the full risk context.
- Confirm zone boundaries and PPE rules with responsible safety personnel before interpreting alerts.

Key technical risks include detector false negatives/positives, PPE/person misassociation, track ID switches, uncalibrated zone geometry, missing model weights, and false confidence from unvalidated metrics. Operational risks include unauthorized footage, database path mismatch, and users mistaking an AI suggestion for a confirmed violation.

## 7. Implementation status and development priorities

### 7.1 Implemented in the repository

- Python package and dependency manifest.
- YOLO person-tracking pipeline scaffold with video output.
- Optional PPE model loading and configurable helmet class.
- YAML zone polygons and priority mapping.
- SQLite event schema and insert/list/status operations.
- Basic Streamlit filters, event details, evidence display, and status controls.
- Basic helmet association and event debounce/cooldown code.
- Preliminary evaluation utility and empty ground-truth CSV.
- Sample video file in the repository.

### 7.2 Not yet demonstrated or complete

- The PPE model weights are not included; inference depends on an external compatible checkpoint.
- End-to-end detection on the sample video has not been established by the repository tests.
- Example zones have not been calibrated for the sample video/camera.
- Event debounce has a counter-reset issue that needs correction and tests.
- The evaluation script is not yet a complete clip-to-metrics workflow.
- Ground-truth annotations and performance results are absent.
- Dashboard does not auto-refresh and does not provide ownership/deadline-based corrective-action management.
- Model/data licenses and sample-video provenance need documentation.

### 7.3 Recommended next steps

1. Obtain and document a licensed PPE checkpoint; verify its class names against `config/zones.yaml`.
2. Confirm video source permissions and annotate a small set of compliant and violation intervals.
3. Calibrate zone polygons to the actual frame resolution and test point-in-zone behavior.
4. Fix and unit-test consecutive-frame reset and cooldown behavior.
5. Run the pipeline end to end on a short clip; verify annotated output, event rows, and snapshots.
6. Improve evaluation to match events against labeled intervals and report false positives, false negatives, delay, and per-clip conditions.
7. Ensure Streamlit and the pipeline use the same explicit database path; add refresh guidance or a refresh control.
8. Report only measured results and state all limitations.

## 8. Running the current prototype

From the project directory, create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the pipeline on a video:

```bash
python -m src.pipeline \
  --source data/videos/untitled.mp4 \
  --output outputs/annotated.mp4
```

The configured PPE checkpoint must exist at `models/yolov8s_ppe.pt`, or supply a compatible checkpoint using `--ppe-model`. The default person checkpoint may be downloaded by Ultralytics on first use. Check the pipeline output and confirm the generated video, SQLite events, and evidence snapshots before starting the dashboard.

In a second terminal, from the same project directory:

```bash
streamlit run src/dashboard.py
```

Open the local address printed by Streamlit. The dashboard reads `events.db` relative to the current working directory. To run tests:

```bash
python -m pytest -q
```

## 9. Conclusion

MecaIntelligence proposes a practical, human-in-the-loop way to connect computer-vision observations with safety-event review and follow-up. Its strongest architectural idea is the separation between learned detections and explicit, configurable zone/rule logic, with event records that can be reviewed and corrected by a person.

The current repository is an early PoC scaffold, not yet evidence that the full safety workflow works reliably. A compatible PPE model, calibrated zones, a verified end-to-end run, corrected event logic, labeled clips, and a sound evaluation are prerequisites for claiming effectiveness. Until then, the appropriate conclusion is that the design is promising for controlled demonstration, while operational performance and impact remain unmeasured.

## References and project materials

1. Blue Forge, *Intelligent Industrial Safety Monitoring System (MecaIntelligence): Agent handoff and PoC specification*, project `README.md`, repository state reviewed at commit `48c3129`.
2. International Organization for Standardization, **ISO 45001**, Occupational health and safety management systems — Requirements with guidance for use. Consult the current licensed standard for formal requirements.
3. International Organization for Standardization, **ISO 12100**, Safety of machinery — General principles for design — Risk assessment and risk reduction. Consult the current licensed standard for formal requirements.
4. Ultralytics YOLO documentation and model-specific dataset/license terms, to be recorded for the exact checkpoints selected for the PoC.

> This report is an engineering description of a prototype. It is not a workplace risk assessment, legal opinion, certification, or guarantee of safety-system performance.
