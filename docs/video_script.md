# Video Walkthrough Script — SentinelDock (Target: ~6:30)

> **CRITICAL PDF RULE:** Record in **your own voice** (no voiceover = outright rejected). Keep between **5:00 and 8:00**, split **~80% Demo / ~20% Process**.

---

## Segment 1 — Hook & Problem (0:00 – 0:25)
- **Show:** Deployed `SentinelDock` hero banner (`After-Hours Intrusion & Repeat Vehicle`).
- **Say:** *"Hi, I'm [Your Name]. This is SentinelDock — a Drone Security Analyst Agent built for the FlytBase Agentic AI assignment. Instead of making a property owner scrub through hours of docked drone footage, SentinelDock fuses video frames with drone telemetry in real time using a two-speed architecture: deterministic reflex rules for instant safety alerts, and a stateful analyst agent that remembers context across the whole day."*

## Segment 2 — Demo: Core Capabilities (~80% | 0:25 – 5:15)

### 0:25 – 1:25 | One-Sentence Summary, Live Feed & Cross-Frame Memory
- **Show:** **Live Patrol & Overview** tab. Highlight the one-sentence AI summary banner, KPI strip, HUD-annotated aerial frame, Zone Radar Map, and Episodic Memory cards.
- **Scrub through:** `F-003` (blue Ford F150 entering Main Gate at 12:00), `F-004` (Garage), `F-008` (2nd visit at 17:22!), `F-011` (sustained midnight loitering >3 min), `F-012` (North Fence breach).
- **Say:** Walk through how the agent keeps track of entities across time (`blue Ford F150` linked across 2 distinct visits and 3 sightings), updates drone position on the zone map, and escalates risk over time.

### 1:25 – 2:15 | Fast-Path Alerts vs. Slow-Path Reasoning & FP Suppression
- **Show:** **Alerts & Logs** tab. Point to `FAST_PATH_RULE` (<1 ms latency) vs `SLOW_PATH_AGENT` (`repeat_entity_reentry`, `sustained_loitering_escalation`).
- Switch sidebar to **Normal Day Shift** → show **0 real alerts** and **1 suppressed false positive** (scheduled white delivery truck).
- Switch to **Emergency Fire & Degraded Telemetry** → show smoke/fire hazard, graceful `telemetry_dropout` survival, and `critical_battery_rth`.
- **Say:** Highlight why separating deterministic safety rules from LLM reasoning avoids hallucinations and cuts alert fatigue.

### 2:15 – 3:05 | Hybrid Frame Index & Live Retriever Comparison
- **Show:** **Frame Index & Search** tab (switch back to `After-Hours Intrusion`).
- Run `"suspicious activity near the entrance at night"` under **Keyword SQL** (weak/zero matches) → toggle to **Hybrid Semantic** (finds midnight gate loitering immediately!).
- Show filtering by object (`vehicle`), zone, and time window (`00:00:00`–`00:10:00`).

### 3:05 – 3:45 | Grounded Follow-Up Q&A With Citations
- **Show:** **Follow-Up Q&A** tab.
- Click `"What objects were in the video?"` and `"Did the blue truck return twice?"`. Expand **View cited frame evidence** to show visual frame thumbnails backing every claim.

### 3:45 – 4:15 | Dynamic Input Injection (Proves Not Hardcoded!)
- **Show:** **Dynamic Input & Upload** tab.
- Inject a brand-new event (`02:15:00`, `Main Gate`, `person in red jacket`, `loitering`). Hit **Inject Frame & Re-Run Agent** → switch to **Alerts & Logs** to show the new live HIGH alert immediately!
- Briefly mention the **Upload Real Image / Video** sub-tab (OpenCV motion-gated keyframe extraction + optional Gemini 2.5 Flash live VLM toggle in the sidebar).

### 4:15 – 5:15 | Experiments & Scalability (`1 → 100 → 10,000` Docks)
- **Show:** **Experiments, Scale & Tests** tab.
- Walk quickly through the 3 measured A/B experiments:
  1. **Sampling Strategy:** Motion-gated vs Fixed-FPS (token/cost savings while keeping 100% critical event recall).
  2. **Context Ablation:** Naive detector vs Rules-only vs SentinelDock F1 jump.
  3. **Retrieval Benchmark:** Keyword SQL vs Hybrid Semantic Hit@1 / Hit@3.
- Move the **Fleet Size** slider from `1` → `100` → `10,000` docks to show monthly VLM savings, storage, QPS, and architecture tiers. Click **Run Core Verification Checks** so reviewers see all 5 green checkmarks live.

## Segment 3 — Your Process (~20% | 5:15 – 6:30)
- **Show:** Briefly flip to your IDE / `execution_plan.md`, `process_log.md`, and terminal showing `pytest` passing.
- **Say:**
  - *"Before writing a line of code, I read the rubric and noticed you don't review code—you evaluate correctness, cross-frame reasoning, innovation/experimentation, and process. So my very first prompt focused on decomposing the problem into a rubric-aligned plan."*
  - *"I also pivoted when I checked my environment—no Node.js, and no API key required for reviewers—so I chose Streamlit with a provider-agnostic VLM layer and a lightweight SQLite + TF-IDF/ontology index instead of heavy PyTorch dependencies."*
  - *"When 5 of 6 generated aerial images hit a server 503 error, I pivoted to deriving spatially consistent zone crops and night/smoke composites from the single master compound photo, visually inspected the image, and fixed a misaligned bounding box on the Ford F-150."*
  - *"If I had two more weeks, I'd add on-dock YOLO/ByteTrack edge filtering, real thermal + RGB multi-stream fusion, and human-in-the-loop feedback to auto-tune rule thresholds."*
  - *"Thanks for watching!"*
