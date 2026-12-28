# Process & AI Tool Usage Log (For Report & 20% Video Walkthrough)

Use this truthful record of how we structured the work, directed AI tools, caught bugs, and iterated.

## 1. Pre-Prompt Thinking & Problem Breakdown
Before writing code, we read the 4-page assignment PDF and mapped every design decision to the **evaluation rubric** (remember: FlytBase does not review code — only the deployed link, report, and video):
- **Experimentation & Innovation (30%)** → Don't ship a naive single-prompt wrapper. Build a **Two-Speed Cognitive Architecture** (fast deterministic reflex rules `<1 ms` + slow stateful deliberative agent with episodic memory) and back every claim with **3 reproducible A/B experiments**.
- **Correctness & Model Performance (25%)** → Automated `pytest` suite covering normal, repeat-visitor, midnight loitering, false-positive suppression, emergency fire, low battery RTH, telemetry dropout, dynamic injection, retrieval, and Q&A.
- **Reasoning & Scalability (25%)** → Cross-frame entity tracking (`blue Ford F150` visit count = 2, loitering dwell-time escalation >2 min), grounded citations in Q&A, plus interactive `1 → 100 → 10,000` dock cost/infra calculator.
- **Documentation & Process (20%)** → Capture decisions, real errors, and measured numbers as we build.

## 2. Environment Check & Pivots
- **Initial environment check:** Found Python `3.13.17` and `git 2.56.0`, **no Node.js** installed → pivoted cleanly from a React/FastAPI dual-deploy setup to a **single-repo Streamlit command-center dashboard** with custom dark CSS, Plotly radar map, and optional Dockerfile for instant zero-ops deployment.
- **Zero-API-key resilience:** No `GEMINI_API_KEY` was set in the environment, and reviewers shouldn't have to enter keys to evaluate the app. Built a **provider-agnostic VLM layer** supporting live `Gemini 2.5 Flash` when keyed, paired with deterministic telemetry-fused local analysis + OpenCV heuristic scanning when offline.
- **Heavy ML dependency trade-off:** Considered `sentence-transformers` + `ChromaDB`, but rejected them for deployment because PyTorch pulls ~1–2 GB and slows cold starts on free tiers. Built a **lightweight Hybrid Frame Index** (`SQLite` metadata filters + `scikit-learn` TF-IDF n-grams + domain synonym ontology cosine similarity) that runs in `<1 ms` locally with zero downloads.

## 3. Asset Generation & Real Issue Resolved
- **Issue hit:** Requested 6 photorealistic aerial drone views via image generation (`image-generator`). The first image (`gate_day_pickup.png`) generated cleanly, showing a blue Ford F-150 entering a modern commercial warehouse compound with a 2-bay garage, loading bay, rooftop dock pad, and perimeter fence. The remaining 5 failed with `HTTP 503 UNAVAILABLE` (server capacity).
- **Fix applied:** Instead of retrying endlessly or mixing mismatched stock photos, we derived the remaining 5 zone views (`garage`, `loading bay`, `midnight gate`, `north fence`, `warehouse smoke`) **directly from the master compound image** via calibrated cropping, realistic low-light CCTV night grading, floodlight/smoke compositing, and programmatic telemetry HUD overlays. Side benefit: **100% spatial consistency** — every frame genuinely looks like the same docked drone panning over the exact same property.
- **Bounding box refinement:** Visually inspected `gate_day_pickup.png` and corrected the hardcoded initial pickup bbox from `(0.35, 0.38, 0.63, 0.68)` to `(0.52, 0.58, 0.67, 0.88)` so the detection overlay hugs the truck accurately.

## 4. Concrete Prompts Used (Reference for Video Walkthrough)
1. **Prompt 1 (Planning):** *"Read `FlytBase Agentic AI Assignment (1).pdf` and prepare a plan to execute this."* → Produced the rubric-aligned 2-day execution plan, feature spec, two-speed architecture diagram, and 3-experiment design.
2. **Prompt 2 (Build):** Approved the plan to scaffold `sentineldock/` with modular Python backend (`models`, `property_config`, `scenarios`, `media`, `vlm_provider`, `rule_engine`, `analyst_agent`, `index_store`, `qa_agent`, `pipeline`, `experiments`), comprehensive `pytest` suite, and 6-tab Streamlit dashboard.
3. **Prompt 3 (Verification & Polish):** Ran `pytest`, executed all 3 reproducible experiments into `data/experiment_results.json`, verified the HUD-rendered drone frames visually, and smoke-tested the Streamlit app end-to-end.

*(Add any follow-up tweaks, prompts, or personal notes you make before recording your final video!)*
