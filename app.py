"""SentinelDock — Two-Speed Drone Security Analyst Agent Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments import estimate_scale_architecture, run_all_experiments
from src.index_store import HybridFrameIndex
from src.media import extract_video_keyframes, render_frame_hud
from src.models import Detection, RawFrameInput, TelemetryPoint
from src.pipeline import run_pipeline
from src.property_config import ZONES
from src.qa_agent import answer_followup_question
from src.scenarios import get_all_scenarios
from src.vlm_provider import AVAILABLE_GEMINI_MODELS, get_effective_api_key

st.set_page_config(
    page_title="SentinelDock | Drone Security Analyst Agent",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Dark Command-Center Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1420px; }
    .hero-wrap {
        background: linear-gradient(135deg, rgba(17,24,39,0.96) 0%, rgba(15,23,42,0.96) 65%, rgba(8,47,73,0.75) 100%);
        border: 1px solid rgba(56,189,248,0.28);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 1.55rem; font-weight: 700; color: #F8FAFC; margin: 0; letter-spacing: -0.02em; }
    .hero-sub { font-size: 0.90rem; color: #94A3B8; margin: 0.2rem 0 0.7rem 0; }
    .summary-pill {
        background: rgba(56,189,248,0.10);
        border-left: 3px solid #38BDF8;
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        color: #E2E8F0;
        font-size: 0.93rem;
        line-height: 1.45;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
        height: 100%;
    }
    .kpi-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8; margin-bottom: 0.2rem; }
    .kpi-val { font-size: 1.45rem; font-weight: 700; color: #F1F5F9; line-height: 1.15; }
    .kpi-note { font-size: 0.76rem; color: #64748B; margin-top: 0.2rem; }
    .alert-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .badge {
        display: inline-block; padding: 0.14rem 0.5rem; border-radius: 999px;
        font-size: 0.70rem; font-weight: 700; letter-spacing: 0.04em; margin-right: 0.35rem;
    }
    .b-crit { background: rgba(244,63,94,0.18); color: #FB7185; border: 1px solid rgba(244,63,94,0.45); }
    .b-high { background: rgba(249,115,22,0.18); color: #FB923C; border: 1px solid rgba(249,115,22,0.45); }
    .b-med  { background: rgba(245,158,11,0.18); color: #FBBF24; border: 1px solid rgba(245,158,11,0.45); }
    .b-low  { background: rgba(52,211,153,0.16); color: #34D399; border: 1px solid rgba(52,211,153,0.40); }
    .b-src  { background: rgba(56,189,248,0.12); color: #7DD3FC; border: 1px solid rgba(56,189,248,0.32); }
    .entity-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.55rem;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 0.35rem; }
    .stTabs [data-baseweb="tab"] {
        background: #111827; border: 1px solid #1F2937; border-radius: 8px;
        padding: 0.45rem 0.9rem; color: #CBD5E1; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(56,189,248,0.16) !important;
        border-color: rgba(56,189,248,0.6) !important;
        color: #F8FAFC !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def sev_badge(sev: str) -> str:
    cls = {
        "CRITICAL": "b-crit",
        "HIGH": "b-high",
        "MEDIUM": "b-med",
        "LOW": "b-low",
    }.get(sev.upper(), "b-src")
    return f'<span class="badge {cls}">{sev.upper()}</span>'


@st.cache_resource
def get_cached_experiments() -> dict:
    cache_file = ROOT / "data" / "experiment_results.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return run_all_experiments(save_path=cache_file)


def init_state() -> None:
    if "custom_frames" not in st.session_state:
        st.session_state.custom_frames = {}  # scenario_id -> list[RawFrameInput]
    if "uploaded_frames" not in st.session_state:
        st.session_state.uploaded_frames = []  # list[RawFrameInput]
    if "ack_alerts" not in st.session_state:
        st.session_state.ack_alerts = set()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = {}  # scenario_id -> list[dict]
    if "frame_bytes_map" not in st.session_state:
        st.session_state.frame_bytes_map = {}
    if "vlm_cache" not in st.session_state:
        st.session_state.vlm_cache = {}


def build_zone_map(frames, selected_frame_id: str) -> go.Figure:
    fig = go.Figure()

    # Draw zone rectangles
    for zname, z in ZONES.items():
        if zname == "Unknown":
            continue
        x1, y1, x2, y2 = z["rect"]
        fig.add_shape(
            type="rect",
            x0=x1,
            y0=1 - y2,
            x1=x2,
            y1=1 - y1,
            fillcolor=z["color"],
            opacity=0.14,
            line=dict(color=z["color"], width=1.6),
        )
        fig.add_annotation(
            x=(x1 + x2) / 2,
            y=1 - (y1 + y2) / 2,
            text=f"<b>{zname}</b>",
            showarrow=False,
            font=dict(color="#CBD5E1", size=11),
            opacity=0.88,
        )

    # Drone flight path
    pxs, pys = [], []
    for f in frames:
        z = ZONES.get(f.zone, ZONES["Dock Pad"])
        pxs.append(z["x"])
        pys.append(1 - z["y"])
    if len(pxs) > 1:
        fig.add_trace(
            go.Scatter(
                x=pxs,
                y=pys,
                mode="lines",
                line=dict(color="rgba(56,189,248,0.45)", width=2, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Event pins
    xs, ys, colors, sizes, hovers, texts = [], [], [], [], [], []
    for f in frames:
        z = ZONES.get(f.zone, ZONES["Dock Pad"])
        jitter = ((f.frame_index % 5) - 2) * 0.016
        xs.append(z["x"] + jitter)
        ys.append((1 - z["y"]) + ((f.frame_index % 3) - 1) * 0.016)
        if f.risk_score >= 80:
            colors.append("#FB7185")
        elif f.risk_score >= 55:
            colors.append("#FB923C")
        elif f.risk_score >= 30:
            colors.append("#FBBF24")
        else:
            colors.append("#34D399")
        is_sel = f.frame_id == selected_frame_id
        sizes.append(20 if is_sel else 11)
        texts.append(f.frame_id if is_sel else "")
        hovers.append(
            f"<b>{f.frame_id}</b> ({f.timestamp[:5]})<br>"
            f"Zone: {f.zone}<br>Risk: {f.risk_score}/100<br>{f.log_line}"
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            text=texts,
            textposition="top center",
            textfont=dict(color="#F8FAFC", size=11),
            marker=dict(
                size=sizes,
                color=colors,
                line=dict(color="#F8FAFC", width=1.6),
            ),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        height=315,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0F172A",
        xaxis=dict(range=[0, 1], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[0, 1], showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


init_state()
scenarios = get_all_scenarios()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛸 SentinelDock")
    st.caption("Two-Speed Drone Security Analyst Agent")
    st.divider()

    scenario_options = list(scenarios.keys())
    if st.session_state.uploaded_frames:
        scenario_options.append("uploaded_session")

    def fmt_sc(sid: str) -> str:
        if sid == "uploaded_session":
            return f"Uploaded Media ({len(st.session_state.uploaded_frames)} frames)"
        return scenarios[sid].name

    active_sid = st.selectbox("Active Scenario", scenario_options, format_func=fmt_sc)

    st.markdown("##### Pipeline Controls")
    sampling_label = st.radio(
        "Frame Sampling Strategy",
        ["Fixed (All Frames)", "Motion/Telemetry-Gated"],
        index=0,
        help="Compare full-stream analysis vs. edge motion-gated keyframe filtering.",
    )
    sampling_mode = "fixed_all" if sampling_label.startswith("Fixed") else "motion_gated"
    motion_thresh = 0.22
    if sampling_mode == "motion_gated":
        motion_thresh = st.slider("Motion Gate Threshold (τ)", 0.05, 0.60, 0.22, 0.01)

    with st.expander("Live VLM (Gemini)", expanded=(active_sid == "uploaded_session")):
        user_api_key = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            help="Paste your Google AI Studio key to run real multimodal frame analysis & Q&A.",
        )
        gemini_model = st.selectbox(
            "Gemini Model",
            AVAILABLE_GEMINI_MODELS,
            index=0,
            help="Defaults to gemini-3.5-flash-lite (recommended for new Gemini API keys). Switch if your key uses another tier.",
        )
        use_live_vlm = st.checkbox(
            "Enable live Gemini calls",
            value=bool(get_effective_api_key(user_api_key) and active_sid == "uploaded_session"),
            help="Runs Gemini on uploaded images/videos (cached in session). Simulated scenarios stay local to save daily free-tier quota.",
        )
        live_on_sim = st.checkbox(
            "Also call Gemini on simulated scenarios",
            value=False,
            help="Off by default so preloaded 12-frame demo scenarios don't burn your 20 req/day free-tier quota.",
        )
        if st.session_state.vlm_cache and st.button("Clear VLM Cache / Re-run", width="stretch"):
            st.session_state.vlm_cache.clear()
            st.rerun()

    effective_key = get_effective_api_key(user_api_key)
    st.divider()
    st.markdown(
        f"**Engine Mode:** `{'LIVE ' + gemini_model.upper() if (use_live_vlm and effective_key) else 'LOCAL TELEMETRY-FUSED'}`\n\n"
        "**Architecture:**\n"
        "- ⚡ Fast Path: deterministic rules\n"
        "- 🧠 Slow Path: episodic memory agent\n"
        "- 🗂 Index: SQLite + TF-IDF/ontology"
    )
    if st.session_state.custom_frames.get(active_sid):
        if st.button("Clear Injected Events", width="stretch"):
            st.session_state.custom_frames[active_sid] = []
            st.rerun()

# Assemble active raw frames
if active_sid == "uploaded_session":
    sc_name = "Uploaded Property Media"
    sc_desc = "Live frames extracted from your uploaded image or video via OpenCV motion gating."
    base_frames = list(st.session_state.uploaded_frames)
else:
    sc_obj = scenarios[active_sid]
    sc_name = sc_obj.name
    sc_desc = sc_obj.description
    base_frames = list(sc_obj.frames)

injected = st.session_state.custom_frames.get(active_sid, [])
all_raw_frames = [*base_frames, *injected]
frame_bytes_lookup = {f.frame_id: f.image_bytes for f in all_raw_frames if f.image_bytes}

# Run pipeline into fresh in-memory hybrid index (VLM results cached in session_state!)
index_store = HybridFrameIndex(":memory:")
with st.spinner(f"Analyzing frames with {gemini_model}...") if (use_live_vlm and effective_key and active_sid == "uploaded_session") else st.container():
    result = run_pipeline(
        scenario_id=active_sid,
        scenario_name=sc_name,
        raw_frames=all_raw_frames,
        index_store=index_store,
        sampling_mode=sampling_mode,
        motion_threshold=motion_thresh,
        api_key=effective_key,
        use_live_vlm=use_live_vlm,
        live_vlm_on_simulated=live_on_sim,
        model_name=gemini_model,
        vlm_cache=st.session_state.vlm_cache,
    )

# ---------------------------------------------------------------------------
# Hero Header + One-Sentence AI Summary + KPI Strip
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-wrap">
      <p class="hero-title">SentinelDock — {result.scenario_name}</p>
      <p class="hero-sub">{sc_desc}</p>
      <div class="summary-pill"><b>One-Sentence AI Summary:</b> {result.one_sentence_summary}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Transparent VLM status / error reporting (never fail silently!)
if result.vlm_errors:
    gemini_ok_n = sum(1 for f in result.frames if f.analyzer_mode == "gemini_vlm")
    first_err = result.vlm_errors[0]
    is_503 = "503" in first_err or "UNAVAILABLE" in first_err
    st.warning(
        f"**Gemini VLM partial fallback:** `{gemini_ok_n}/{len(result.frames)}` frame(s) analyzed by `{gemini_model}`; "
        f"`{len(result.vlm_errors)}` fell back to local CV. First error: `{first_err}`\n\n"
        + (
            "Google's servers reported a temporary demand spike (`503`). Already-analyzed frames are safely cached — click below to retry only the failed frame(s)."
            if is_503
            else "Tip: Verify your API key access, check free-tier rate limits (`429`), or try switching **Gemini Model** in the sidebar."
        )
    )
    if is_503 and st.button("Retry Failed Frame(s)", key="retry_failed_vlm"):
        st.rerun()
elif use_live_vlm and effective_key and result.analyzer_mode == "gemini_vlm":
    st.success(
        f"**Live Gemini VLM Active (`{gemini_model}`)** — analyzed `{sum(1 for f in result.frames if f.analyzer_mode == 'gemini_vlm')}/{len(result.frames)}` frame(s) "
        "(cached in session so scrubbing won't re-call the API)."
    )
elif active_sid == "uploaded_session" and not (use_live_vlm and effective_key):
    st.info(
        "Running **offline CV heuristic scanner**. To analyze your uploaded frames with Gemini Vision, "
        "paste your API key and check **Enable live Gemini calls** in the sidebar (**Live VLM** panel)."
    )

crit_n = sum(1 for a in result.alerts if a.severity == "CRITICAL")
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Indexed Frames</div>'
        f'<div class="kpi-val">{result.sampled_frames}/{result.total_raw_frames}</div>'
        f'<div class="kpi-note">{result.est_tokens_saved_pct:.0f}% filtered by gate</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Active Alerts</div>'
        f'<div class="kpi-val">{len(result.alerts)}</div>'
        f'<div class="kpi-note">{crit_n} critical priority</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Suppressed FPs</div>'
        f'<div class="kpi-val">{len(result.suppressed_alerts)}</div>'
        f'<div class="kpi-note">Alert-fatigue reduction</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Tracked Entities</div>'
        f'<div class="kpi-val">{len(result.entity_tracks)}</div>'
        f'<div class="kpi-note">Cross-frame memory</div></div>',
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Fast-Path Latency</div>'
        f'<div class="kpi-val">{result.avg_fast_path_ms:.2f} ms</div>'
        f'<div class="kpi-note">Slow-path: {result.avg_slow_path_ms:.2f} ms</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_live, tab_alerts, tab_index, tab_qa, tab_inject, tab_exp = st.tabs(
    [
        "Live Patrol & Overview",
        f"Alerts & Logs ({len(result.alerts)})",
        "Frame Index & Search",
        "Follow-Up Q&A",
        "Dynamic Input & Upload",
        "Experiments, Scale & Tests",
    ]
)

# ===========================================================================
# TAB 1: Live Patrol & Overview
# ===========================================================================
with tab_live:
    if not result.frames:
        st.info("No frames available in this scenario yet.")
    else:
        frame_labels = [f"{f.frame_id} · {f.timestamp[:5]} · {f.zone} (Risk {f.risk_score})" for f in result.frames]
        default_idx = max(range(len(result.frames)), key=lambda i: result.frames[i].risk_score)
        sel_idx = st.selectbox(
            "Inspect Frame on Timeline",
            range(len(result.frames)),
            index=default_idx,
            format_func=lambda i: frame_labels[i],
        )
        sel_frame = result.frames[sel_idx]

        col_feed, col_side = st.columns([1.45, 1.0])
        with col_feed:
            hud_img = render_frame_hud(sel_frame, raw_image_bytes=frame_bytes_lookup.get(sel_frame.frame_id))
            st.image(hud_img, caption=f"{sel_frame.log_line} — Telemetry-fused HUD overlay", width="stretch")
            st.markdown(f"**AI Frame Analysis:** {sel_frame.description}")
            st.markdown(f"**Recommended Action:** {sel_frame.recommendation}")

        with col_side:
            st.markdown("##### Property Zone Radar & Flight Path")
            st.plotly_chart(build_zone_map(result.frames, sel_frame.frame_id), width="stretch")

            st.markdown("##### Episodic Memory (Cross-Frame Entities)")
            if result.entity_tracks:
                for t in result.entity_tracks:
                    repeat_tag = ' <span class="badge b-med">REPEAT</span>' if t.visit_count >= 2 else ""
                    st.markdown(
                        f'<div class="entity-card">'
                        f'<b>{t.display_name}</b> ({t.category}){repeat_tag}<br>'
                        f'<span style="color:#94A3B8;font-size:0.82rem;">'
                        f'{t.visit_count} visit(s) · {t.sighting_count} sighting(s) · '
                        f'First {t.first_seen[:5]} → Last {t.last_seen[:5]} · '
                        f'Frames: {", ".join(t.frame_ids)}</span></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No recurring vehicles, persons, or hazards detected.")

        # Risk timeline chart
        st.markdown("##### Risk Score & Battery Telemetry Timeline")
        df_tl = pd.DataFrame(
            [
                {
                    "Frame": f"{f.frame_id} ({f.timestamp[:5]})",
                    "Risk Score": f.risk_score,
                    "Battery %": f.battery_pct if f.battery_pct is not None else None,
                    "Zone": f.zone,
                    "Log": f.log_line,
                }
                for f in result.frames
            ]
        )
        fig_tl = go.Figure()
        fig_tl.add_trace(
            go.Bar(
                x=df_tl["Frame"],
                y=df_tl["Risk Score"],
                name="Risk Score (0-100)",
                marker_color=[
                    "#FB7185" if r >= 80 else "#FB923C" if r >= 55 else "#FBBF24" if r >= 30 else "#34D399"
                    for r in df_tl["Risk Score"]
                ],
                hovertext=df_tl["Log"],
            )
        )
        fig_tl.add_trace(
            go.Scatter(
                x=df_tl["Frame"],
                y=df_tl["Battery %"],
                name="Battery %",
                mode="lines+markers",
                line=dict(color="#38BDF8", width=2),
                yaxis="y2",
            )
        )
        fig_tl.update_layout(
            height=240,
            margin=dict(l=8, r=8, t=14, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0F172A",
            yaxis=dict(title="Risk", range=[0, 105], gridcolor="#1E293B"),
            yaxis2=dict(title="Battery %", range=[0, 105], overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tl, width="stretch")

# ===========================================================================
# TAB 2: Alerts & Logs
# ===========================================================================
with tab_alerts:
    c_al, c_sup = st.columns([1.6, 1.0])
    with c_al:
        st.markdown("##### Prioritized Security & Safety Alerts")
        if not result.alerts:
            st.success("Zero active alerts! Property remained nominal (and benign events were suppressed).")
        else:
            sev_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
            ordered = sorted(result.alerts, key=lambda a: (sev_order.get(a.severity, 9), a.timestamp))
            for a in ordered:
                ack_key = f"{active_sid}:{a.alert_id}"
                is_ack = ack_key in st.session_state.ack_alerts
                src_label = "FAST PATH RULE" if a.source == "FAST_PATH_RULE" else "SLOW PATH AGENT"
                st.markdown(
                    f'<div class="alert-card" style="opacity:{0.55 if is_ack else 1.0}">'
                    f'{sev_badge(a.severity)}<span class="badge b-src">{src_label}</span>'
                    f'<span style="color:#64748B;font-size:0.78rem;">{a.timestamp} · {a.zone} · '
                    f'Frame {a.frame_id} · {a.latency_ms:.2f} ms</span>'
                    f'<div style="font-size:1.0rem;font-weight:600;color:#F8FAFC;margin-top:0.3rem;">{a.title}</div>'
                    f'<div style="color:#CBD5E1;font-size:0.88rem;margin:0.2rem 0;">{a.message}</div>'
                    f'<div style="color:#7DD3FC;font-size:0.84rem;"><b>Action:</b> {a.recommendation}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                btn_lbl = "Unacknowledge" if is_ack else "Acknowledge Alert"
                if st.button(btn_lbl, key=f"btn_{ack_key}"):
                    if is_ack:
                        st.session_state.ack_alerts.discard(ack_key)
                    else:
                        st.session_state.ack_alerts.add(ack_key)
                    st.rerun()

    with c_sup:
        st.markdown("##### Suppressed False Positives")
        if not result.suppressed_alerts:
            st.caption("No suppressed benign events in this scenario.")
        else:
            for s in result.suppressed_alerts:
                st.markdown(
                    f'<div class="entity-card">'
                    f'<span class="badge b-low">SUPPRESSED</span> '
                    f'<b>{s.title}</b><br>'
                    f'<span style="color:#94A3B8;font-size:0.82rem;">{s.timestamp[:5]} · {s.zone} · [{s.frame_id}]<br>'
                    f'Reason: {s.suppression_note}</span></div>',
                    unsafe_allow_html=True,
                )

    st.divider()
    st.markdown("##### Structured Event Log")
    log_df = pd.DataFrame(
        [
            {
                "Frame": f.frame_id,
                "Time": f.timestamp,
                "Zone": f.zone,
                "Log Entry": f.log_line,
                "Event Type": f.event_type,
                "Risk": f.risk_score,
                "Alt (m)": f.altitude_m,
                "Bat (%)": f.battery_pct,
                "Mode": f.camera_mode,
            }
            for f in result.frames
        ]
    )
    st.dataframe(log_df, width="stretch", hide_index=True)
    st.download_button(
        "Download Logs as CSV",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name=f"sentineldock_logs_{active_sid}.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 3: Frame Index & Search
# ===========================================================================
with tab_index:
    st.markdown("##### Hybrid Frame-by-Frame Index Search")
    st.caption("Query by natural language, time window, zone, or object category — compare Hybrid Semantic vs. Keyword SQL live.")

    qc1, qc2, qc3, qc4, qc5 = st.columns([2.2, 1.0, 0.9, 0.9, 0.8])
    with qc1:
        search_q = st.text_input(
            "Search Query",
            value=st.session_state.get("preset_query", ""),
            placeholder="e.g. show all truck events, suspicious activity at night, perimeter breach...",
        )
    with qc2:
        retrieval_mode = st.selectbox("Retriever", ["Hybrid Semantic", "Keyword SQL"])
    with qc3:
        zone_filter = st.selectbox("Zone", ["All", *list(ZONES.keys())])
    with qc4:
        obj_filter = st.selectbox("Object", ["All", "vehicle", "person", "hazard", "animal"])
    with qc5:
        min_risk = st.number_input("Min Risk", 0, 100, 0, step=10)

    tc1, tc2, tc3 = st.columns([1.0, 1.0, 3.0])
    with tc1:
        t_start = st.text_input("Time From (HH:MM:SS)", placeholder="00:00:00")
    with tc2:
        t_end = st.text_input("Time To (HH:MM:SS)", placeholder="23:59:59")
    with tc3:
        st.caption("Quick queries:")
        qp_cols = st.columns(4)
        for col, qtxt in zip(
            qp_cols,
            ["show all truck events", "midnight loitering", "when did pickup return", "smoke or fire"],
        ):
            if col.button(qtxt, key=f"qq_{qtxt}", width="stretch"):
                st.session_state["preset_query"] = qtxt
                st.rerun()

    if retrieval_mode == "Hybrid Semantic":
        hits = index_store.hybrid_search(
            active_sid,
            search_q,
            zone=zone_filter,
            object_category=obj_filter,
            time_start=t_start.strip() or None,
            time_end=t_end.strip() or None,
            min_risk=int(min_risk),
            limit=max(12, len(result.frames)),
        )
    else:
        hits = index_store.keyword_search(
            active_sid,
            search_q,
            zone=zone_filter,
            min_risk=int(min_risk),
            limit=max(12, len(result.frames)),
        )

    st.markdown(f"**{len(hits)} matching frame(s)** via `{retrieval_mode}`")
    if hits:
        cols = st.columns(3)
        for idx, (f, score) in enumerate(hits):
            with cols[idx % 3]:
                thumb = render_frame_hud(f, raw_image_bytes=frame_bytes_lookup.get(f.frame_id), width=640, height=360)
                st.image(thumb, width="stretch")
                st.markdown(
                    f"**{f.frame_id}** · `{f.timestamp[:5]}` · **{f.zone}** · "
                    f"Risk `{f.risk_score}` · Score `{score:.2f}`\n\n"
                    f"<span style='font-size:0.84rem;color:#CBD5E1;'>{f.log_line}</span>",
                    unsafe_allow_html=True,
                )
    else:
        st.warning("No matching frames found. Try broadening the query or switching to Hybrid Semantic mode.")

# ===========================================================================
# TAB 4: Follow-Up Q&A
# ===========================================================================
with tab_qa:
    st.markdown("##### Grounded Follow-Up Q&A (With Frame Citations)")
    st.caption("Ask questions about the full video, repeat visitors, alerts, false positives, or drone health.")

    starters = [
        "What objects were in the video?",
        "Did the blue truck return twice?",
        "What are the top alerts and recommended actions?",
        "Which false positives were suppressed?",
        "Any battery or telemetry issues?",
    ]
    st_cols = st.columns(len(starters))
    clicked_starter = None
    for c, s_q in zip(st_cols, starters):
        if c.button(s_q, key=f"qa_{s_q[:14]}", width="stretch"):
            clicked_starter = s_q

    history = st.session_state.chat_history.setdefault(active_sid, [])
    if clicked_starter:
        ans = answer_followup_question(
            clicked_starter,
            active_sid,
            index_store,
            result.frames,
            result.alerts,
            result.suppressed_alerts,
            result.entity_tracks,
            api_key=effective_key,
            use_live_llm=use_live_vlm,
            model_name=gemini_model,
        )
        history.append({"q": clicked_starter, "a": ans.answer, "cites": ans.cited_frames, "mode": ans.mode})

    user_q = st.chat_input("Ask SentinelDock about this video...")
    if user_q:
        ans = answer_followup_question(
            user_q,
            active_sid,
            index_store,
            result.frames,
            result.alerts,
            result.suppressed_alerts,
            result.entity_tracks,
            api_key=effective_key,
            use_live_llm=use_live_vlm,
            model_name=gemini_model,
        )
        history.append({"q": user_q, "a": ans.answer, "cites": ans.cited_frames, "mode": ans.mode})

    frame_lookup = {f.frame_id: f for f in result.frames}
    if not history:
        st.info("Click a starter question above or ask anything below.")
    for item in reversed(history):
        with st.chat_message("user"):
            st.write(item["q"])
        with st.chat_message("assistant"):
            st.markdown(item["a"])
            if item["cites"]:
                st.caption(f"Cited frames: {', '.join(item['cites'])} · Mode: `{item['mode']}`")
                with st.expander("View cited frame evidence"):
                    e_cols = st.columns(min(3, len(item["cites"])))
                    for ec, fid in zip(e_cols, item["cites"][:3]):
                        if fid in frame_lookup:
                            fr = frame_lookup[fid]
                            ec.image(
                                render_frame_hud(fr, raw_image_bytes=frame_bytes_lookup.get(fid), width=480, height=270),
                                caption=f"{fid} · {fr.timestamp[:5]} ({fr.zone})",
                                width="stretch",
                            )

# ===========================================================================
# TAB 5: Dynamic Input & Upload
# ===========================================================================
with tab_inject:
    sub_inj, sub_up = st.tabs(["Inject Simulated Frame + Telemetry", "Upload Real Image / Video"])

    with sub_inj:
        st.markdown("##### Test the Live Pipeline With Custom Dynamic Events")
        if active_sid == "uploaded_session":
            st.info("Switch to a preloaded scenario in the sidebar to inject simulated events.")
        else:
            with st.form("inject_form"):
                fc1, fc2, fc3 = st.columns(3)
                inj_ts = fc1.text_input("Timestamp (HH:MM:SS)", "02:15:00")
                inj_zone = fc2.selectbox("Zone", [z for z in ZONES.keys() if z != "Unknown"], index=1)
                inj_bat = fc3.slider("Battery %", 5.0, 100.0, 62.0)

                fc4, fc5, fc6 = st.columns(3)
                inj_cat = fc4.selectbox("Object Category", ["person", "vehicle", "hazard", "animal", "none"])
                inj_label = fc5.text_input("Object Label", "person in red jacket")
                inj_beh = fc6.selectbox("Behavior", ["loitering", "crouching", "entering", "parked", "burning", "passing"])

                inj_cap = st.text_input(
                    "Frame Description",
                    "Person in red jacket loitering near keypad well after midnight.",
                )
                fc7, fc8 = st.columns(2)
                inj_mode = fc7.selectbox("Camera Mode", ["NIGHT", "RGB", "THERMAL"])
                inj_drop = fc8.checkbox("Simulate Telemetry / GPS Dropout", value=False)
                inj_img = st.file_uploader(
                    "Attach Custom Frame Image (optional — auto-matches a realistic compound frame if omitted)",
                    type=["jpg", "jpeg", "png"],
                    key="inj_img",
                )
                submitted = st.form_submit_button("Inject Frame & Re-Run Agent", type="primary")

            if submitted:
                existing = st.session_state.custom_frames.setdefault(active_sid, [])
                fid = f"DYN-{len(existing) + 1:03d}"
                custom_bytes = inj_img.read() if inj_img is not None else None

                # Pick a photorealistic matching frame + pixel-tight bbox (never draw fake boxes on procedural roads)
                lbl_low = inj_label.lower()
                matched_asset = ""
                matched_bbox: tuple[float, float, float, float] | None = None
                if custom_bytes is None:
                    if inj_cat == "person" and inj_zone == "Main Gate" and "red" in lbl_low:
                        matched_asset, matched_bbox = "gate_night_red_jacket.png", (0.60, 0.47, 0.65, 0.65)
                    elif inj_cat == "person" and inj_zone == "Main Gate" and inj_mode == "NIGHT":
                        matched_asset, matched_bbox = "gate_night_person.png", (0.54, 0.43, 0.61, 0.74)
                    elif inj_cat == "person" and inj_zone == "North Fence":
                        matched_asset, matched_bbox = "fence_night_breach.png", (0.39, 0.55, 0.46, 0.72)
                    elif inj_cat == "hazard":
                        matched_asset, matched_bbox = "warehouse_smoke_emergency.png", (0.48, 0.01, 0.81, 0.56)
                    elif inj_cat == "vehicle" and inj_zone == "Main Gate":
                        matched_asset, matched_bbox = "gate_day_pickup.png", (0.52, 0.58, 0.67, 0.88)
                    elif inj_cat == "vehicle" and inj_zone == "Garage":
                        matched_asset, matched_bbox = "garage_day_pickup.png", (0.39, 0.55, 0.57, 0.80)
                    elif inj_cat == "vehicle" and inj_zone == "Loading Bay":
                        matched_asset, matched_bbox = "loading_day_delivery.png", (0.45, 0.29, 0.65, 0.53)
                    else:
                        empty_map = {
                            "Main Gate": "gate_day_empty.png",
                            "Garage": "garage_night_empty.png" if inj_mode == "NIGHT" else "dock_day_empty.png",
                            "Loading Bay": "loading_day_empty.png",
                            "North Fence": "fence_day_empty.png",
                            "Dock Pad": "dock_day_empty.png",
                        }
                        matched_asset = empty_map.get(inj_zone, "dock_day_empty.png")
                        matched_bbox = None

                dets = []
                if inj_cat != "none":
                    dets.append(
                        Detection(
                            label=inj_label,
                            category=inj_cat,  # type: ignore[arg-type]
                            confidence=0.92,
                            attributes={"source": "dynamic_injection"},
                            bbox_norm=matched_bbox,
                            signature=f"{inj_cat}:{inj_label.lower().replace(' ', '_')}",
                            behavior=inj_beh,
                        )
                    )
                raw = RawFrameInput(
                    frame_id=fid,
                    frame_index=100 + len(existing),
                    telemetry=TelemetryPoint(
                        timestamp=inj_ts,
                        elapsed_sec=50000.0 + len(existing) * 180.0,
                        zone="Unknown" if inj_drop else inj_zone,
                        altitude_m=None if inj_drop else 20.0,
                        battery_pct=None if inj_drop else inj_bat,
                        camera_mode=inj_mode,
                        telemetry_missing=inj_drop,
                        gps_lock=not inj_drop,
                    ),
                    visual_caption_hint=inj_cap,
                    image_asset=matched_asset,
                    image_bytes=custom_bytes,
                    motion_score=0.78,
                    detections_hint=dets,
                    is_night=(inj_mode == "NIGHT"),
                )
                existing.append(raw)
                st.success(f"Injected `{fid}` into **{sc_name}**! Refreshing pipeline across all tabs...")
                st.rerun()

    with sub_up:
        st.markdown("##### Upload Real Drone/Security Video or Keyframe Image")
        st.caption(
            "Videos are automatically sampled with OpenCV frame-diff motion gating. "
            "Without a Gemini API key, images run through the offline CV heuristic scanner; "
            "add a Gemini key in the sidebar for full multimodal VLM captioning."
        )
        uc1, uc2, uc3, uc4 = st.columns(4)
        up_zone = uc1.selectbox("Assigned Zone", [z for z in ZONES.keys() if z != "Unknown"], key="up_zone")
        up_time = uc2.text_input("Clip Start Time (HH:MM)", "00:05", key="up_time")
        up_cam = uc3.selectbox("Camera Mode", ["NIGHT", "RGB", "THERMAL"], key="up_cam")
        up_max = uc4.number_input(
            "Max Keyframes (0 = no limit)",
            min_value=0,
            value=5,
            step=1,
            key="up_max",
            help="Enter any frame count, or set 0 to extract all keyframes with no cap.",
        )

        uploaded = st.file_uploader(
            "Upload Image (JPG/PNG) or Short Video (MP4/MOV/AVI)",
            type=["jpg", "jpeg", "png", "mp4", "mov", "avi"],
        )
        if uploaded is not None and st.button("Process Uploaded Media", type="primary"):
            data = uploaded.read()
            if uploaded.name.lower().endswith((".mp4", ".mov", ".avi")):
                with st.spinner("Extracting motion-gated keyframes with OpenCV..."):
                    frames_out = extract_video_keyframes(
                        data,
                        max_frames=None if int(up_max) == 0 else int(up_max),
                        base_zone=up_zone,
                        start_time_hhmm=up_time,
                        camera_mode=up_cam,
                    )
                st.session_state.uploaded_frames = frames_out
                st.success(f"Extracted {len(frames_out)} keyframes! Switch Active Scenario in the sidebar to **Uploaded Media**.")
            else:
                st.session_state.uploaded_frames = [
                    RawFrameInput(
                        frame_id="IMG-001",
                        frame_index=0,
                        telemetry=TelemetryPoint(
                            timestamp=f"{up_time}:00",
                            elapsed_sec=0.0,
                            zone=up_zone,
                            altitude_m=24.0,
                            battery_pct=82.0,
                            camera_mode=up_cam,
                        ),
                        image_bytes=data,
                        motion_score=0.7,
                        is_night=(up_cam == "NIGHT"),
                    )
                ]
                st.success("Processed uploaded image! Switch Active Scenario in the sidebar to **Uploaded Media**.")

# ===========================================================================
# TAB 6: Experiments, Scale & Tests
# ===========================================================================
with tab_exp:
    st.markdown("##### Reproducible A/B Experiments")
    exp_data = get_cached_experiments()

    # Experiment 1
    e1 = exp_data["experiment_1"]
    st.markdown(f"**{e1['title']}**")
    st.caption(e1["assumption"])
    df_e1 = pd.DataFrame(e1["results"])
    ec1, ec2 = st.columns([1.2, 1.0])
    with ec1:
        st.dataframe(df_e1, width="stretch", hide_index=True)
    with ec2:
        fig_e1 = px.bar(
            df_e1,
            x="strategy",
            y=["reduction_pct", "event_recall"],
            barmode="group",
            title="Frame Reduction % vs. Event Recall (0-1)",
        )
        fig_e1.update_layout(height=250, margin=dict(l=8, r=8, t=36, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0F172A")
        st.plotly_chart(fig_e1, width="stretch")

    st.divider()

    # Experiment 2 & 3 side by side
    c_e2, c_e3 = st.columns(2)
    with c_e2:
        e2 = exp_data["experiment_2"]
        st.markdown(f"**{e2['title']}**")
        st.caption(e2["assumption"])
        df_e2 = pd.DataFrame(e2["results"])
        st.dataframe(df_e2, width="stretch", hide_index=True)
        fig_e2 = px.bar(df_e2, x="variant", y=["precision", "recall", "f1"], barmode="group")
        fig_e2.update_layout(height=240, margin=dict(l=8, r=8, t=10, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0F172A")
        st.plotly_chart(fig_e2, width="stretch")

    with c_e3:
        e3 = exp_data["experiment_3"]
        st.markdown(f"**{e3['title']}**")
        st.caption("10 natural-language reviewer queries with paraphrased/synonym terms.")
        df_e3 = pd.DataFrame(e3["summary"])
        st.dataframe(df_e3, width="stretch", hide_index=True)
        fig_e3 = px.bar(df_e3, x="method", y=["hit_at_1", "hit_at_3"], barmode="group")
        fig_e3.update_layout(height=240, margin=dict(l=8, r=8, t=10, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0F172A")
        st.plotly_chart(fig_e3, width="stretch")

    st.divider()

    # Interactive Scale Architecture Calculator
    st.markdown("##### Scale Architecture Calculator (1 → 100 → 10,000 Docks)")
    sc1, sc2, sc3 = st.columns(3)
    docks = sc1.select_slider("Fleet Size (Docks)", options=[1, 10, 50, 100, 500, 1000, 5000, 10000], value=100)
    hours = sc2.slider("Patrol Hours / Dock / Day", 1, 24, 8)
    gate_pct = sc3.slider("Edge Motion-Gate Reduction %", 0, 95, 75, step=5)

    est = estimate_scale_architecture(docks, patrol_hours_per_day=hours, motion_gate_reduction_pct=gate_pct)
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Architecture Tier", est["tier"])
    mc2.metric("Gated Monthly VLM Cost", f"${est['gated_monthly_vlm_usd']:,.2f}", delta=f"-${est['monthly_savings_usd']:,.2f} saved")
    mc3.metric("Keyframe Storage / Mo", f"{est['est_keyframe_storage_gb_month']:,.1f} GB")
    mc4.metric("Peak Fleet VLM QPS", f"{est['est_peak_vlm_qps']:,.1f} req/s")
    st.info(f"**Recommended Stack:** {est['recommended_infra']}")

    st.divider()
    st.markdown("##### Live Behavioral Verification Suite")
    if st.button("Run Core Verification Checks"):
        checks = []
        sc_int = scenarios["after_hours_intrusion"]
        r_int = run_pipeline(sc_int.scenario_id, sc_int.name, sc_int.frames, index_store=HybridFrameIndex(":memory:"))
        checks.append(("Truck logged at Garage 12:01", any(f.zone == "Garage" and "12:01" in f.log_line for f in r_int.frames)))
        checks.append(("Repeat blue Ford F150 (count=2)", any(t.visit_count == 2 and "f150" in t.display_name.lower() for t in r_int.entity_tracks)))
        checks.append(("Midnight loitering alert CRITICAL", any(a.severity == "CRITICAL" and a.zone == "Main Gate" for a in r_int.alerts)))

        sc_nor = scenarios["normal_day_shift"]
        r_nor = run_pipeline(sc_nor.scenario_id, sc_nor.name, sc_nor.frames)
        checks.append(("FP suppression on daytime delivery", len(r_nor.alerts) == 0 and len(r_nor.suppressed_alerts) >= 1))

        sc_em = scenarios["emergency_degraded"]
        r_em = run_pipeline(sc_em.scenario_id, sc_em.name, sc_em.frames)
        fired = {a.rule_name for a in r_em.alerts}
        checks.append(("Fire/smoke + telemetry dropout + RTH", {"life_safety_hazard", "telemetry_dropout", "critical_battery_rth"} <= fired))

        for name, ok in checks:
            st.write(f"{'✅' if ok else '❌'} {name}")
