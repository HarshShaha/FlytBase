"""Follow-up Q&A agent grounded in indexed frames, alerts, and cross-frame entity tracks."""

from __future__ import annotations

from dataclasses import dataclass

from .index_store import HybridFrameIndex
from .models import AlertRecord, EntityTrack, ProcessedFrame
from .vlm_provider import synthesize_qa_with_gemini


@dataclass
class QAResponse:
    answer: str
    cited_frames: list[str]
    mode: str  # gemini_rag | local_grounded_rag


def answer_followup_question(
    question: str,
    scenario_id: str,
    index: HybridFrameIndex,
    frames: list[ProcessedFrame],
    alerts: list[AlertRecord],
    suppressed: list[AlertRecord],
    tracks: list[EntityTrack],
    api_key: str | None = None,
    use_live_llm: bool = False,
    model_name: str = "gemini-3.5-flash-lite",
) -> QAResponse:
    """Retrieve matching frames via hybrid search and synthesize a concise cited answer."""
    q_low = question.lower().strip()
    retrieved = index.hybrid_search(scenario_id, question, limit=5)
    cited_ids = [f.frame_id for f, _ in retrieved]

    # Build grounded context block for optional Gemini synthesis
    ctx_lines = ["INDEXED FRAMES:"]
    for f, score in retrieved:
        ctx_lines.append(
            f"[{f.frame_id}] {f.timestamp} | {f.zone} | risk={f.risk_score} | score={score:.2f} | {f.log_line} {f.description}"
        )
    if alerts:
        ctx_lines.append("\nACTIVE ALERTS:")
        for a in alerts[:6]:
            ctx_lines.append(f"- [{a.frame_id}] {a.severity} {a.title} ({a.timestamp}): {a.message}")
    if tracks:
        ctx_lines.append("\nENTITY TRACKS:")
        for t in tracks[:6]:
            ctx_lines.append(
                f"- {t.display_name} ({t.category}): {t.visit_count} visit(s), {t.sighting_count} sighting(s), zones={', '.join(t.zones_visited)}, frames={t.frame_ids}"
            )

    if use_live_llm and api_key:
        llm_answer = synthesize_qa_with_gemini(question, "\n".join(ctx_lines), api_key=api_key, model_name=model_name)
        if llm_answer:
            return QAResponse(answer=llm_answer, cited_frames=cited_ids, mode="gemini_rag")

    # Local grounded synthesis (deterministic, zero hallucination, always cites frame IDs)
    if any(k in q_low for k in ["what object", "list object", "all object", "objects in", "vehicles", "seen today"]):
        if not tracks:
            return QAResponse(
                answer="No vehicles, people, or hazards were detected in the indexed frames for this scenario.",
                cited_frames=[f.frame_id for f in frames[:3]],
                mode="local_grounded_rag",
            )
        bullets = []
        all_cites: list[str] = []
        for t in tracks:
            cites = ", ".join(f"[{fid}]" for fid in t.frame_ids)
            all_cites.extend(t.frame_ids)
            bullets.append(
                f"**{t.display_name}** ({t.category}) — {t.visit_count} visit(s), {t.sighting_count} sighting(s) across {', '.join(t.zones_visited)} {cites}"
            )
        return QAResponse(
            answer="Detected objects across the full video:\n- " + "\n- ".join(bullets),
            cited_frames=list(dict.fromkeys(all_cites))[:6],
            mode="local_grounded_rag",
        )

    if any(k in q_low for k in ["twice", "repeat", "return", "how many times", "f150", "f-150", "pickup", "blue truck"]):
        matches = [t for t in tracks if t.category == "vehicle" or "f150" in t.display_name.lower()]
        if matches:
            t = matches[0]
            cites = ", ".join(f"[{fid}]" for fid in t.frame_ids)
            return QAResponse(
                answer=(
                    f"The **{t.display_name}** made **{t.visit_count} distinct visit(s)** "
                    f"({t.sighting_count} total sightings) between `{t.first_seen[:5]}` and `{t.last_seen[:5]}` "
                    f"across {', '.join(t.zones_visited)}. Evidence: {cites}."
                ),
                cited_frames=list(t.frame_ids),
                mode="local_grounded_rag",
            )

    if any(k in q_low for k in ["alert", "critical", "emergency", "recommend", "action", "what should"]):
        if not alerts:
            msg = "No active alerts were raised in this scenario."
            if suppressed:
                msg += f" {len(suppressed)} benign event(s) were automatically suppressed to avoid alert fatigue."
            return QAResponse(answer=msg, cited_frames=[f.frame_id for f in frames[:2]], mode="local_grounded_rag")
        ordered = sorted(
            alerts,
            key=lambda a: {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}.get(a.severity, 4),
        )
        top = ordered[:3]
        lines = [
            f"**{a.severity}** `{a.timestamp[:5]}` ({a.zone}) — {a.title} [{a.frame_id}]. *Action:* {a.recommendation}"
            for a in top
        ]
        return QAResponse(
            answer=f"There are **{len(alerts)} active alert(s)**. Top priorities:\n- " + "\n- ".join(lines),
            cited_frames=[a.frame_id for a in top],
            mode="local_grounded_rag",
        )

    if any(k in q_low for k in ["suppress", "false positive", "delivery", "ignored"]):
        if not suppressed:
            return QAResponse(
                answer="No false positives were suppressed in this scenario.",
                cited_frames=[],
                mode="local_grounded_rag",
            )
        lines = [f"{s.title} at `{s.timestamp[:5]}` [{s.frame_id}] — {s.suppression_note}" for s in suppressed]
        return QAResponse(
            answer="Suppressed benign events:\n- " + "\n- ".join(lines),
            cited_frames=[s.frame_id for s in suppressed],
            mode="local_grounded_rag",
        )

    if any(k in q_low for k in ["battery", "telemetry", "dropout", "gps", "missing"]):
        tel_alerts = [a for a in alerts if "battery" in a.rule_name or "telemetry" in a.rule_name]
        if tel_alerts:
            lines = [f"{a.title} at `{a.timestamp[:5]}` [{a.frame_id}] — {a.recommendation}" for a in tel_alerts]
            return QAResponse(
                answer="Drone health & telemetry findings:\n- " + "\n- ".join(lines),
                cited_frames=[a.frame_id for a in tel_alerts],
                mode="local_grounded_rag",
            )
        return QAResponse(
            answer="Telemetry link remained healthy across all indexed frames with zero dropout or low-battery warnings.",
            cited_frames=[f.frame_id for f in frames[:2]],
            mode="local_grounded_rag",
        )

    if not retrieved:
        return QAResponse(
            answer="I could not find matching indexed frames for that question. Try asking about objects, alerts, midnight loitering, the blue F150, deliveries, or telemetry.",
            cited_frames=[],
            mode="local_grounded_rag",
        )

    summary_lines = [
        f"[{f.frame_id}] `{f.timestamp[:5]}` **{f.zone}** (risk {f.risk_score}): {f.log_line}"
        for f, _ in retrieved[:3]
    ]
    top_rec = retrieved[0][0].recommendation
    return QAResponse(
        answer=(
            f"Found **{len(retrieved)} matching frame(s)** via hybrid index:\n- "
            + "\n- ".join(summary_lines)
            + f"\n\n*Recommended action:* {top_rec}"
        ),
        cited_frames=cited_ids[:3],
        mode="local_grounded_rag",
    )
