"""Hybrid frame-by-frame index: SQLite structured metadata store + TF-IDF/ontology semantic cosine search."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import AlertRecord, Detection, EntityTrack, ProcessedFrame
from .property_config import QUERY_SYNONYMS


STOPWORDS = {
    "the", "a", "an", "at", "by", "in", "on", "of", "to", "for", "and", "or",
    "is", "was", "were", "did", "do", "does", "when", "what", "where", "which",
    "show", "all", "me", "near", "along", "after", "with", "from", "this", "that",
}


def _content_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9\-]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


def expand_query_with_ontology(query: str) -> str:
    """Expand natural-language terms using domain security synonyms for semantic recall."""
    tokens = _content_tokens(query)
    expanded: list[str] = list(tokens)
    for tok in tokens:
        if tok in QUERY_SYNONYMS:
            expanded.extend(QUERY_SYNONYMS[tok])
    # Phrase checks
    q_low = query.lower()
    for phrase, syns in QUERY_SYNONYMS.items():
        if " " in phrase and phrase in q_low:
            expanded.extend(syns)
    return " ".join(expanded)


class HybridFrameIndex:
    """Stores analyzed frames, alerts, and entity tracks in SQLite with hybrid semantic search."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None
        self._doc_frame_ids: list[str] = []
        self._doc_scenario_ids: list[str] = []
        self._corpus_texts: list[str] = []

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                scenario_id TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                elapsed_sec REAL NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL,
                battery_pct REAL,
                camera_mode TEXT,
                description TEXT NOT NULL,
                log_line TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                linked_entities_json TEXT NOT NULL,
                analyzer_mode TEXT,
                processing_ms REAL,
                motion_score REAL,
                image_asset TEXT,
                telemetry_json TEXT NOT NULL,
                suppressed_fp INTEGER DEFAULT 0,
                suppression_reason TEXT DEFAULT '',
                recommendation TEXT DEFAULT '',
                search_text TEXT NOT NULL,
                PRIMARY KEY (scenario_id, frame_id)
            );

            CREATE TABLE IF NOT EXISTS alerts (
                scenario_id TEXT NOT NULL,
                alert_id TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                severity TEXT NOT NULL,
                source TEXT NOT NULL,
                rule_name TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                confidence REAL NOT NULL,
                latency_ms REAL NOT NULL,
                acknowledged INTEGER DEFAULT 0,
                suppressed INTEGER DEFAULT 0,
                suppression_note TEXT DEFAULT '',
                evidence_json TEXT NOT NULL,
                PRIMARY KEY (scenario_id, alert_id)
            );

            CREATE TABLE IF NOT EXISTS entity_tracks (
                scenario_id TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                display_name TEXT NOT NULL,
                category TEXT NOT NULL,
                visit_count INTEGER NOT NULL,
                sighting_count INTEGER NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                zones_json TEXT NOT NULL,
                frame_ids_json TEXT NOT NULL,
                max_dwell_sec REAL NOT NULL,
                notes TEXT DEFAULT '',
                PRIMARY KEY (scenario_id, entity_key)
            );

            CREATE INDEX IF NOT EXISTS idx_frames_time ON frames(scenario_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(scenario_id, zone);
            CREATE INDEX IF NOT EXISTS idx_frames_event ON frames(scenario_id, event_type);
            """
        )
        self.conn.commit()

    def clear_scenario(self, scenario_id: str) -> None:
        cur = self.conn.cursor()
        cur.execute("DELETE FROM frames WHERE scenario_id = ?", (scenario_id,))
        cur.execute("DELETE FROM alerts WHERE scenario_id = ?", (scenario_id,))
        cur.execute("DELETE FROM entity_tracks WHERE scenario_id = ?", (scenario_id,))
        self.conn.commit()

    def index_scenario(
        self,
        scenario_id: str,
        frames: list[ProcessedFrame],
        alerts: list[AlertRecord],
        suppressed: list[AlertRecord],
        tracks: list[EntityTrack],
    ) -> None:
        self.clear_scenario(scenario_id)
        cur = self.conn.cursor()

        for f in frames:
            det_text = " ".join(
                f"{d.label} {d.category} {d.behavior} " + " ".join(f"{k} {v}" for k, v in d.attributes.items())
                for d in f.detections
            )
            search_text = f"{f.frame_id} {f.timestamp} {f.zone} {f.camera_mode} {f.event_type} {f.description} {f.log_line} {det_text} {' '.join(f.tags)} {f.recommendation}"
            cur.execute(
                """
                INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    f.scenario_id,
                    f.frame_id,
                    f.frame_index,
                    f.timestamp,
                    f.elapsed_sec,
                    f.zone,
                    f.altitude_m,
                    f.battery_pct,
                    f.camera_mode,
                    f.description,
                    f.log_line,
                    f.risk_score,
                    f.event_type,
                    json.dumps([d.to_dict() for d in f.detections]),
                    json.dumps(f.tags),
                    json.dumps(f.linked_entities),
                    f.analyzer_mode,
                    f.processing_ms,
                    f.motion_score,
                    f.image_asset,
                    json.dumps(f.telemetry),
                    1 if f.suppressed_false_positive else 0,
                    f.suppression_reason,
                    f.recommendation,
                    search_text.lower(),
                ),
            )

        for a in [*alerts, *suppressed]:
            cur.execute(
                """
                INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    a.scenario_id,
                    a.alert_id,
                    a.frame_id,
                    a.timestamp,
                    a.zone,
                    a.severity,
                    a.source,
                    a.rule_name,
                    a.title,
                    a.message,
                    a.recommendation,
                    a.confidence,
                    a.latency_ms,
                    1 if a.acknowledged else 0,
                    1 if a.suppressed else 0,
                    a.suppression_note,
                    json.dumps(a.evidence_frame_ids),
                ),
            )

        for t in tracks:
            cur.execute(
                """
                INSERT INTO entity_tracks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    scenario_id,
                    t.entity_key,
                    t.display_name,
                    t.category,
                    t.visit_count,
                    t.sighting_count,
                    t.first_seen,
                    t.last_seen,
                    json.dumps(t.zones_visited),
                    json.dumps(t.frame_ids),
                    t.max_dwell_sec,
                    t.notes,
                ),
            )

        self.conn.commit()
        self._rebuild_vector_index()

    def _rebuild_vector_index(self) -> None:
        rows = self.conn.execute(
            "SELECT scenario_id, frame_id, search_text FROM frames ORDER BY scenario_id, frame_index"
        ).fetchall()
        self._doc_scenario_ids = [r["scenario_id"] for r in rows]
        self._doc_frame_ids = [r["frame_id"] for r in rows]
        self._corpus_texts = [r["search_text"] for r in rows]
        if self._corpus_texts:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self._doc_matrix = self._vectorizer.fit_transform(self._corpus_texts)
        else:
            self._vectorizer = None
            self._doc_matrix = None

    def _row_to_frame(self, row: sqlite3.Row) -> ProcessedFrame:
        dets_raw = json.loads(row["detections_json"])
        dets = [
            Detection(
                label=d["label"],
                category=d["category"],
                confidence=d["confidence"],
                attributes=d.get("attributes", {}),
                bbox_norm=tuple(d["bbox_norm"]) if d.get("bbox_norm") else None,  # type: ignore[arg-type]
                signature=d.get("signature", ""),
                behavior=d.get("behavior", "present"),
            )
            for d in dets_raw
        ]
        return ProcessedFrame(
            scenario_id=row["scenario_id"],
            frame_id=row["frame_id"],
            frame_index=row["frame_index"],
            timestamp=row["timestamp"],
            elapsed_sec=row["elapsed_sec"],
            zone=row["zone"],
            altitude_m=row["altitude_m"],
            battery_pct=row["battery_pct"],
            camera_mode=row["camera_mode"],
            description=row["description"],
            log_line=row["log_line"],
            risk_score=row["risk_score"],
            event_type=row["event_type"],
            detections=dets,
            tags=json.loads(row["tags_json"]),
            linked_entities=json.loads(row["linked_entities_json"]),
            analyzer_mode=row["analyzer_mode"],
            processing_ms=row["processing_ms"],
            motion_score=row["motion_score"],
            image_asset=row["image_asset"] or "",
            telemetry=json.loads(row["telemetry_json"]),
            suppressed_false_positive=bool(row["suppressed_fp"]),
            suppression_reason=row["suppression_reason"] or "",
            recommendation=row["recommendation"] or "",
        )

    def keyword_search(
        self,
        scenario_id: str,
        query: str,
        zone: str | None = None,
        min_risk: int = 0,
        limit: int = 10,
    ) -> list[tuple[ProcessedFrame, float]]:
        """Baseline exact SQL/keyword search (used for dashboard comparison & Experiment 3)."""
        q_clean = query.strip().lower()
        sql = "SELECT * FROM frames WHERE scenario_id = ? AND risk_score >= ?"
        params: list[Any] = [scenario_id, min_risk]
        if zone and zone != "All":
            sql += " AND zone = ?"
            params.append(zone)
        rows = self.conn.execute(sql, params).fetchall()
        tokens = _content_tokens(q_clean)

        scored: list[tuple[ProcessedFrame, float]] = []
        for r in rows:
            txt = r["search_text"]
            if not tokens:
                scored.append((self._row_to_frame(r), 1.0))
                continue
            hits = sum(1 for tok in tokens if tok in txt)
            if hits > 0:
                scored.append((self._row_to_frame(r), round(hits / len(tokens), 3)))
        scored.sort(key=lambda x: (-x[1], -x[0].risk_score, x[0].frame_index))
        return scored[:limit]

    def hybrid_search(
        self,
        scenario_id: str,
        query: str,
        zone: str | None = None,
        object_category: str | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
        min_risk: int = 0,
        limit: int = 10,
    ) -> list[tuple[ProcessedFrame, float]]:
        """Hybrid search combining SQL metadata filters + ontology-expanded TF-IDF cosine similarity."""
        sql = "SELECT * FROM frames WHERE scenario_id = ? AND risk_score >= ?"
        params: list[Any] = [scenario_id, min_risk]
        if zone and zone != "All":
            sql += " AND zone = ?"
            params.append(zone)
        if time_start:
            sql += " AND timestamp >= ?"
            params.append(time_start)
        if time_end:
            sql += " AND timestamp <= ?"
            params.append(time_end)
        sql += " ORDER BY frame_index ASC"
        rows = self.conn.execute(sql, params).fetchall()

        frames = [self._row_to_frame(r) for r in rows]
        if object_category and object_category != "All":
            cat_low = object_category.lower()
            frames = [f for f in frames if any(d.category == cat_low for d in f.detections)]

        if not query.strip():
            return [(f, 1.0) for f in frames[:limit]]

        if not frames or self._vectorizer is None or self._doc_matrix is None:
            return []

        expanded_q = expand_query_with_ontology(query)
        q_vec = self._vectorizer.transform([expanded_q])
        q_tokens = set(_content_tokens(query))
        expanded_tokens = set(_content_tokens(expanded_q))

        # Compute cosine score strictly over rows belonging to this filtered candidate set
        id_to_pos = {
            (sc, fid): i for i, (sc, fid) in enumerate(zip(self._doc_scenario_ids, self._doc_frame_ids))
        }
        sims = cosine_similarity(q_vec, self._doc_matrix).ravel()

        scored: list[tuple[ProcessedFrame, float]] = []
        for f in frames:
            pos = id_to_pos.get((f.scenario_id, f.frame_id))
            if pos is None:
                continue
            cos = float(sims[pos])
            doc_txt = self._corpus_texts[pos]
            exact_bonus = sum(0.08 for t in q_tokens if len(t) > 1 and t in doc_txt)
            syn_bonus = sum(0.03 for t in expanded_tokens if len(t) > 2 and t in doc_txt)
            score = cos + exact_bonus + min(0.24, syn_bonus)
            if score > 0.04:
                scored.append((f, round(min(1.0, score), 3)))

        # Sort by semantic relevance, then risk_score tie-breaker
        scored.sort(key=lambda x: (-x[1], -x[0].risk_score, x[0].frame_index))
        return scored[:limit]

    def get_all_frames(self, scenario_id: str) -> list[ProcessedFrame]:
        rows = self.conn.execute(
            "SELECT * FROM frames WHERE scenario_id = ? ORDER BY frame_index ASC", (scenario_id,)
        ).fetchall()
        return [self._row_to_frame(r) for r in rows]

    def acknowledge_alert(self, scenario_id: str, alert_id: str, value: bool = True) -> None:
        self.conn.execute(
            "UPDATE alerts SET acknowledged = ? WHERE scenario_id = ? AND alert_id = ?",
            (1 if value else 0, scenario_id, alert_id),
        )
        self.conn.commit()
