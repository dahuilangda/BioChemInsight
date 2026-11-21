"""Agent-mode parsing session: the agent supplies perception, the
deployment runs deterministic chemistry.

Coexists with the model-driven pipeline (mode A). Neither mode affects
the other. The deployment never calls a model in agent mode — the agent
is the model.

Session lifecycle:
  start(pdf_path, output_dir)
      -> creates session, returns session_id
  record_structure_decisions(session_id, decisions)
      -> store per-page structure decisions from the agent
  record_measurements(session_id, observations)
      -> store measurement observations from the agent
  record_notation_rows(session_id, rows)
      -> store OCR'd notation rows
  run_chemistry(session_id)
      -> evidence ladder + SAR join on stored data
  result(session_id)
      -> final report and coverage
"""
from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from typing import Any

_sessions: dict[str, dict[str, Any]] = {}
_SESSION_TTL = 8 * 3600


def create_session(pdf_path: str, output_dir: str) -> dict[str, Any]:
    session_id = uuid.uuid4().hex
    os.makedirs(output_dir, exist_ok=True)
    _sessions[session_id] = {
        "pdf_path": pdf_path,
        "output_dir": output_dir,
        "structure_decisions": {},
        "measurement_observations": [],
        "notation_rows": [],
        "status": "created",
    }
    return {"session_id": session_id}


def get_session(session_id: str) -> dict[str, Any] | None:
    entry = _sessions.get(session_id)
    if entry is None:
        return None
    return entry


def record_structure_decisions(session_id: str,
                               decisions: list[dict[str, Any]]) -> dict:
    session = _sessions.get(session_id)
    if session is None:
        return {"error": "unknown session"}
    for d in decisions:
        page = int(d["page"])
        session["structure_decisions"][page] = d
    session["structure_pages"] = sorted(session["structure_decisions"])
    session["status"] = "structure_pages_recorded"
    return {"structure_pages": session["structure_pages"],
            "count": len(session["structure_pages"])}


def record_measurements(session_id: str,
                        observations: list[dict[str, Any]]) -> dict:
    session = _sessions.get(session_id)
    if session is None:
        return {"error": "unknown session"}
    session["measurement_observations"].extend(observations)
    session["status"] = "measurements_recorded"
    return {"total": len(session["measurement_observations"])}


def record_notation_rows(session_id: str,
                         rows: list[dict[str, Any]]) -> dict:
    session = _sessions.get(session_id)
    if session is None:
        return {"error": "unknown session"}
    session["notation_rows"].extend(rows)
    session["status"] = "notation_rows_recorded"
    return {"total": len(session["notation_rows"])}


def run_chemistry(session_id: str) -> dict[str, Any]:
    """Deterministic chemistry with acceptance routed by data type.

    Sequence rows carrying a declared mass face mass arbitration, the
    same authority as standalone. Massless rows (binding-type patents
    print no masses) are accepted on dual-source agreement: the same
    notation transcribed from two distinct pages. Chart-only readings
    never count as a second source. Everything else keeps its named
    gap."""
    session = _sessions.get(session_id)
    if session is None:
        return {"error": "unknown session"}

    sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if sys_path not in os.sys.path:
        os.sys.path.insert(0, sys_path)

    from utils.peptide_harness import (NotationRow, PeptideResolutionHarness,
                                       write_results_csv)

    harness = PeptideResolutionHarness("AGENT_MODE")
    row_objs = []
    for r in session["notation_rows"]:
        pages = r.get("pages") or [r.get("page")]
        row_objs.append(NotationRow(
            notation=r["notation"], seq_id=str(r.get("seq_id", "")),
            form=r.get("form", ""), declared_mass=r.get("mw"),
            cyclization=r.get("cyclization", {}),
            smiles_reading=r.get("smiles_reading", ""),
            source=f"agent:{pages}"))

    harness.bootstrap(row_objs)

    sequence_verification = _verify_sequence_sources(row_objs, harness.audit)
    measurement_verification = _verify_measurements(
        session["measurement_observations"])

    out_dir = session["output_dir"]
    csv_path = os.path.join(out_dir, "merged.csv")
    write_results_csv(harness, csv_path, row_objs)

    verification_path = os.path.join(out_dir, "verified_measurements.json")
    with open(verification_path, "w", encoding="utf-8") as handle:
        json.dump(measurement_verification, handle, ensure_ascii=False, indent=1)

    coverage = harness.coverage_report()
    coverage["rows_verified"] += len(sequence_verification["dual_source_accepted"])
    coverage["quarantined_rows"] = (
        coverage["rows_seen"] - coverage["rows_verified"])
    retired = {entry["row_index"]
               for entry in sequence_verification["dual_source_accepted"]}
    gap_reasons = Counter()
    for index, record in enumerate(harness.audit):
        if index in retired:
            continue
        for gap in record.get("gaps", []):
            key = gap.get("reason", "").split(':')[0].split(';')[0][:60]
            gap_reasons[key] += 1
    coverage["gap_reasons"] = dict(gap_reasons)
    coverage["sequences_by_authority"] = {
        "mass_arbitration": sum(1 for record in harness.audit if record["ok"]),
        "dual_source_agreement": len(sequence_verification["dual_source_accepted"]),
        "quarantined": len(sequence_verification["single_source"]),
    }
    coverage["measurements"] = {
        "accepted": len(measurement_verification["accepted"]),
        "unverified": len(measurement_verification["unverified"]),
    }
    session["sequence_verification"] = sequence_verification
    session["coverage"] = coverage
    session["status"] = "chemistry_complete"

    report_path = os.path.join(out_dir, "report.md")
    _write_report(session, report_path)

    return {"status": "complete", "report": report_path,
            "coverage": coverage}


def _row_pages(row) -> list:
    raw = row.source
    if raw.startswith("agent:["):
        inner = raw[len("agent:["):-1]
        return [part.strip() for part in inner.split(",") if part.strip()]
    return [raw.split(":", 1)[-1]] if ":" in raw else [raw]


def _verify_sequence_sources(row_objs, audit) -> dict:
    """Dual-source agreement for massless rows: identical notation with
    the same seq_id transcribed from two distinct pages."""
    dual, single = [], []
    for index, (row, record) in enumerate(zip(row_objs, audit)):
        if record["ok"] or row.declared_mass is not None:
            continue
        pages = sorted({_clean_page(page) for page in _row_pages(row)})
        if len(pages) >= 2:
            dual.append({"seq_id": row.seq_id, "notation": row.notation,
                         "pages": pages, "row_index": index})
        else:
            reason = "; ".join(
                gap.get("reason", "") for gap in record.get("gaps", []))[:120]
            single.append({"seq_id": row.seq_id, "notation": row.notation,
                           "page": pages, "reason": reason})
    return {"dual_source_accepted": dual, "single_source": single}


def _clean_page(page) -> str:
    text = str(page or "").strip()
    return text


def _normalize_value(value) -> str:
    text = str(value or "").strip().casefold()
    return text.lstrip("~≈")


def _verify_measurements(observations: list) -> dict:
    """Text- and table-grounded readings with high confidence are
    primary evidence. Chart-position readings need a second source;
    alone they stay unverified with their provenance intact."""
    accepted, unverified = [], []
    grouped: dict[tuple, list] = {}
    for obs in observations:
        key = (str(obs.get("subject", "")).strip().casefold(),
               str(obs.get("endpoint", "")).strip().casefold())
        grouped.setdefault(key, []).append(obs)
    for group in grouped.values():
        kinds = {str(o.get("source_kind", "")).strip().casefold()
                 for o in group}
        has_primary = any(k.startswith(("text", "table")) for k in kinds)
        high = any(str(o.get("confidence", "")).strip().casefold() == "high"
                   for o in group)
        values = {_normalize_value(o.get("value")) for o in group}
        if has_primary and high:
            accepted.extend({**o, "verified_by": "text_source"}
                            for o in group)
        elif len(kinds) >= 2 and len(values) == 1:
            accepted.extend({**o, "verified_by": "dual_source_agreement"}
                            for o in group)
        else:
            unverified.extend({**o,
                               "reason": "single source without printed values"}
                              for o in group)
    return {"accepted": accepted, "unverified": unverified}


def _write_report(session: dict, report_path: str) -> None:
    coverage = session.get("coverage", {})
    rows = session.get("notation_rows", [])
    measurements = session.get("measurement_observations", [])
    sequences = session.get("sequence_verification", {})
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Agent-mode extraction report\n\n")
        f.write(f"- notation rows: {len(rows)}\n")
        f.write(f"- measurement observations: {len(measurements)}\n")
        f.write(f"- verified: {coverage.get('rows_verified', 0)}\n")
        f.write(f"- deferred: {coverage.get('rows_deferred', 0)}\n")
        authority = coverage.get("sequences_by_authority") or {}
        if authority:
            f.write("\n## Sequence acceptance\n\n")
            f.write(f"- mass arbitration: {authority.get('mass_arbitration', 0)}\n")
            f.write(f"- dual-source agreement: {authority.get('dual_source_agreement', 0)}\n")
            f.write(f"- quarantined: {authority.get('quarantined', 0)}\n")
            for entry in sequences.get("dual_source_accepted", []):
                f.write(f"  - {entry.get('seq_id', '')}: pages "
                        f"{','.join(entry.get('pages', []))}\n")
        stats = coverage.get("measurements") or {}
        if stats:
            f.write("\n## Measurement acceptance\n\n")
            f.write(f"- accepted: {stats.get('accepted', 0)}\n")
            f.write(f"- unverified: {stats.get('unverified', 0)}\n")
        gaps = coverage.get("gap_reasons", {})
        if gaps:
            f.write("\n## Named gaps\n\n")
            for reason, count in sorted(gaps.items(), key=lambda x: -x[1])[:15]:
                f.write(f"- ({count}x) {reason}\n")


def get_result(session_id: str) -> dict[str, Any]:
    session = _sessions.get(session_id)
    if session is None:
        return {"error": "unknown session"}
    return {"session_id": session_id, "status": session["status"],
            "coverage": session.get("coverage", {}),
            "output_dir": session.get("output_dir", "")}
