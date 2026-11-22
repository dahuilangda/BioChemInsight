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
      -> store transcribed notation rows (pages: list of source pages)
  run_chemistry(session_id)
      -> acceptance routing + evidence ladder on stored data
  result(session_id)
      -> final report and coverage

Session state is persisted to output_dir/session.json; a restart
reattaches transparently. Sessions expire after _SESSION_TTL seconds.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from typing import Any

_ION_RE = re.compile(r"\[M\+(\d*)H\]\s*(\d+)?\+")
_SEQ_NUM_RE = re.compile(r"SEQ ID\s*No[.:s]*\s*(\d+)", re.IGNORECASE)

_sessions: dict[str, dict[str, Any]] = {}
_session_locks: dict[str, threading.Lock] = {}
_REGISTRY_LOCK = threading.Lock()
_SESSION_TTL = 8 * 3600


def _session_path(output_dir: str, session_id: str) -> str:
    return os.path.join(output_dir, "session.json")


def _persist(session_id: str, session: dict[str, Any]) -> None:
    path = _session_path(session["output_dir"], session_id)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"session_id": session_id, **session}, handle,
                  ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, path)


def _sweep() -> None:
    cutoff = time.time() - _SESSION_TTL
    stale = [sid for sid, s in _sessions.items()
             if s.get("_created", 0) < cutoff]
    for sid in stale:
        _sessions.pop(sid, None)
        _session_locks.pop(sid, None)


def create_session(pdf_path: str, output_dir: str,
                   overwrite: bool = False,
                   style: str | None = None) -> dict[str, Any]:
    existing = os.path.join(output_dir, "session.json")
    if os.path.isfile(existing) and not overwrite:
        try:
            with open(existing, "r", encoding="utf-8") as handle:
                prior = json.load(handle)
        except (OSError, ValueError):
            prior = {}
        has_data = (prior.get("notation_rows")
                    or prior.get("measurement_observations")
                    or prior.get("structure_decisions"))
        if prior.get("session_id") and has_data:
            return {"error": "output_dir holds session "
                    f"{prior['session_id']} with recorded data; pass "
                    "overwrite=true only when discarding it is intended"}
    if style is not None:
        from skills.peptide_assembly import STYLE_OPTIONS
        if style not in STYLE_OPTIONS:
            return {"error": f"unknown assembly style: {style}; valid: "
                    + ", ".join(sorted(STYLE_OPTIONS))}
    session_id = uuid.uuid4().hex
    os.makedirs(output_dir, exist_ok=True)
    with _REGISTRY_LOCK:
        _sweep()
        _sessions[session_id] = {
            "pdf_path": pdf_path,
            "output_dir": output_dir,
            "structure_decisions": {},
            "measurement_observations": [],
            "notation_rows": [],
            "monomer_dictionary": {},
            "style": style,
            "status": "created",
            "_created": time.time(),
        }
        _session_locks[session_id] = threading.Lock()
        _persist(session_id, _sessions[session_id])
    return {"session_id": session_id}


def get_session(session_id: str,
                output_dir_hint: str | None = None) -> dict[str, Any] | None:
    """Registry first; then the caller-supplied output_dir; then the
    process-local index. A restarted service reattaches a session as
    long as anyone can point at where it was created."""
    with _REGISTRY_LOCK:
        session = _sessions.get(session_id)
        if session is not None:
            return session
    for candidate in _session_files(session_id, output_dir_hint):
        try:
            with open(candidate, "r", encoding="utf-8") as handle:
                stored = json.load(handle)
        except (OSError, ValueError):
            continue
        if stored.get("session_id") == session_id:
            stored.pop("session_id", None)
            stored.setdefault("_created", time.time())
            stored.setdefault("monomer_dictionary", {})
            stored["structure_decisions"] = {
                int(key) if str(key).isdecimal() else key: decision
                for key, decision in stored.get("structure_decisions", {}).items()}
            with _REGISTRY_LOCK:
                _sessions[session_id] = stored
                _session_locks.setdefault(session_id, threading.Lock())
            return _sessions[session_id]
    return None


def _session_files(session_id: str, output_dir_hint: str | None) -> list[str]:
    candidates = []
    if output_dir_hint:
        candidates.append(_session_path(output_dir_hint, session_id))
    roots = {s["output_dir"] for s in _sessions.values()}
    for root in roots:
        candidates.append(_session_path(root, session_id))
    return candidates


def _sorted_pages(session: dict) -> list:
    """Decision keys may be strings (JSON round-trip); numeric order beats
    lexicographic for page lists."""
    pages = session.get("structure_decisions", {})
    return sorted((int(value) if str(value).isdecimal() else value
                   for value in pages),
                  key=lambda value: value if isinstance(value, int) else 0)


def _session_lock(session_id: str) -> threading.Lock:
    with _REGISTRY_LOCK:
        return _session_locks.setdefault(session_id, threading.Lock())


def _mutation(session_id: str, mutate, output_dir_hint: str | None = None) -> dict:
    session = get_session(session_id, output_dir_hint)
    if session is None:
        return {"error": "unknown session"}
    lock = _session_lock(session_id)
    with lock:
        current = _sessions.get(session_id)
        if current is not None:
            session = current
        result = mutate(session)
        if "error" not in result:
            session["_created"] = time.time()
            _persist(session_id, session)
        return result


def _require_list(payload_value, name: str) -> list:
    if not isinstance(payload_value, list):
        raise ValueError(f"{name} must be a list")
    return payload_value


def _clean_pages(row: dict) -> list[int]:
    raw = row.get("pages") or [row.get("page")]
    if not isinstance(raw, list):
        raise ValueError(f"row {row.get('alias', '')}: pages must be a list of page numbers")
    pages = []
    for page in raw:
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError(f"row {row.get('alias', '')}: invalid page {page!r}")
        pages.append(page)
    return pages


def _validated_rows(rows: list) -> list[dict]:
    rows = _require_list(rows, "rows")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be an object")
        notation = row.get("notation")
        if not isinstance(notation, str) or not notation.strip():
            raise ValueError(f"row {row.get('alias', '')}: notation must be a non-empty string")
        mw = row.get("mw")
        if mw is not None and (isinstance(mw, bool) or not isinstance(mw, (int, float))
                               or mw != mw or mw in (float("inf"), float("-inf"))):
            raise ValueError(f"row {row.get('alias', '')}: mw must be a finite number")
        _clean_pages(row)
    return rows


def _validated_observations(observations: list) -> list:
    observations = _require_list(observations, "observations")
    for obs in observations:
        if not isinstance(obs, dict):
            raise ValueError("each observation must be an object")
        for field in ("subject", "endpoint"):
            if not str(obs.get(field, "")).strip():
                raise ValueError(f"observation missing {field}")
    return observations


def _validated_decisions(decisions: list) -> list[dict]:
    decisions = _require_list(decisions, "decisions")
    for d in decisions:
        if not isinstance(d, dict):
            raise ValueError("each decision must be an object")
        page = d.get("page")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError(f"decision page must be a positive integer, got {page!r}")
        if not isinstance(d.get("has_structure"), bool):
            raise ValueError(f"decision page {page}: has_structure must be a boolean")
    return decisions


def _validated_dictionary(entries: list) -> list[tuple[str, str]]:
    entries = _require_list(entries, "entries")
    pairs = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each entry must be an object")
        code = str(entry.get("code", "")).strip()
        smiles = str(entry.get("smiles", "")).strip()
        if not code or not smiles:
            raise ValueError("entries need non-empty code and smiles")
        pairs.append((code, smiles))
    return pairs


def record_structure_decisions(session_id: str,
                               decisions: list[dict[str, Any]],
                               output_dir_hint: str | None = None) -> dict:
    decisions = _validated_decisions(decisions)

    def mutate(session: dict[str, Any]) -> dict:
        for d in decisions:
            session["structure_decisions"][d["page"]] = d
        session["structure_pages"] = sorted(session["structure_decisions"])
        session["status"] = "structure_pages_recorded"
        return {"structure_pages": session["structure_pages"],
                "count": len(session["structure_pages"])}

    return _mutation(session_id, mutate, output_dir_hint)


def record_measurements(session_id: str,
                        observations: list[dict[str, Any]],
                        output_dir_hint: str | None = None) -> dict:
    observations = _validated_observations(observations)

    def mutate(session: dict[str, Any]) -> dict:
        session["measurement_observations"].extend(observations)
        session["status"] = "measurements_recorded"
        return {"total": len(session["measurement_observations"])}

    return _mutation(session_id, mutate, output_dir_hint)


def record_notation_rows(session_id: str,
                         rows: list[dict[str, Any]],
                         output_dir_hint: str | None = None) -> dict:
    rows = _validated_rows(rows)

    def mutate(session: dict[str, Any]) -> dict:
        session["notation_rows"].extend(rows)
        session["status"] = "notation_rows_recorded"
        return {"total": len(session["notation_rows"])}

    return _mutation(session_id, mutate, output_dir_hint)


def record_monomer_dictionary(session_id: str, entries: list[dict[str, Any]],
                              output_dir_hint: str | None = None) -> dict:
    """Document-local monomer codebook: the agent transcribes the
    patent's own residue definitions (code -> SMILES). Entries stay
    candidates; mass arbitration still decides."""
    pairs = _validated_dictionary(entries)

    def mutate(session: dict[str, Any]) -> dict:
        for code, smiles in pairs:
            session["monomer_dictionary"][code] = smiles
        return {"total": len(session["monomer_dictionary"]),
                "added": len(pairs)}

    return _mutation(session_id, mutate, output_dir_hint)


def run_chemistry(session_id: str,
                  output_dir_hint: str | None = None) -> dict[str, Any]:
    """Deterministic chemistry with acceptance routed by data type.

    Sequence rows carrying a declared mass face mass arbitration, the
    same authority as standalone. Massless rows (binding-type patents
    print no masses) are accepted on dual-source agreement: the same
    notation with the same seq_id transcribed from distinct pages.
    Observed ESI m/z with charge state arbitrates as an ion authority.
    Chart-only readings never count as a second source. Everything else
    keeps its named gap."""
    session = get_session(session_id, output_dir_hint)
    if session is None:
        return {"error": "unknown session"}
    lock = _session_lock(session_id)
    with lock:
        return _run_chemistry(session_id, session)


def _run_chemistry(session_id: str, session: dict[str, Any]) -> dict[str, Any]:
    sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if sys_path not in os.sys.path:
        os.sys.path.insert(0, sys_path)

    from utils.peptide_harness import (NotationRow, PeptideResolutionHarness,
                                       write_results_csv)

    _attach_ion_observations(
        session["notation_rows"], session["measurement_observations"])

    # Later transcriptions supersede earlier ones: a corrected reading
    # replaces its first pass instead of inflating the row count.
    superseded: dict[str, dict] = {}
    for r in session["notation_rows"]:
        seq_id = str(r.get("seq_id") or "").strip()
        key = (f"seq:{seq_id.casefold()}" if seq_id
               else f"alias:{str(r.get('alias') or r.get('notation')).strip().casefold()}")
        superseded[key] = r
    row_records = list(superseded.values())

    # Codes are document-local: this document's definitions are the
    # codebook, its verified readings stay with it. Nothing leaks to or
    # from other documents. The assembly style comes from the document's
    # own declared chemistry (notation conventions, cap chemistry).
    style = session.get("style")
    style_opts = None
    if style:
        from skills.peptide_assembly import STYLE_OPTIONS
        if style not in STYLE_OPTIONS:
            return {"error": f"unknown assembly style: {style}; valid: "
                    + ", ".join(sorted(STYLE_OPTIONS))}
        style_opts = dict(STYLE_OPTIONS[style])
    harness = PeptideResolutionHarness("AGENT_MODE", style_opts=style_opts,
                                       pin_lexicon=False)
    dictionary = session.get("monomer_dictionary") or {}
    if dictionary:
        harness.ingest_structure_smiles(sorted(dictionary.items()),
                                        source="vision")
    row_objs = []
    for r in row_records:
        row_objs.append(NotationRow(
            notation=r["notation"], seq_id=str(r.get("seq_id", "")),
            form=r.get("form", ""), declared_mass=r.get("mw"),
            ion_mz=r.get("ion_mz"), ion_charge=r.get("ion_charge"),
            cyclization=r.get("cyclization", {}),
            smiles_reading=r.get("smiles_reading", ""),
            page=r.get("pages") or [r.get("page")],
            source="agent"))

    harness.bootstrap(row_objs)

    sequence_verification = _verify_sequence_sources(row_objs, harness.audit)
    measurement_verification = _verify_measurements(
        session["measurement_observations"])

    out_dir = session["output_dir"]
    csv_path = os.path.join(out_dir, "agent_merged.csv")
    write_results_csv(harness, csv_path, row_objs)

    diagnostics = [
        {"seq_id": row.seq_id, "notation": row.notation,
         "failure": record.get("failure_detail")
         or "; ".join(g.get("reason", "") for g in record.get("gaps", []))[:200],
         **({"diagnostics": record["diagnostics"]}
            if record.get("diagnostics") else {})}
        for row, record in zip(row_objs, harness.audit)
        if not record.get("ok") and (record.get("diagnostics")
                                     or record.get("gaps"))
    ]
    diag_path = os.path.join(out_dir, "arbitration_diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, ensure_ascii=False, indent=1)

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
    conventions = Counter(
        record.get("mass_convention") for record in harness.audit
        if record["ok"])
    smiles_match = sum(
        1 for record in harness.audit
        if record["ok"] and not record.get("mass_convention"))
    coverage["sequences_by_authority"] = {
        "declared_mass_arbitration": conventions.get("mono", 0)
                                    + conventions.get("avg", 0),
        "ion_arbitration": conventions.get("ion-mono", 0)
                           + conventions.get("ion-avg", 0),
        "printed_smiles_match": smiles_match,
        "dual_source_agreement": len(sequence_verification["dual_source_accepted"]),
        "quarantined": len(sequence_verification["single_source"]),
    }
    coverage["measurements"] = {
        "accepted": len(measurement_verification["accepted"]),
        "unverified": len(measurement_verification["unverified"]),
    }
    if dictionary:
        coverage["monomer_dictionary"] = len(dictionary)
    # Demand signal for targeted definition harvest: the codes chemistry
    # could not resolve, so the caller knows exactly which definitions to
    # read from the document and feed back.
    unknown_codes = sorted(
        {code for record in harness.audit for code in record.get("unknown", [])
         if code})
    coverage["unknown_codes"] = unknown_codes
    coverage["rows_superseded"] = (len(session["notation_rows"])
                                   - len(row_records))
    session["sequence_verification"] = sequence_verification
    session["coverage"] = coverage
    session["status"] = "chemistry_complete"
    _persist(session_id, session)

    report_path = os.path.join(out_dir, "report.md")
    _write_report(session, report_path)

    return {"status": "complete", "report": report_path,
            "coverage": coverage}


def _ion_seq_number(*texts) -> int | None:
    for text in texts:
        match = _SEQ_NUM_RE.search(str(text or ""))
        if match:
            return int(match.group(1))
    return None


def _attach_ion_observations(rows: list, observations: list) -> int:
    """LC-MS tables print observed m/z at a charge state rather than a
    neutral mass. Match ESI-MS observations to rows by SEQ ID number and
    attach them as ion arbitration evidence."""
    ion_by_seq: dict[int, tuple[float, int]] = {}
    for obs in observations:
        endpoint = str(obs.get("endpoint", ""))
        if "m/z" not in endpoint and "mz" not in endpoint.lower():
            continue
        try:
            mz = float(str(obs.get("value", "")).strip())
        except ValueError:
            continue
        match = _ION_RE.search(
            str(obs.get("unit", "")) + " " + str(obs.get("description", "")))
        if not match:
            continue
        charge = int(match.group(2) or match.group(1) or 1)
        seq = _ion_seq_number(obs.get("subject"), obs.get("description"))
        if seq is not None:
            ion_by_seq.setdefault(seq, (mz, charge))
    attached = 0
    for row in rows:
        seq = _ion_seq_number(row.get("seq_id"), row.get("alias"))
        if seq in ion_by_seq and not row.get("ion_mz"):
            row["ion_mz"], row["ion_charge"] = ion_by_seq[seq]
            attached += 1
    return attached


def _verify_sequence_sources(row_objs, audit) -> dict:
    """Dual-source agreement for massless rows: the same notation with
    the same seq_id transcribed across distinct pages, whether the
    transcriptions live in one row's page list or in separate rows."""
    grouped: dict[tuple, list[int]] = {}
    for index, (row, record) in enumerate(zip(row_objs, audit)):
        if record["ok"] or row.declared_mass is not None:
            continue
        key = (row.seq_id.strip().casefold(),
               str(row.notation or "").strip().casefold())
        grouped.setdefault(key, []).append(index)
    dual, single = [], []
    for indexes in grouped.values():
        pages: set[str] = set()
        for index in indexes:
            raw = row_objs[index].page
            pages.update(_clean_page(page) for page in
                         (raw if isinstance(raw, list) else [raw]))
        first = indexes[0]
        row, record = row_objs[first], audit[first]
        if len(pages) >= 2:
            dual.append({"seq_id": row.seq_id, "notation": row.notation,
                         "pages": sorted(pages), "row_index": first})
        else:
            reason = "; ".join(
                gap.get("reason", "") for gap in record.get("gaps", []))[:120]
            single.append({"seq_id": row.seq_id, "notation": row.notation,
                           "page": sorted(pages), "reason": reason})
    return {"dual_source_accepted": dual, "single_source": single}


def _clean_page(page) -> str:
    return str(page or "").strip()


def _normalize_value(value) -> str:
    text = str(value or "").strip().casefold()
    return text.lstrip("~≈")


def _values_agree(values: set) -> bool:
    """Numeric-looking readings compare within measurement precision;
    everything else compares as text."""
    if len(values) <= 1:
        return True
    parsed = []
    for value in values:
        try:
            parsed.append(float(value))
        except ValueError:
            parsed.append(None)
    if None not in parsed:
        return max(parsed) - min(parsed) <= 0.05 + 1e-9
    return len(values) == 1


def _verify_measurements(observations: list) -> dict:
    """Text- and table-grounded readings with high confidence are
    primary evidence — the primary observation itself must carry the
    confidence, and its value must not conflict with other readings.
    Chart-position readings need a second source; alone they stay
    unverified with their provenance intact."""
    accepted, unverified = [], []
    grouped: dict[tuple, list] = {}
    for obs in observations:
        key = (str(obs.get("subject", "")).strip().casefold(),
               str(obs.get("endpoint", "")).strip().casefold())
        grouped.setdefault(key, []).append(obs)
    for group in grouped.values():
        values = {_normalize_value(o.get("value")) for o in group}
        agree = _values_agree(values)
        primary = [
            o for o in group
            if str(o.get("source_kind", "")).strip().casefold()
            .startswith(("text", "table"))
            and str(o.get("confidence", "")).strip().casefold() == "high"
        ]
        kinds = {str(o.get("source_kind", "")).strip().casefold()
                 for o in group}
        if primary and agree:
            accepted.extend({**o, "verified_by": "text_source"}
                            for o in group)
        elif not primary and len(kinds) >= 2 and agree:
            accepted.extend({**o, "verified_by": "dual_source_agreement"}
                            for o in group)
        elif not agree:
            unverified.extend({**o, "reason": "sources disagree on the value"}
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
        structure_pages = _sorted_pages(session)
        if structure_pages:
            f.write(f"- structure pages: {structure_pages}\n")
        f.write(f"- verified: {coverage.get('rows_verified', 0)}\n")
        f.write(f"- deferred: {coverage.get('rows_deferred', 0)}\n")
        authority = coverage.get("sequences_by_authority") or {}
        if authority:
            f.write("\n## Sequence acceptance\n\n")
            f.write(f"- declared-mass arbitration: {authority.get('declared_mass_arbitration', 0)}\n")
            f.write(f"- ion arbitration: {authority.get('ion_arbitration', 0)}\n")
            f.write(f"- printed-SMILES match: {authority.get('printed_smiles_match', 0)}\n")
            f.write(f"- dual-source agreement: {authority.get('dual_source_agreement', 0)}\n")
            f.write(f"- quarantined: {authority.get('quarantined', 0)}\n")
            for entry in sequences.get("dual_source_accepted", []):
                f.write(f"  - {entry.get('seq_id', '')}: pages "
                        f"{','.join(str(p) for p in entry.get('pages', []))}\n")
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


def get_result(session_id: str,
               output_dir_hint: str | None = None) -> dict[str, Any]:
    session = get_session(session_id, output_dir_hint)
    if session is None:
        return {"error": "unknown session"}
    return {"session_id": session_id, "status": session["status"],
            "coverage": session.get("coverage", {}),
            "structure_pages": _sorted_pages(session),
            "notation_rows": len(session.get("notation_rows", [])),
            "measurement_observations":
                len(session.get("measurement_observations", [])),
            "output_dir": session.get("output_dir", "")}
