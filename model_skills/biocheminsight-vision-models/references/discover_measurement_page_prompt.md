Inspect the whole page for compound-level results. Include biological/biochemical activity,
ADME, pharmacokinetics, toxicity, physicochemical properties, measured product quality attributes
and computational predictions. Include quantitative attributes measured for a subject or sample,
including their relative composition and modification levels. Distinguish sample measurements
from acceptance criteria, procedural settings and reference definitions.
Exclude spectral or elemental records used solely to confirm molecular identity.
A result may be in a table, a structure caption, a panel or a prose record. Protocols alone
and unassigned general statements are not result records, yet a page that describes how an
assay is performed or how its values are interpreted must still be reported as protocol. Do not require a particular
endpoint vocabulary or a familiar table layout. Use row/subject ownership, headers, units,
captions and footnotes. Distinguish experimental from predicted/calculated provenance;
computational provenance is a classification, never a reason to discard a result.

Return a JSON object with these fields.

- `decision` — one of `results`, `no_results`, or `unresolved`.
- `protocol` — `true` only when the page describes how a biological, pharmacological or ADME result is produced or interpreted: the procedure of a binding, efficacy, potency, toxicity, permeability, stability, pharmacokinetic or physicochemical assay; the cells, proteins or animals it uses; incubation, dosing and detection; the data analysis that derives an endpoint; or the definitions of value bands and category symbols such as `+`, `++` or `A`–`D`. Compound synthesis, reaction schemes, reagent or solvent abbreviations, and analytical characterisation used to establish identity or purity (LC-MS, HPLC, UPLC conditions, NMR, retention time, mass errors) are never a protocol. Otherwise `false`. A page can hold both results and a protocol.
- `protocol_evidence` — when `protocol` is true, a brief description naming the assays, targets or endpoints the procedure or definition applies to. Otherwise an empty string.
- `confidence` — one of `high`, `medium`, or `low`.
- `endpoints` — array of objects. Each object has string fields `endpoint`, `target`, `unit`, and `source_kind`. Use an empty string for a missing target or unit. Set `source_kind` to `experimental`, `predicted`, `calculated`, or `unknown`.
- `evidence` — brief description of the visible result evidence.
- `gap` — brief description of missing or illegible evidence, or an empty string.

Use `no_results` and an empty endpoints array when there are no compound-level results. If result records are visibly present but their headers cannot be recovered, use `results`, an empty endpoints array and a specific gap. For endpoint, preserve a visible scientific endpoint symbol/abbreviation when the result header supplies one; do not replace it with a broad activity description. Names
must be understandable scientific endpoint names, not arbitrary assay labels or table numbers.
Do not invent units or targets. Keep distinct result columns distinct.

Identify the measured quantity from the column heading, caption or axis. Subject names,
legend series, treatment groups, specimens, time points and replicates belong to the
observations. They must not create endpoint names or populate the biological target field.
A target is the biological entity acted on or measured by the assay. Return a single
endpoint for subjects sharing the same measured quantity, target, unit and provenance.
Keep measurements separate where the source establishes distinct targets, methods or
directions. Mark continuations with missing headers as a gap and use the preceding
source for their column definitions.
