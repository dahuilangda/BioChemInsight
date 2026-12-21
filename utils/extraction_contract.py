import json
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Coordinate = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Page = Annotated[int, Field(ge=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Region(Contract):
    page: Page
    box: list[Coordinate] | None = Field(default=None, min_length=4, max_length=4)
    table: int | None = Field(default=None, ge=0)
    row: str | None = Field(default=None, pattern=r"^R[0-9]+$")
    column: str | None = Field(default=None, pattern=r"^C[0-9]+$")

    @field_validator("box")
    @classmethod
    def ordered(cls, box):
        if box is not None and (box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError("Invalid page region")
        return box


class Component(Contract):
    role: Literal["scaffold", "fragment"]
    position: str = ""
    reference: str = ""
    notation: str = ""
    smiles: str = ""
    source: Region | None = None


class Structure(Contract):
    compound_id: str
    structure_type: str
    smiles: str
    sequence_id: str
    sequence: str
    chain_role: str
    status: str
    cyclic: bool | None
    sources: list[Region]
    components: list[Component]


class Measurement(Contract):
    compound_id: str
    endpoint: str = Field(min_length=1)
    value: str = Field(min_length=1)
    unit: str
    conditions: str
    sources: list[Region]


class Extraction(Contract):
    schema_version: Literal["1.0"]
    structures: list[Structure]
    measurements: list[Measurement]
    gaps: list[str]


def _text(value):
    return "" if value is None else str(value).strip()


def _decode(value):
    if isinstance(value, str) and value.strip().startswith(("[", "{")):
        return json.loads(value)
    return value


def _page(value):
    token = _text(value)
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", token):
        raise ValueError("Invalid source page")
    return int(token.partition(".")[0])


def _pages(value):
    value = _decode(value)
    tokens = value if isinstance(value, list) else re.split(r"[,;\s]+", _text(value))
    pages = []
    for token in tokens:
        try:
            page = _page(token)
        except ValueError:
            continue
        if page > 0:
            pages.append(page)
    return pages


def _region(item, page=None):
    current = item.get("page") or page
    if not current:
        return None
    current = _page(current)
    if page and current != _page(page):
        raise ValueError("Source page differs from region page")
    return Region(page=current, **{k: item[k] for k in ("box", "table", "row", "column") if k in item})


def _sources(raw, pages, *, allow_extra_pages=False):
    cells = _decode(raw) or []
    pages = list(dict.fromkeys(pages))
    if isinstance(cells, dict):
        if cells and all(str(key).isdecimal() for key in cells):
            cells = [_region(value, key) for key, value in cells.items()]
        else:
            cells = [_region(cells, pages[0] if len(pages) == 1 else None)]
    else:
        default = pages[0] if len(pages) == 1 and not allow_extra_pages else None
        cells = [_region(cell, default) for cell in cells]
    sources = [cell for cell in cells if cell]
    if pages and not allow_extra_pages and any(cell.page not in pages for cell in sources):
        raise ValueError("Source page differs from region page")
    located = {cell.page for cell in sources}
    sources.extend(Region(page=p) for p in sorted(set(pages) - located))
    return sorted(sources, key=lambda cell: cell.page)


def _components(row):
    scaffold = _decode(row.get("MARKUSH_SCAFFOLD_REGION")) or {}
    page = row.get("MARKUSH_SCAFFOLD_PAGE")
    ref = _text(row.get("MARKUSH_SCAFFOLD_REF"))
    if scaffold or page or ref:
        yield Component(role="scaffold", reference=ref, source=_region(scaffold, page))
    for item in _decode(row.get("MARKUSH_FRAGMENT_SOURCES")) or []:
        yield Component(role="fragment", reference=_text(item.get("ref")), position=_text(item.get("position")),
                        notation=_text(item.get("source_text")), smiles=_text(item.get("smiles")), source=_region(item))


def _structure(row):
    pages = _pages(row.get("PAGE_NUM")) + _pages(row.get("source_pages") or row.get("SOURCE_PAGES"))
    return Structure(
        compound_id=_text(row.get("COMPOUND_ID") or row.get("SUBJECT") or row.get("compound_id")),
        structure_type=_text(row.get("STRUCTURE_TYPE") or ("sequence_only" if "SEQ_ID" in row else "")),
        smiles=_text(row.get("SMILES") or row.get("SEQUENCE_SMILES") or row.get("smiles")),
        sequence_id=_text(row.get("SEQUENCE_REF") or row.get("SEQ_ID")),
        sequence=_text(row.get("SEQUENCE_TEXT") or row.get("SOURCE_NOTATION") or row.get("SEQUENCE")),
        chain_role=_text(row.get("CHAIN_ROLE")), status=_text(row.get("SEQUENCE_STATUS") or row.get("STATUS")),
        cyclic={"true": True, "false": False}.get(_text(row.get("SEQUENCE_CYCLIC", row.get("CYCLIC"))).lower()),
        sources=_sources(row.get("SEQUENCE_REGIONS"), pages, allow_extra_pages=True), components=list(_components(row)),
    )


def _measurements(row):
    compound = _text(row.get("COMPOUND_ID") or row.get("compound_id"))
    if "endpoint" in row:
        yield Measurement(compound_id=compound, endpoint=_text(row["endpoint"]), value=_text(row.get("value")),
                          unit=_text(row.get("unit")), conditions=_text(row.get("conditions")),
                          sources=_sources(row.get("source_cell"), _pages(row.get("source_page") or row.get("page"))))
        return
    for name, value in row.items():
        if "__" in name or name in {"COMPOUND_ID", "compound_id", "PAGE_NUM", "RECORD_ID", "SMILES"} or not _text(value):
            continue
        yield Measurement(compound_id=compound, endpoint=name, value=_text(value),
                          unit=_text(row.get(f"{name}__unit")), conditions=_text(row.get(f"{name}__conditions")),
                          sources=_sources(row.get(f"{name}__source_cell"), _pages(row.get(f"{name}__source_page"))))


def extraction_gaps(root: Path) -> list[str]:
    for path in (root / "sar_harness.json", root / "audit" / "sar_harness.json"):
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
            return [
                " · ".join(filter(None, [
                    f"p.{gap['page']}" if gap.get("page") else "",
                    _text(gap.get("field")), _text(gap.get("reason") or gap.get("gap_id")),
                ]))
                for gap in report.get("gaps", []) if gap.get("status", "open") == "open"
            ]
    return []


def extraction(structures: list[dict], assays: list[dict], gaps: list[str] | None = None) -> Extraction:
    measurements = [item for row in assays for item in _measurements(row)]
    for row in structures:
        for item in _decode(row.get("BIOACTIVITY_OBSERVATIONS")) or []:
            name = item.get("column") or item.get("endpoint")
            if name and _text(item.get("value")):
                measurements.extend(_measurements({**item, "endpoint": name,
                                                   "compound_id": item.get("subject_id") or row.get("COMPOUND_ID")}))
    issues = list(gaps or [])
    for reading in measurements:
        if not any(source.box for source in reading.sources):
            issues.append(f"Missing measurement position: {reading.compound_id} · {reading.endpoint}")
    return Extraction(schema_version="1.0", structures=[_structure(row) for row in structures],
                      measurements=measurements, gaps=list(dict.fromkeys(issues)))
