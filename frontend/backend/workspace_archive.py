from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


MEDIA_TYPE = "application/vnd.biocheminsight.workspace+zip"
MAX_UPLOAD = 550 * 1024 * 1024
MAX_CONTENT = 800 * 1024 * 1024
MAX_METADATA = 96 * 1024 * 1024
MAX_ASSET = 16 * 1024 * 1024
ASSET_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".json"}
SOURCE_MEMBER = "source.pdf"
MANIFEST_MEMBER = "workspace.json"
ASSET_PREFIX = "bci:asset:"


class ArchiveError(ValueError):
    pass


class ArchiveModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ArchiveSource(ArchiveModel):
    id: str = Field(max_length=64)
    name: str = Field(min_length=1, max_length=255)
    sha256: str = Field(min_length=64, max_length=64)
    included: bool


class Revision(ArchiveModel):
    revision: str = Field(min_length=1, max_length=64)
    base_revision: str
    saved_at: str
    actor: dict[str, Any]
    reason: str | None
    restore_of: str | None
    before: list[int]
    after: list[int]
    changes: list[dict[str, Any]] = Field(default_factory=list)


class ViewLayout(ArchiveModel):
    pageSize: Literal[25, 50, 100, 200]
    query: dict[str, Any]
    columns: list[str]
    rows: list[str]
    hidden: list[str]
    hiddenColumns: list[Literal["page", "sample"]] = Field(default_factory=list)
    widths: dict[str, int | float]
    frozen: list[str] = Field(default_factory=list)


class WorkspaceView(ArchiveModel):
    layout: ViewLayout | None = None
    search: str | None = None
    view: Literal["table", "cards"] | None = None
    metadataColumns: list[str] | None = None
    collapsedGroups: list[str] | None = None
    density: Literal["compact", "roomy"] | None = None
    smiles: bool | None = None
    thumbnails: bool | None = None
    assemblyEvidence: bool | None = None
    rowHeight: int | None = Field(default=None, ge=72, le=240)
    page: int | None = Field(default=None, ge=1)


class Workspace(ArchiveModel):
    format: Literal["biocheminsight.workspace"] = "biocheminsight.workspace"
    version: Literal[1] = 1
    source: ArchiveSource
    type: Literal["full_pipeline", "structure_extraction", "bioactivity_extraction"]
    view: WorkspaceView
    rows: list[dict[str, Any]]
    structures: list[int]
    filtered: list[int]
    assays: list[int]
    relationships: list[dict[str, Any]]
    settings: dict[str, Any] = Field(default_factory=dict)
    annotations: dict[str, Any]
    revisions: list[Revision]
    current_revision: str
    assay_context: list[dict[str, Any]] = Field(default_factory=list)


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _path_field(key: str) -> bool:
    name = key.casefold()
    return name in {"image", "segment", "path", "file"} or name.endswith(("_file", "_path", "_files", "_paths"))


def map_paths(value, transform, is_path=False, *, omit_previews=False):
    if isinstance(value, dict):
        result = {}
        fields = {key.casefold(): item for key, item in value.items()}
        for key, item in value.items():
            name = key.casefold()
            box = fields.get("box_coords_file") if name == "image_file" else (
                fields.get("box_path") if name == "image_path" and fields.get("page") else None
            )
            if omit_previews and (
                name in {"page_image_file", "markush_scaffold_page_image_file", "page_image_path"}
                or (isinstance(box, str) and box and transform(box))
            ):
                result[key] = ""
            elif key == "MARKUSH_FRAGMENT_SOURCES" and isinstance(item, str) and item:
                result[key] = json.dumps(map_paths(json.loads(item), transform, omit_previews=omit_previews), ensure_ascii=False, separators=(",", ":"))
            else:
                result[key] = map_paths(item, transform, _path_field(key), omit_previews=omit_previews)
        return result
    if isinstance(value, list):
        return [map_paths(item, transform, is_path, omit_previews=omit_previews) for item in value]
    return transform(value) if is_path and isinstance(value, str) and value else value


class ArchiveWriter:
    def __init__(self, evidence_roots=()):
        self.evidence_roots = frozenset(root.resolve() for root in evidence_roots)
        self.rows: list[dict] = []
        self._row_ids: dict[str, int] = {}
        self.assets: dict[str, Path] = {}
        self._paths: dict[Path, str] = {}

    def record_refs(self, rows: list[dict], root: Path) -> list[int]:
        refs = []
        for row in rows:
            record = self.portable(row, root)
            key = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
            if key not in self._row_ids:
                self._row_ids[key] = len(self.rows)
                self.rows.append(record)
            refs.append(self._row_ids[key])
        return refs

    def portable(self, value, root: Path):
        root = root.resolve()

        def add(raw: str) -> str:
            path = (root / raw).resolve()
            if path in self._paths:
                return self._paths[path]
            suffix = path.suffix.lower()
            if suffix not in ASSET_TYPES or not path.is_file():
                return ""
            if not (path.is_relative_to(root) or any(path.is_relative_to(source) for source in self.evidence_roots)):
                return ""
            if path.stat().st_size > MAX_ASSET:
                raise ArchiveError("An evidence attachment exceeds the workspace size limit")
            member = file_hash(path) + suffix
            self.assets[member] = path
            reference = ASSET_PREFIX + member + '/' + path.name
            self._paths[path] = reference
            return reference

        return map_paths(value, add, omit_previews=True)

    def revision(self, event: dict[str, Any], root: Path) -> Revision:
        from utils.review_audit import changes

        before = self.record_refs(event["records"], root)
        after = self.record_refs(event["after_records"], root)
        return Revision(
            revision=event["revision"], base_revision=str(event.get("base_revision") or "0"),
            saved_at=event["saved_at"], actor=event["actor"], reason=event.get("reason"),
            restore_of=event.get("restore_of"), before=before, after=after,
            changes=changes([self.rows[ref] for ref in before], [self.rows[ref] for ref in after]),
        )

    def write(self, path: Path, workspace: Workspace, pdf: Path | None):
        metadata = workspace.model_dump_json().encode("utf-8")
        total = len(metadata) + sum(asset.stat().st_size for asset in self.assets.values())
        if pdf:
            total += pdf.stat().st_size
        if len(metadata) > MAX_METADATA or total > MAX_CONTENT:
            raise ArchiveError("This workspace exceeds the archive size limit")
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr(MANIFEST_MEMBER, metadata)
            if pdf:
                archive.write(pdf, SOURCE_MEMBER, compress_type=zipfile.ZIP_STORED)
            for name, asset in sorted(self.assets.items()):
                archive.write(asset, f"evidence/{name}", compress_type=zipfile.ZIP_STORED)
        if path.stat().st_size > MAX_UPLOAD:
            raise ArchiveError("This workspace exceeds the archive download limit")


def _valid_asset_name(name: str) -> bool:
    digest, dot, suffix = name.partition(".")
    return len(digest) == 64 and all(char in "0123456789abcdef" for char in digest) and dot + suffix in ASSET_TYPES


def read_workspace(path: Path, staging: Path) -> Workspace:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if (len(entries) > 30_000 or len({item.filename for item in entries}) != len(entries)
                    or sum(item.file_size for item in entries) > MAX_CONTENT):
                raise ArchiveError("Invalid archive members or workspace size")
            manifest = archive.getinfo(MANIFEST_MEMBER)
            if manifest.file_size > MAX_METADATA:
                raise ArchiveError("Workspace metadata exceeds the size limit")
            metadata = json.loads(archive.read(manifest))
            if not isinstance(metadata, dict) or metadata.get("format") != "biocheminsight.workspace" or metadata.get("version") != 1:
                raise ArchiveError("Unsupported workspace format or version")
            workspace = Workspace.model_validate(metadata)
            evidence = staging / "evidence"
            evidence.mkdir()
            for item in entries:
                name = item.filename
                if name == MANIFEST_MEMBER:
                    continue
                if name == SOURCE_MEMBER and workspace.source.included:
                    target = staging / SOURCE_MEMBER
                elif name.startswith("evidence/") and _valid_asset_name(name[9:]) and item.file_size <= MAX_ASSET:
                    target = evidence / name[9:]
                else:
                    raise ArchiveError("Unexpected workspace archive member")
                with archive.open(item) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                expected = workspace.source.sha256 if name == SOURCE_MEMBER else target.stem
                if file_hash(target) != expected:
                    raise ArchiveError("Workspace attachment checksum does not match")
            if workspace.source.included != (staging / SOURCE_MEMBER).is_file():
                raise ArchiveError("Workspace source PDF is missing")
            record_sizes = [len(json.dumps(row, ensure_ascii=False).encode()) for row in workspace.rows]
            expanded = 0
            for refs in (workspace.structures, workspace.filtered, workspace.assays,
                         *(refs for event in workspace.revisions for refs in (event.before, event.after))):
                for ref in refs:
                    if ref < 0 or ref >= len(record_sizes):
                        raise ArchiveError("Invalid workspace record reference")
                    expanded += record_sizes[ref] + 1
                    if expanded > MAX_CONTENT:
                        raise ArchiveError("Expanded workspace history exceeds the size limit")
            return workspace
    except (KeyError, ValidationError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError,
            NotImplementedError, RuntimeError, RecursionError) as exc:
        raise ArchiveError("Invalid workspace archive") from exc


def restore_paths(value, evidence: Path, target: Path):
    def resolve(reference: str) -> str:
        value = reference.removeprefix(ASSET_PREFIX)
        name, slash, filename = value.partition("/")
        if (reference == value or not _valid_asset_name(name) or not (evidence / name).is_file()
                or not slash or Path(filename).name != filename or len(filename) > 255
                or Path(filename).suffix.lower() != Path(name).suffix or "\x00" in filename):
            raise ArchiveError("Invalid or missing workspace evidence reference")
        directory = evidence / name
        alias = evidence / "files" / name / filename
        alias.parent.mkdir(parents=True, exist_ok=True)
        if not alias.exists():
            alias.hardlink_to(directory)
        return str(target / "files" / name / filename)

    return map_paths(value, resolve)
