"""Approved local documentation & synthetic reference ingestor for MediCortex AI RAG."""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

# Strictly approved knowledge sources — NEVER ingest data/raw/ or patient records/PHI.
APPROVED_MARKDOWN_SOURCES: tuple[tuple[str, str, bool], ...] = (
    ("docs/architecture.md", "system_architecture", False),
    ("docs/data_dictionary.md", "data_dictionary", False),
    ("docs/leakage_controls.md", "leakage_governance", False),
    ("docs/mimic_iv_governance_and_scale_spec.md", "mimic_governance", False),
    ("docs/mimic_iv_source_to_target_mapping.md", "mimic_mapping", False),
)

APPROVED_CSV_SOURCES: tuple[tuple[str, str, bool], ...] = (
    ("data/reference/drugbank_ddi_sample.csv", "synthetic_ddi_reference", True),
    ("data/reference/contraindications_sample.csv", "synthetic_contraindication_reference", True),
)

APPROVED_YAML_SOURCES: tuple[tuple[str, str, bool], ...] = (
    ("ml/config/clinical_mappings.yaml", "clinical_item_mapping", False),
)

_FORBIDDEN_PATH_PARTS = ("raw", "mimic_iv", "mimic_iii", "patients", "notes", "secret", ".env")


@dataclass(frozen=True)
class ApprovedDocumentChunk:
    """Immutable chunk with cryptographic provenance for citation-grounded retrieval."""

    chunk_id: str
    source_path: str
    category: str
    section_title: str
    text: str
    sha256: str
    is_synthetic_reference: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _assert_safe_source_path(rel_path: str, project_root: Path) -> Path:
    normalized = rel_path.replace("\\", "/").strip("/")
    lowered_parts = [p.lower() for p in Path(normalized).parts]
    if any(part in _FORBIDDEN_PATH_PARTS for part in lowered_parts):
        raise ValueError(f"Blocked forbidden RAG source path (potential clinical/raw/secret scope): {rel_path}")
    resolved = (project_root / normalized).resolve()
    if not str(resolved).startswith(str(project_root.resolve())):
        raise ValueError(f"Blocked path traversal outside project root: {rel_path}")
    return resolved


def _chunk_text_blocks(
    *,
    rel_path: str,
    category: str,
    raw_text: str,
    is_synthetic_reference: bool,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[ApprovedDocumentChunk]:
    lines = raw_text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = Path(rel_path).stem
    current_lines: list[str] = []

    for line in lines:
        heading_match = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if heading_match:
            if current_lines:
                sections.append((current_title, current_lines))
                current_lines = []
            current_title = heading_match.group(2).strip()
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    chunks: list[ApprovedDocumentChunk] = []
    chunk_counter = 0
    for section_title, sec_lines in sections:
        body = "\n".join(line.rstrip() for line in sec_lines).strip()
        if not body:
            continue
        start = 0
        while start < len(body):
            end = min(len(body), start + max_chars)
            snippet = body[start:end].strip()
            if snippet:
                chunk_counter += 1
                chunk_id = f"{Path(rel_path).stem}::c{chunk_counter:03d}"
                digest = hashlib.sha256(f"{rel_path}|{section_title}|{snippet}".encode("utf-8")).hexdigest()
                chunks.append(
                    ApprovedDocumentChunk(
                        chunk_id=chunk_id,
                        source_path=rel_path,
                        category=category,
                        section_title=section_title,
                        text=snippet,
                        sha256=digest,
                        is_synthetic_reference=is_synthetic_reference,
                    )
                )
            if end >= len(body):
                break
            start = max(start + 1, end - overlap_chars)

    return chunks


def _ingest_reference_csv(rel_path: str, full_path: Path, category: str, is_synthetic_reference: bool) -> list[ApprovedDocumentChunk]:
    chunks: list[ApprovedDocumentChunk] = []
    with full_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            parts = [f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip() != ""]
            text = " | ".join(parts)
            section = row.get("ingredient_a_name") or row.get("ingredient_name") or f"row_{idx}"
            if "ingredient_b_name" in row and row.get("ingredient_b_name"):
                section = f"{section} + {row['ingredient_b_name']} ({row.get('severity', 'unspecified')})"
            digest = hashlib.sha256(f"{rel_path}|{section}|{text}".encode("utf-8")).hexdigest()
            chunks.append(
                ApprovedDocumentChunk(
                    chunk_id=f"{Path(rel_path).stem}::r{idx:03d}",
                    source_path=rel_path,
                    category=category,
                    section_title=section,
                    text=text,
                    sha256=digest,
                    is_synthetic_reference=is_synthetic_reference or str(row.get("is_synthetic", "")).lower() == "true",
                )
            )
    return chunks


def _ingest_yaml_mappings(rel_path: str, full_path: Path, category: str, is_synthetic_reference: bool) -> list[ApprovedDocumentChunk]:
    payload = yaml.safe_load(full_path.read_text(encoding="utf-8")) or {}
    chunks: list[ApprovedDocumentChunk] = []
    idx = 0
    for top_key, top_val in payload.items():
        if isinstance(top_val, dict):
            for sub_key, sub_val in top_val.items():
                idx += 1
                rendered = f"{top_key}.{sub_key}: {sub_val}"
                digest = hashlib.sha256(f"{rel_path}|{top_key}.{sub_key}|{rendered}".encode("utf-8")).hexdigest()
                chunks.append(
                    ApprovedDocumentChunk(
                        chunk_id=f"{Path(rel_path).stem}::y{idx:03d}",
                        source_path=rel_path,
                        category=category,
                        section_title=f"{top_key}: {sub_key}",
                        text=rendered,
                        sha256=digest,
                        is_synthetic_reference=is_synthetic_reference,
                    )
                )
        else:
            idx += 1
            rendered = f"{top_key}: {top_val}"
            digest = hashlib.sha256(f"{rel_path}|{top_key}|{rendered}".encode("utf-8")).hexdigest()
            chunks.append(
                ApprovedDocumentChunk(
                    chunk_id=f"{Path(rel_path).stem}::y{idx:03d}",
                    source_path=rel_path,
                    category=category,
                    section_title=str(top_key),
                    text=rendered,
                    sha256=digest,
                    is_synthetic_reference=is_synthetic_reference,
                )
            )
    return chunks


def ingest_approved_knowledge_sources(
    project_root: str | Path,
    extra_markdown_sources: tuple[tuple[str, str, bool], ...] = (),
) -> tuple[list[ApprovedDocumentChunk], list[dict[str, Any]]]:
    """Load only approved project docs & synthetic safety reference fixtures."""
    root = Path(project_root).resolve()
    chunks: list[ApprovedDocumentChunk] = []
    source_manifest: list[dict[str, Any]] = []

    for rel_path, category, is_synthetic in APPROVED_MARKDOWN_SOURCES + extra_markdown_sources:
        full_path = _assert_safe_source_path(rel_path, root)
        if not full_path.exists():
            continue
        raw_text = full_path.read_text(encoding="utf-8", errors="replace")
        md_chunks = _chunk_text_blocks(
            rel_path=rel_path,
            category=category,
            raw_text=raw_text,
            is_synthetic_reference=is_synthetic,
        )
        chunks.extend(md_chunks)
        source_manifest.append(
            {
                "source_path": rel_path,
                "category": category,
                "chunk_count": len(md_chunks),
                "is_synthetic_reference": is_synthetic,
                "sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
            }
        )

    for rel_path, category, is_synthetic in APPROVED_CSV_SOURCES:
        full_path = _assert_safe_source_path(rel_path, root)
        if not full_path.exists():
            continue
        csv_chunks = _ingest_reference_csv(rel_path, full_path, category, is_synthetic)
        chunks.extend(csv_chunks)
        source_manifest.append(
            {
                "source_path": rel_path,
                "category": category,
                "chunk_count": len(csv_chunks),
                "is_synthetic_reference": is_synthetic,
                "sha256": hashlib.sha256(full_path.read_bytes()).hexdigest(),
            }
        )

    for rel_path, category, is_synthetic in APPROVED_YAML_SOURCES:
        full_path = _assert_safe_source_path(rel_path, root)
        if not full_path.exists():
            continue
        yaml_chunks = _ingest_yaml_mappings(rel_path, full_path, category, is_synthetic)
        chunks.extend(yaml_chunks)
        source_manifest.append(
            {
                "source_path": rel_path,
                "category": category,
                "chunk_count": len(yaml_chunks),
                "is_synthetic_reference": is_synthetic,
                "sha256": hashlib.sha256(full_path.read_bytes()).hexdigest(),
            }
        )

    return chunks, source_manifest
