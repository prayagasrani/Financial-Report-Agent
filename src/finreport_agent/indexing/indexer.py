"""Build, persist, load and incrementally refresh the knowledge index.

The index has two halves that answer different kinds of questions:
  * text side   — section chunks, dense vectors + BM25 (narrative: "what are the risks?")
  * number side — the FactStore (Pandas) extracted from the statements ("revenue in FY2024?")

On disk (INDEX_DIR): manifest.json, chunks.json, vectors.npy, vector_ids.json,
bm25.json, facts.csv, facts_all.csv, restatements.csv, reports.json.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from finreport_agent.extraction.extractor import extract_all
from finreport_agent.extraction.fact_store import FactStore
from finreport_agent.logging import get_logger
from finreport_agent.models import Chunk, ReportDocument
from finreport_agent.parsing.chunker import chunk_report
from finreport_agent.retrieval.bm25_store import BM25Store
from finreport_agent.retrieval.embeddings import Embedder
from finreport_agent.retrieval.retriever import HybridRetriever
from finreport_agent.retrieval.vector_store import VectorStore

log = get_logger(__name__)


@dataclass
class RefreshReport:
    added: list[str]
    changed: list[str]
    removed: list[str]
    embedded_chunks: int
    reused_chunks: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class ReportIndex:
    embedder: Embedder
    chunks: dict[str, Chunk] = field(default_factory=dict)
    doc_hashes: dict[str, str] = field(default_factory=dict)
    reports: dict[str, dict] = field(default_factory=dict)   # doc_id -> metadata
    facts: FactStore = field(default_factory=FactStore)
    unmapped_labels: list[str] = field(default_factory=list)
    vector_store: VectorStore | None = None
    bm25_store: BM25Store | None = None
    built_at: float = 0.0

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, docs: list[ReportDocument], embedder: Embedder) -> ReportIndex:
        t0 = time.time()
        index = cls(embedder=embedder)
        index._rebuild(docs, reuse={})
        log.info("index_built", reports=len(docs), chunks=len(index.chunks), facts=len(index.facts),
                 seconds=round(time.time() - t0, 2))
        return index

    def _rebuild(self, docs: list[ReportDocument], reuse: dict[str, np.ndarray]) -> tuple[int, int]:
        chunks = [c for d in docs for c in chunk_report(d)]
        vectors: list[np.ndarray | None] = [reuse.get(c.chunk_id) for c in chunks]
        todo = [i for i, v in enumerate(vectors) if v is None]
        if todo:
            fresh = self.embedder.embed([chunks[i].embedding_text for i in todo])
            for row, i in enumerate(todo):
                vectors[i] = fresh[row]
        matrix = np.vstack(vectors) if vectors else np.zeros((0, self.embedder.dim), dtype=np.float32)

        self.chunks = {c.chunk_id: c for c in chunks}
        self.doc_hashes = {d.doc_id: d.content_hash for d in docs}
        self.reports = {d.doc_id: {"company": d.company, "company_name": d.company_name, "fiscal_year": d.fiscal_year,
                                   "title": d.title, "unit": d.unit, "source_path": d.source_path} for d in docs}
        self.vector_store = VectorStore(self.embedder.dim)
        self.vector_store.build([c.chunk_id for c in chunks], matrix)
        self.bm25_store = BM25Store()
        self.bm25_store.build([c.chunk_id for c in chunks], [c.embedding_text for c in chunks])
        extraction = extract_all(docs)
        self.facts = FactStore.from_facts(extraction.facts)
        self.unmapped_labels = extraction.unmapped_labels
        self.built_at = time.time()
        return len(todo), len(chunks) - len(todo)

    def refresh(self, docs: list[ReportDocument]) -> RefreshReport:
        """Re-embed only reports whose content hash changed; numbers are re-extracted (cheap)."""
        new = {d.doc_id: d.content_hash for d in docs}
        added = sorted(d for d in new if d not in self.doc_hashes)
        changed = sorted(d for d in new if d in self.doc_hashes and self.doc_hashes[d] != new[d])
        removed = sorted(d for d in self.doc_hashes if d not in new)
        dirty = set(added) | set(changed)
        pos = {cid: i for i, cid in enumerate(self.vector_store.ids)}
        reuse = {cid: self.vector_store.matrix[i] for cid, i in pos.items()
                 if self.chunks.get(cid) and self.chunks[cid].doc_id not in dirty}
        embedded, reused = self._rebuild(docs, reuse)
        report = RefreshReport(added, changed, removed, embedded, reused)
        log.info("index_refreshed", added=len(added), changed=len(changed), removed=len(removed),
                 embedded=embedded, reused=reused)
        return report

    # ------------------------------------------------------------------ access
    def retriever(self, rrf_k: int = 60, reranker=None) -> HybridRetriever:
        return HybridRetriever(self.embedder, self.vector_store, self.bm25_store, self.chunks, rrf_k, reranker)

    def section(self, doc_id: str, heading: str) -> Chunk | None:
        for c in self.chunks.values():
            if c.doc_id == doc_id and c.heading.lower() == heading.lower():
                return c
        return None

    def company_names(self) -> dict[str, str]:
        return {m["company"]: m["company_name"] for m in self.reports.values()}

    @property
    def stats(self) -> dict:
        return {"reports": len(self.reports), "chunks": len(self.chunks), "facts": len(self.facts),
                "companies": self.facts.companies() if len(self.facts) else [],
                "restatements": len(self.facts.restatements), "unmapped_labels": len(self.unmapped_labels),
                "embedder": self.embedder.name, "built_at": self.built_at}

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        manifest = {"doc_hashes": self.doc_hashes, "embedder": self.embedder.name, "dim": self.embedder.dim,
                    "built_at": self.built_at, "unmapped_labels": self.unmapped_labels}
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (d / "reports.json").write_text(json.dumps(self.reports, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks.values()]), encoding="utf-8")
        self.vector_store.save(d)
        self.bm25_store.save(d)
        self.facts.save(d)

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> ReportIndex:
        d = Path(directory)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("dim") != embedder.dim or manifest.get("embedder") != embedder.name:
            raise ValueError(f"index built with {manifest.get('embedder')}/{manifest.get('dim')}, configured "
                             f"{embedder.name}/{embedder.dim}; re-run `finreport index`")
        index = cls(embedder=embedder)
        index.chunks = {c["chunk_id"]: Chunk.from_dict(c)
                        for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))}
        index.doc_hashes = manifest["doc_hashes"]
        index.unmapped_labels = manifest.get("unmapped_labels", [])
        index.built_at = manifest.get("built_at", 0.0)
        index.reports = json.loads((d / "reports.json").read_text(encoding="utf-8"))
        index.vector_store = VectorStore.load(d, embedder.dim)
        index.bm25_store = BM25Store.load(d)
        index.facts = FactStore.load(d)
        return index

    @staticmethod
    def exists(directory: str | Path) -> bool:
        return (Path(directory) / "manifest.json").exists()
