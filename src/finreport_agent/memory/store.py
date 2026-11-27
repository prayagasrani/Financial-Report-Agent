"""User memory: conversation history (for follow-ups like "what about its debt?") and watchlists."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from finreport_agent.memory.models import Base, Interaction, WatchItem


def _engine(url: str):
    if url.startswith("sqlite"):
        if url in ("sqlite://", "sqlite:///:memory:"):
            return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Path(url.split("sqlite:///", 1)[-1]).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True)


class MemoryStore:
    def __init__(self, database_url: str = "sqlite://"):
        self.engine = _engine(database_url)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def record(self, *, user_id: str, question: str, answer: str, intent: str, companies: list[str],
               metrics: list[str], years: list[int], citation_support: float, number_support: float) -> int:
        with self._session() as s:
            row = Interaction(user_id=user_id, question=question, answer=answer, intent=intent,
                              companies=companies, metrics=metrics, years=years,
                              citation_support=citation_support, number_support=number_support)
            s.add(row)
            s.commit()
            return row.id

    def recent(self, user_id: str, limit: int = 5) -> list[dict]:
        with self._session() as s:
            rows = s.scalars(select(Interaction).where(Interaction.user_id == user_id)
                             .order_by(Interaction.id.desc()).limit(limit)).all()
            return [{"id": r.id, "question": r.question, "intent": r.intent, "companies": r.companies,
                     "metrics": r.metrics, "years": r.years, "number_support": r.number_support,
                     "created_at": r.created_at.isoformat()} for r in rows]

    def last_companies(self, user_id: str) -> list[str]:
        for r in self.recent(user_id, limit=5):
            if r["companies"]:
                return r["companies"]
        return []

    def watch(self, user_id: str, company: str) -> None:
        with self._session() as s:
            exists = s.scalar(select(WatchItem).where(WatchItem.user_id == user_id, WatchItem.company == company))
            if not exists:
                s.add(WatchItem(user_id=user_id, company=company))
                s.commit()

    def unwatch(self, user_id: str, company: str) -> None:
        with self._session() as s:
            row = s.scalar(select(WatchItem).where(WatchItem.user_id == user_id, WatchItem.company == company))
            if row:
                s.delete(row)
                s.commit()

    def watchlist(self, user_id: str) -> list[str]:
        with self._session() as s:
            return [w.company for w in s.scalars(select(WatchItem).where(WatchItem.user_id == user_id)).all()]

    def stats(self) -> dict:
        with self._session() as s:
            rows = s.scalars(select(Interaction)).all()
        n = len(rows)
        return {"questions": n,
                "avg_number_support": round(sum(r.number_support for r in rows) / n, 3) if n else None,
                "avg_citation_support": round(sum(r.citation_support for r in rows) / n, 3) if n else None}
