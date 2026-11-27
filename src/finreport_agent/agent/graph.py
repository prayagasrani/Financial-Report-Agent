"""LangGraph financial Q&A agent.

    parse -> gather -> verify --(LLM answer failed checks?)--> fallback -> memorize -> END
                             \\------------------------------------------> memorize

- parse:    companies / years / metrics / intent (+ follow-up resolution from memory)
- gather:   LLM tool loop, or the deterministic OfflineComposer
- verify:   citation check + number check against tool evidence
- fallback: replace an LLM answer that cites unknown sources or invents numbers with the
            deterministic, verified-by-construction answer (and say so)
- memorize: store the Q&A for follow-ups and quality stats
"""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from finreport_agent.agent.composer import OfflineComposer
from finreport_agent.agent.prompts import AGENT_SYSTEM, USER_TEMPLATE
from finreport_agent.agent.query_parser import ParsedQuery, QueryParser
from finreport_agent.agent.tools import ToolExecutor, tools_for_intent
from finreport_agent.agent.verification import extract_citations, verify_citations, verify_numbers
from finreport_agent.logging import get_logger

log = get_logger(__name__)


class AgentState(TypedDict, total=False):
    question: str
    user_id: str
    parsed: dict
    answer: str
    payloads: list
    refs: list[str]
    evidence: list[dict]
    citations: list[dict]
    citation_check: dict
    number_check: dict
    mode: str
    fell_back: bool
    latency_s: float
    _t0: float


class FinancialAgent:
    def __init__(self, executor: ToolExecutor, parser: QueryParser, llm=None, memory=None,
                 number_tolerance: float = 0.005):
        self.executor = executor
        self.parser = parser
        self.llm = llm
        self.memory = memory
        self.tol = number_tolerance
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("parse", self._parse)
        g.add_node("gather", self._gather)
        g.add_node("verify", self._verify)
        g.add_node("fallback", self._fallback)
        g.add_node("memorize", self._memorize)
        g.set_entry_point("parse")
        g.add_edge("parse", "gather")
        g.add_edge("gather", "verify")
        g.add_conditional_edges("verify", self._needs_fallback, {"fallback": "fallback", "memorize": "memorize"})
        g.add_edge("fallback", "verify")
        g.add_edge("memorize", END)
        return g.compile()

    def ask(self, question: str, user_id: str = "default") -> dict[str, Any]:
        final = self.graph.invoke({"question": question, "user_id": user_id, "_t0": time.time()})
        return {
            "answer": final.get("answer", ""),
            "parsed": final.get("parsed", {}),
            "citations": final.get("citations", []),
            "citation_check": final.get("citation_check", {}),
            "number_check": final.get("number_check", {}),
            "evidence": final.get("evidence", []),
            "mode": final.get("mode", "offline"),
            "fell_back": final.get("fell_back", False),
            "latency_s": final.get("latency_s", 0.0),
        }

    # ------------------------------------------------------------------ nodes
    def _parse(self, state: AgentState) -> AgentState:
        last = self.memory.last_companies(state["user_id"]) if self.memory else []
        pq = self.parser.parse(state["question"], last_companies=last)
        log.info("question_parsed", intent=pq.intent, companies=pq.companies, years=pq.years, metrics=pq.metrics)
        return {"parsed": pq.as_dict()}

    def _gather(self, state: AgentState) -> AgentState:
        pq = ParsedQuery(**state["parsed"])
        if self.llm is not None:
            try:
                return self._gather_llm(state, pq)
            except Exception as exc:  # noqa: BLE001 - degrade to deterministic answer
                log.warning("llm_failed_using_offline", error=str(exc))
        return self._offline(pq, mode="offline")

    def _offline(self, pq: ParsedQuery, mode: str) -> AgentState:
        composer = OfflineComposer(self.executor)
        answer = composer.compose(pq)
        evidence = [{"tool": "offline", "refs": composer.refs}]
        return {"answer": answer, "payloads": composer.payloads, "refs": composer.refs, "evidence": evidence,
                "mode": mode}

    def _gather_llm(self, state: AgentState, pq: ParsedQuery) -> AgentState:
        names = self.executor.analytics.index.company_names()
        recent = self.memory.recent(state["user_id"], 3) if self.memory else []
        memory_block = ("Recent questions from this user: " + " | ".join(r["question"] for r in recent)) if recent else ""
        user = USER_TEMPLATE.format(question=pq.question, companies=pq.companies, years=pq.years, metrics=pq.metrics,
                                    intent=pq.intent, available=", ".join(f"{t} ({n})" for t, n in names.items()),
                                    memory_block=memory_block)
        payloads: list = []

        def execute(name, args):
            out = self.executor.execute(name, args)
            if not out.is_error:
                payloads.append(out.payload)
            return out

        answer, evidence = self.llm.run_tools(AGENT_SYSTEM, user, tools_for_intent(pq.intent), execute)
        refs = [r for ev in evidence for r in ev.get("refs", [])]
        return {"answer": answer, "payloads": payloads, "refs": refs, "evidence": evidence, "mode": "llm"}

    def _verify(self, state: AgentState) -> AgentState:
        cites = extract_citations(state["answer"])
        c_check = verify_citations(cites, state.get("refs", []))
        n_check = verify_numbers(state["answer"], state.get("payloads", []), self.tol)
        return {"citations": [{"ref": c.ref, "kind": c.kind} for c in cites], "citation_check": c_check,
                "number_check": n_check}

    def _needs_fallback(self, state: AgentState) -> str:
        if state.get("mode") != "llm" or state.get("fell_back"):
            return "memorize"
        bad = state["citation_check"]["unsupported"] or state["number_check"]["unsupported"] \
            or not state["answer"].strip()
        return "fallback" if bad else "memorize"

    def _fallback(self, state: AgentState) -> AgentState:
        log.warning("llm_answer_failed_verification", unsupported_numbers=state["number_check"]["unsupported"],
                    unsupported_citations=state["citation_check"]["unsupported"])
        out = self._offline(ParsedQuery(**state["parsed"]), mode="llm+fallback")
        out["answer"] = ("> The model's draft contained figures or sources that could not be verified, so this "
                         "answer was rebuilt directly from the extracted statements.\n\n" + out["answer"])
        out["fell_back"] = True
        return out

    def _memorize(self, state: AgentState) -> AgentState:
        p = state["parsed"]
        if self.memory is not None:
            self.memory.record(user_id=state["user_id"], question=state["question"], answer=state["answer"],
                               intent=p["intent"], companies=p["companies"], metrics=p["metrics"], years=p["years"],
                               citation_support=state["citation_check"]["support_rate"],
                               number_support=state["number_check"]["support_rate"])
        return {"latency_s": round(time.time() - state.get("_t0", time.time()), 3)}
