"""Does the search find the right chunk for a follow-up question ("e o top-1?")?

Each case has an earlier exchange, the follow-up as a user types it and the quote the search must
bring back. Four ways to build the search query are compared on the same index:

- `raw`: the follow-up as typed (what the graph did before the conversation memory);
- `concat`: the previous question followed by the follow-up (no LLM);
- `rewrite`: the `contextualize` node's rewrite (one LLM call);
- `standalone`: a hand-written standalone question (the ceiling).

`switch` cases change subject and already stand alone: there the rewrite must not hurt.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from paper_rag.evaluation.dataset import (
    _as_list,
    _as_mapping,
    _parse_evidence,
    _parse_paper_document,
    _required_string,
)
from paper_rag.evaluation.metrics import contains_evidence
from paper_rag.evaluation.models import Evidence, PaperDocument
from paper_rag.evaluation.runner import resolve_paper
from paper_rag.graph import HISTORY_TURNS, contextualize_question
from paper_rag.service import RagService

STRATEGIES = ("raw", "concat", "rewrite", "standalone")
KINDS = ("followup", "switch")


@dataclass(frozen=True, slots=True)
class FollowupCase:
    id: str
    kind: str
    history: tuple[tuple[str, str], ...]
    """Earlier (question, answer) pairs, oldest first."""
    question: str
    standalone: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True, slots=True)
class FollowupDataset:
    name: str
    documents: tuple[PaperDocument, ...]
    cases: tuple[FollowupCase, ...]


@dataclass(frozen=True, slots=True)
class FollowupRecord:
    case_id: str
    kind: str
    strategy: str
    query: str
    gold_rank: int | None
    """1-based position of the first chunk with an evidence quote; None if not in the top-k."""
    latency_s: float
    """Time to build the query (the LLM call of `rewrite`); the search is the same for all."""

    @property
    def hit(self) -> bool:
        return self.gold_rank is not None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_followup_dataset(path: Path) -> FollowupDataset:
    root = _as_mapping(json.loads(path.read_text(encoding="utf-8")), "dataset")
    documents = tuple(
        _parse_paper_document(item) for item in _as_list(root.get("documents"), "documents")
    )
    cases = tuple(_parse_case(item) for item in _as_list(root.get("cases"), "cases"))
    if not documents or not cases:
        raise ValueError("Follow-up dataset must contain documents and cases")
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Follow-up dataset has duplicated case ids")
    name = root.get("name")
    return FollowupDataset(
        name=name if isinstance(name, str) and name.strip() else path.stem,
        documents=documents,
        cases=cases,
    )


def _parse_case(value: object) -> FollowupCase:
    item = _as_mapping(value, "case")
    kind = _required_string(item, "kind")
    if kind not in KINDS:
        raise ValueError(f"case kind must be one of {', '.join(KINDS)}")
    history = []
    for pair in _as_list(item.get("history"), "history"):
        entries = _as_list(pair, "history entry")
        if len(entries) != 2 or not all(isinstance(text, str) and text.strip() for text in entries):
            raise ValueError("history entries must be [question, answer] strings")
        history.append((str(entries[0]), str(entries[1])))
    if not history:
        raise ValueError("a follow-up case needs at least one earlier exchange")
    evidence = tuple(_parse_evidence(entry) for entry in _as_list(item.get("evidence"), "evidence"))
    if not evidence:
        raise ValueError("a follow-up case needs evidence")
    return FollowupCase(
        id=_required_string(item, "id"),
        kind=kind,
        history=tuple(history),
        question=_required_string(item, "question"),
        standalone=_required_string(item, "standalone"),
        evidence=evidence,
    )


def gold_rank(contexts: Sequence[Document], evidence: Sequence[Evidence]) -> int | None:
    for rank, chunk in enumerate(contexts, start=1):
        page = chunk.metadata.get("page")
        if any(
            contains_evidence(chunk.page_content, page if isinstance(page, int) else None, quote)
            for quote in evidence
        ):
            return rank
    return None


@dataclass(slots=True)
class FollowupEvaluator:
    service: RagService
    model: BaseChatModel | None
    """Model of the `contextualize` node; None leaves out the `rewrite` strategy."""
    top_k: int = 4

    def ingest(self, dataset: FollowupDataset, papers_dir: Path) -> None:
        for document in dataset.documents:
            if document.text is not None:
                self.service.ingest_text(document.title, document.text, document.source)
            else:
                self.service.ingest_file(
                    resolve_paper(document, papers_dir),
                    title=document.title,
                    source=document.source,
                )
        chunks = self.service.search.index.all_chunks()
        missing = [case.id for case in dataset.cases if gold_rank(chunks, case.evidence) is None]
        if missing:
            raise ValueError(f"Evidence not found in the ingested text: {', '.join(missing)}")

    def strategies(self) -> tuple[str, ...]:
        if self.model is None:
            return tuple(strategy for strategy in STRATEGIES if strategy != "rewrite")
        return STRATEGIES

    def run(
        self,
        dataset: FollowupDataset,
        on_record: Callable[[FollowupRecord], None] | None = None,
    ) -> list[FollowupRecord]:
        records = []
        for case in dataset.cases:
            for strategy in self.strategies():
                started = perf_counter()
                query = self.query(strategy, case)
                latency = perf_counter() - started
                contexts = self.service.retrieve(query, self.top_k)
                record = FollowupRecord(
                    case_id=case.id,
                    kind=case.kind,
                    strategy=strategy,
                    query=query,
                    gold_rank=gold_rank(contexts, case.evidence),
                    latency_s=latency,
                )
                records.append(record)
                if on_record is not None:
                    on_record(record)
        return records

    def query(self, strategy: str, case: FollowupCase) -> str:
        if strategy == "raw":
            return case.question
        if strategy == "concat":
            return f"{case.history[-1][0]} {case.question}"
        if strategy == "standalone":
            return case.standalone
        assert self.model is not None
        history = case.history[-HISTORY_TURNS:]
        return contextualize_question(self.model, history, case.question) or case.question


def format_followup_report(records: Sequence[FollowupRecord], top_k: int) -> str:
    """Hits in the top-k per strategy, for follow-ups and subject switches, and query cost."""
    lines = [
        f"Gold chunk in the top-{top_k}",
        "",
        "| Strategy | Follow-ups | Switches | Query time (mean) |",
        "|---|---|---|---|",
    ]
    for strategy in STRATEGIES:
        rows = [record for record in records if record.strategy == strategy]
        if not rows:
            continue
        cells = []
        for kind in KINDS:
            group = [record for record in rows if record.kind == kind]
            cells.append(f"{sum(record.hit for record in group)}/{len(group)}")
        mean = sum(record.latency_s for record in rows) / len(rows)
        lines.append(f"| {strategy} | {cells[0]} | {cells[1]} | {mean:.2f} s |")
    return "\n".join(lines)
