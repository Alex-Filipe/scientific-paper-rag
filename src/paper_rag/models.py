from dataclasses import asdict, dataclass
from enum import StrEnum


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    """An LLM synthesized the answer and every citation points to a retrieved chunk."""
    EXTRACTIVE = "extractive"
    """No LLM configured: the answer lists the retrieved evidence."""
    FALLBACK = "fallback"
    """The LLM answer had missing or invalid citations, or numbers its cited chunks do not
    contain, so the evidence is shown instead."""
    ABSTAINED = "abstained"
    """No sufficient evidence was found."""


@dataclass(frozen=True, slots=True)
class Citation:
    index: int
    chunk_id: str
    title: str
    source: str
    page: int | None
    excerpt: str
    rank: int
    """Position among the retrieved chunks (after reranking, when the reranker is on)."""
    score: float
    """Reciprocal Rank Fusion score; only meaningful for ordering, not as a probability."""
    cited: bool
    text: str = ""
    """The whole chunk; `excerpt` holds only its beginning, which may miss the cited number."""
    section: str = ""
    """Section heading of the chunk (docling parser); empty when the parser has no sections."""
    search_rank: int | None = None
    """Position in the hybrid search before reranking; None when the reranker is off."""
    rerank_score: float | None = None
    """Cross-encoder score (a logit: higher is more relevant); None when the reranker is off."""


@dataclass(frozen=True, slots=True)
class Step:
    node: str
    detail: str


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    """One indexed document, as listed by `GET /documents`."""

    document_id: str
    title: str
    source: str
    chunks: int
    pages: int | None
    """Number of pages (highest page of older indexes, before `page_count`); None for text."""


@dataclass(frozen=True, slots=True)
class ServiceConfig:
    """Read-only view of the service settings, as returned by `GET /config`."""

    generation_backend: str
    model: str | None
    """Generation model; None in extractive mode."""
    grader_model: str | None
    """Model of the grade and rewrite nodes; None when they reuse the generation model."""
    embedding_backend: str
    retrieval_mode: str
    top_k: int
    grade_documents: bool
    max_rewrites: int
    validate_numbers: bool
    pdf_parser: str = "pypdf"
    index_references: bool = False
    rerank_model: str | None = None
    """Cross-encoder of the rerank node; None when reranking is off."""
    candidate_k: int = 20
    """Candidates per ranker in the hybrid search; the reranker reorders this many fused ones."""
    papers_dir: str | None = None
    """Folder that `POST /documents/sync` mirrors into the index; None when not configured."""
    conversations: bool = False
    """The API keeps conversations (`RAG_CONVERSATIONS_DB`) and accepts `conversation_id`."""
    contextualize: bool = False
    """Follow-up questions are rewritten with the conversation before the search (needs an LLM)."""
    chunk_header: bool = False
    """The search reads each chunk with its paper and section first (`RAG_CHUNK_HEADER`)."""


@dataclass(frozen=True, slots=True)
class SyncFailure:
    source: str
    error: str


@dataclass(frozen=True, slots=True)
class SyncReport:
    """Result of mirroring a folder into the index (`paper-rag ingest <folder>`, `/documents/sync`).

    Sources are paths relative to the folder. `unchanged` files had the same content and
    ingestion settings as their indexed version, so they were not parsed again.
    """

    folder: str
    added: tuple[str, ...] = ()
    updated: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    failed: tuple[SyncFailure, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    question: str
    """As the user typed it (a follow-up stays short; the rewrite is in the answer's steps)."""
    answer: dict[str, object]
    """The answer as `POST /questions` returns it (`Answer.to_dict`)."""
    draft: str = ""
    """The model's draft before validation, so a fallback can show what was discarded."""


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    """One line of `GET /conversations`."""

    id: str
    title: str
    """The first question, shortened."""
    turns: int
    updated_at: str
    """ISO 8601 time (UTC) of the last answer."""


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    title: str
    updated_at: str
    turns: tuple[ConversationTurn, ...]

    def summary(self) -> ConversationSummary:
        return ConversationSummary(self.id, self.title, len(self.turns), self.updated_at)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    status: AnswerStatus
    citations: tuple[Citation, ...]
    steps: tuple[Step, ...]
    search_query: str

    def to_dict(self) -> dict[str, object]:
        return {
            "answer": self.text,
            "status": self.status.value,
            "search_query": self.search_query,
            "citations": [asdict(citation) for citation in self.citations],
            "steps": [asdict(step) for step in self.steps],
        }
