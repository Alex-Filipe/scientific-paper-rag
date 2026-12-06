import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite

from paper_rag.conversations import ConversationStore, thread_config
from paper_rag.documents import (
    PdfParser,
    load_file,
    make_document_id,
    make_splitter,
    paper_files,
    split_into_chunks,
)
from paper_rag.embeddings import create_embeddings
from paper_rag.generation import GenerationBackend, create_chat_model, create_grader_model
from paper_rag.graph import RagNodes, RagState, answer_from_state, build_graph
from paper_rag.models import (
    Answer,
    Conversation,
    ConversationSummary,
    DocumentInfo,
    ServiceConfig,
    SyncFailure,
    SyncReport,
)
from paper_rag.rerank import CrossEncoderReranker, Reranker
from paper_rag.retrieval import HybridSearch, RetrievalMode
from paper_rag.settings import Settings
from paper_rag.vectorstore import ChunkIndex

FOLDER_KEY = "folder"
"""Chunk metadata: resolved folder a document was synced from (absent for uploads)."""
FINGERPRINT_KEY = "fingerprint"
"""Chunk metadata: file content and ingestion settings when the document was synced."""


@dataclass(frozen=True, slots=True)
class Trace:
    """One graph run with everything the evaluation needs to look inside it."""

    answer: Answer
    contexts: tuple[Document, ...]
    """Final contexts; citation numbers in the answer refer to these."""
    updates: tuple[tuple[str, dict[str, Any]], ...]
    """State update of each node, in execution order (e.g. contexts before and after grade)."""


@dataclass(slots=True)
class RagService:
    """Entry point shared by the CLI, the HTTP API and the evaluation runner."""

    search: HybridSearch
    splitter: RecursiveCharacterTextSplitter
    graph: CompiledStateGraph[RagState, None, RagState, RagState]
    default_top_k: int = 4
    settings: Settings = field(default_factory=Settings)
    """Settings the service was built from; only used to describe it (`config`)."""
    reranker: Reranker | None = None
    """Same reranker as the graph's rerank node, so `retrieve` returns what the graph sees."""
    conversations: ConversationStore | None = None
    """Checkpointer of the conversations; None answers every question on its own."""
    _threaded: CompiledStateGraph[RagState, None, RagState, RagState] | None = field(
        default=None, init=False, repr=False
    )
    """`graph` compiled again with the checkpointer (see `_conversation_graph`)."""
    _threaded_from: object = field(default=None, init=False, repr=False)

    def ingest_text(self, title: str, text: str, source: str) -> int:
        return self._ingest([Document(page_content=text)], title=title, source=source)

    def ingest_file(self, path: Path, title: str | None = None, source: str | None = None) -> int:
        """Ingest a file; `source` (default: absolute path) and title identify the document,
        so ingesting the same source again replaces it instead of duplicating it."""
        return self._ingest(
            load_file(path, self.settings.pdf_parser),
            title=title or path.stem,
            source=source or str(path.resolve()),
        )

    def sync_folder(self, folder: Path) -> SyncReport:
        """Mirror a folder into the index.

        New or changed files are ingested, unchanged ones are skipped (same fingerprint, so a
        Docling conversion is not redone) and documents synced from this folder whose file is
        gone are removed. Uploads and single files ingested by path are never removed. A file's
        source is its path relative to the folder, the same as an upload of that file name, so
        syncing replaces such an upload instead of duplicating it. One unreadable file is
        reported in `failed` and does not stop the others.
        """
        root = folder.expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Papers folder not found: {folder}")
        indexed = self._indexed_sources()
        files = paper_files(root)
        added: list[str] = []
        updated: list[str] = []
        unchanged: list[str] = []
        failed: list[SyncFailure] = []
        for path in files:
            source = path.relative_to(root).as_posix()
            current = indexed.get(source)
            try:
                fingerprint = self._fingerprint(path)
                if (
                    current is not None
                    and current.get(FINGERPRINT_KEY) == fingerprint
                    and current.get(FOLDER_KEY) == str(root)
                ):
                    unchanged.append(source)
                    continue
                self._ingest(
                    load_file(path, self.settings.pdf_parser),
                    title=path.stem,
                    source=source,
                    extra={FOLDER_KEY: str(root), FINGERPRINT_KEY: fingerprint},
                )
            except Exception as error:  # one unreadable file must not stop the sync
                failed.append(SyncFailure(source, str(error) or type(error).__name__))
                continue
            (updated if current is not None else added).append(source)
            stale = [current] if current is not None else []
            # The same file ingested earlier by its absolute path (`paper-rag ingest file.pdf`).
            stale += [legacy] if (legacy := indexed.get(str(path.resolve()))) is not None else []
            new_id = make_document_id(source, path.stem)
            for old in stale:
                if old["document_id"] != new_id:
                    self.search.index.delete_document(str(old["document_id"]))
        present = {path.relative_to(root).as_posix() for path in files}
        removed: list[str] = []
        for source, metadata in sorted(indexed.items()):
            if metadata.get(FOLDER_KEY) == str(root) and source not in present:
                self.search.index.delete_document(str(metadata["document_id"]))
                removed.append(source)
        return SyncReport(
            folder=str(root),
            added=tuple(added),
            updated=tuple(updated),
            unchanged=tuple(unchanged),
            removed=tuple(removed),
            failed=tuple(failed),
        )

    def retrieve(self, question: str, top_k: int) -> list[Document]:
        """The chunks the graph would hand to `grade`/`generate` (before any rewrite)."""
        if self.reranker is None:
            return self.search.search(question, top_k)
        candidates = self.search.search(question, max(self.search.candidate_k, top_k))
        return self.reranker.rerank(question, candidates, top_k)

    def documents(self) -> list[DocumentInfo]:
        """Indexed documents with their chunk and page counts, sorted by title."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for metadata in self.search.index.all_metadata():
            grouped.setdefault(str(metadata.get("document_id", "")), []).append(metadata)
        documents = []
        for document_id, chunks in grouped.items():
            pages = [
                page
                for chunk in chunks
                if isinstance(page := chunk.get("page_count", chunk.get("page")), int)
            ]
            documents.append(
                DocumentInfo(
                    document_id=document_id,
                    title=str(chunks[0].get("document_title", "")),
                    source=str(chunks[0].get("source", "")),
                    chunks=len(chunks),
                    pages=max(pages) if pages else None,
                )
            )
        return sorted(documents, key=lambda document: (document.title.casefold(), document.source))

    def config(self) -> ServiceConfig:
        settings = self.settings
        backend = settings.generation_backend
        model = {"ollama": settings.ollama_model, "openai": settings.openai_model}.get(backend)
        return ServiceConfig(
            generation_backend=backend,
            model=model,
            grader_model=(settings.grader_model.strip() or None) if model else None,
            embedding_backend=settings.embedding_backend,
            chunk_header=settings.chunk_header,
            retrieval_mode=settings.retrieval_mode,
            top_k=self.default_top_k,
            grade_documents=settings.grade_documents,
            max_rewrites=settings.max_rewrites,
            validate_numbers=settings.validate_numbers,
            pdf_parser=settings.pdf_parser,
            index_references=settings.index_references,
            rerank_model=self.reranker.model_name if self.reranker else None,
            candidate_k=self.search.candidate_k,
            papers_dir=str(settings.papers_dir) if settings.papers_dir else None,
            conversations=self.conversations is not None,
            contextualize=bool(model) and settings.contextualize,
        )

    def conversation_list(self, limit: int = 20) -> tuple[list[ConversationSummary], int]:
        """The `limit` most recent conversations and how many there are in all."""
        store = self._store()
        return store.summaries(limit), store.count()

    def conversation(self, conversation_id: str) -> Conversation | None:
        return self._store().get(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        """Forget a conversation; False when there is none with this id."""
        return self._store().delete(conversation_id)

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        *,
        grade_documents: bool | None = None,
        validate_numbers: bool | None = None,
        conversation_id: str | None = None,
    ) -> Answer:
        """Answer a question; `grade_documents`/`validate_numbers` override the settings.

        With `conversation_id` the question joins that conversation (created on first use):
        a follow-up is read in the light of the earlier ones, and the answer is kept.
        """
        state = self._initial_state(question, top_k, grade_documents, validate_numbers)
        graph, config = self._runner(conversation_id)
        final_state = graph.invoke(state, config, durability=_durability(conversation_id))
        self._settle(conversation_id)
        return answer_from_state(final_state)

    def trace(
        self,
        question: str,
        top_k: int | None = None,
        *,
        callbacks: Sequence[BaseCallbackHandler] = (),
    ) -> Trace:
        """Run the graph like `ask`, keeping each node's update; callbacks see every LLM call."""
        config: RunnableConfig = {"callbacks": list(callbacks)}
        updates: list[tuple[str, dict[str, Any]]] = []
        final_state: dict[str, Any] = {}
        for mode, chunk in self.graph.stream(
            self._initial_state(question, top_k),
            config,
            stream_mode=["updates", "values"],
        ):
            if mode == "updates":
                node_updates = cast(dict[str, dict[str, Any] | None], chunk)
                updates.extend((node, dict(update or {})) for node, update in node_updates.items())
            else:
                final_state = cast(dict[str, Any], chunk)
        return Trace(
            answer=answer_from_state(final_state),
            contexts=tuple(final_state.get("contexts", [])),
            updates=tuple(updates),
        )

    def stream(
        self,
        question: str,
        top_k: int | None = None,
        *,
        grade_documents: bool | None = None,
        validate_numbers: bool | None = None,
        conversation_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Validate eagerly, then yield `step`, `token` and a final `answer` event."""
        state = self._initial_state(question, top_k, grade_documents, validate_numbers)
        graph, config = self._runner(conversation_id)
        return self._stream(graph, config, state, conversation_id)

    def _stream(
        self,
        graph: CompiledStateGraph[RagState, None, RagState, RagState],
        config: RunnableConfig,
        initial_state: RagState,
        conversation_id: str | None,
    ) -> Iterator[dict[str, Any]]:
        final_state: dict[str, Any] = {}
        for mode, chunk in graph.stream(
            initial_state,
            config,
            stream_mode=["updates", "messages", "values"],
            durability=_durability(conversation_id),
        ):
            if mode == "updates":
                updates = cast(dict[str, dict[str, Any] | None], chunk)
                for update in updates.values():
                    for step in (update or {}).get("steps", []):
                        yield {"event": "step", "data": asdict(step)}
            elif mode == "messages":
                message, metadata = cast(tuple[BaseMessage, dict[str, Any]], chunk)
                if metadata.get("langgraph_node") == "generate" and message.text:
                    yield {"event": "token", "data": {"text": message.text}}
            elif mode == "values":
                final_state = cast(dict[str, Any], chunk)
        self._settle(conversation_id)
        yield {"event": "answer", "data": answer_from_state(final_state).to_dict()}

    def _runner(
        self, conversation_id: str | None
    ) -> tuple[CompiledStateGraph[RagState, None, RagState, RagState], RunnableConfig]:
        if conversation_id is None:
            return self.graph, {}
        if not conversation_id.strip():
            raise ValueError("conversation_id cannot be empty")
        return self._conversation_graph(), thread_config(conversation_id)

    def _conversation_graph(self) -> CompiledStateGraph[RagState, None, RagState, RagState]:
        """`graph` with the checkpointer: same nodes, state kept per conversation.

        Compiled from `graph.builder` rather than kept apart, so replacing `graph` (as the tests
        do with a scripted LLM) changes both; it is compiled again only when `graph` changes.
        """
        store = self._store()
        if self._threaded is None or self._threaded_from is not self.graph:
            self._threaded = self.graph.builder.compile(checkpointer=store.saver)
            self._threaded_from = self.graph
        return self._threaded

    def _settle(self, conversation_id: str | None) -> None:
        if conversation_id is not None:
            self._store().keep_latest(conversation_id)

    def _store(self) -> ConversationStore:
        if self.conversations is None:
            raise ValueError("Conversations are off: set RAG_CONVERSATIONS_DB to keep them")
        return self.conversations

    def _ingest(
        self,
        pages: list[Document],
        *,
        title: str,
        source: str,
        extra: Mapping[str, str] | None = None,
    ) -> int:
        chunks = split_into_chunks(
            pages,
            title=title,
            source=source,
            splitter=self.splitter,
            skip_references=not self.settings.index_references,
            header=self.settings.chunk_header,
        )
        for chunk in chunks:
            chunk.metadata.update(extra or {})
        self.search.index.replace_document(str(chunks[0].metadata["document_id"]), chunks)
        return len(chunks)

    def _indexed_sources(self) -> dict[str, dict[str, Any]]:
        """First chunk's metadata of each indexed document, by source."""
        indexed: dict[str, dict[str, Any]] = {}
        for metadata in self.search.index.all_metadata():
            indexed.setdefault(str(metadata.get("source", "")), metadata)
        return indexed

    def _fingerprint(self, path: Path) -> str:
        """File content plus the settings that shape its chunks; equal means nothing to redo."""
        settings = self.settings
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return (
            f"{digest}:{settings.pdf_parser}:{settings.chunk_size}/{settings.chunk_overlap}"
            f":references={settings.index_references}:header={settings.chunk_header}"
        )

    def _initial_state(
        self,
        question: str,
        top_k: int | None,
        grade_documents: bool | None = None,
        validate_numbers: bool | None = None,
    ) -> RagState:
        if not question.strip():
            raise ValueError("Question cannot be empty")
        limit = top_k or self.default_top_k
        if limit <= 0:
            raise ValueError("top_k must be positive")
        # Every per-question key is set, even to its empty value: in a conversation the
        # checkpointer brings back the previous question's state, and only `messages` (the
        # history) must carry over. `Overwrite` bypasses the reducer that appends steps.
        state = {
            "question": question,
            "asked": question,
            "top_k": limit,
            "search_query": question.strip(),
            "rewrites": 0,
            "contexts": [],
            "draft": "",
            "answer": "",
            "status": None,
            "cited": [],
            "steps": Overwrite([]),
            "grade_documents": grade_documents,
            "validate_numbers": validate_numbers,
        }
        return cast(RagState, state)


def _durability(conversation_id: str | None) -> Literal["exit"] | None:
    """Save a conversation once per question, when the graph ends, not after every node.

    None outside a conversation: there is no checkpointer, and LangGraph warns about the option.
    """
    return "exit" if conversation_id is not None else None


def build_service(settings: Settings | None = None) -> RagService:
    resolved = settings or Settings.from_environment()
    PdfParser(resolved.pdf_parser)  # fail at startup, not at the first upload
    configured = create_embeddings(
        backend=resolved.embedding_backend,
        model_name=resolved.embedding_model,
        cache_dir=resolved.model_cache_dir,
        ollama_base_url=resolved.ollama_base_url,
    )
    index = ChunkIndex(resolved.chroma_dir, configured.embeddings, configured.embedding_space)
    search = HybridSearch(
        index=index,
        mode=RetrievalMode(resolved.retrieval_mode),
        candidate_k=resolved.candidate_k,
    )
    reranker = (
        CrossEncoderReranker(resolved.rerank_model, resolved.model_cache_dir)
        if resolved.rerank
        else None
    )
    conversations = (
        ConversationStore(resolved.conversations_db) if resolved.conversations_db else None
    )
    nodes = RagNodes(
        search=search,
        llm=create_chat_model(resolved),
        backend=GenerationBackend(resolved.generation_backend),
        grade_documents=resolved.grade_documents,
        max_rewrites=resolved.max_rewrites,
        grader=create_grader_model(resolved),
        validate_numbers=resolved.validate_numbers,
        reranker=reranker,
        contextualize_questions=resolved.contextualize,
    )
    return RagService(
        search=search,
        splitter=make_splitter(resolved.chunk_size, resolved.chunk_overlap),
        graph=build_graph(nodes),
        default_top_k=resolved.top_k,
        settings=resolved,
        reranker=reranker,
        conversations=conversations,
    )
