import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Response, UploadFile
from fastapi import Path as PathParameter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from paper_rag.documents import SUPPORTED_SUFFIXES
from paper_rag.models import SyncReport
from paper_rag.service import RagService, build_service

# Uvicorn sets up only its own loggers; "uvicorn.error" is its general log, not just errors.
logger = logging.getLogger("uvicorn.error")
CONVERSATION_ID = r"^[A-Za-z0-9_-]{1,64}$"
"""Conversation ids are chosen by the client (the screen uses a UUID) and are the thread ids."""
ConversationId = Annotated[str, PathParameter(pattern=CONVERSATION_ID)]


class DocumentRequest(BaseModel):
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = "api"


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0, le=20)
    grade_documents: bool | None = None
    """Override `RAG_GRADE_DOCUMENTS` for this question (needs an LLM)."""
    validate_numbers: bool | None = None
    """Override `RAG_VALIDATE_NUMBERS` for this question."""
    conversation_id: str | None = Field(default=None, pattern=CONVERSATION_ID)
    """Join this conversation (created on first use); omitted, the question stands alone."""

    def options(self) -> dict[str, Any]:
        return {
            "grade_documents": self.grade_documents,
            "validate_numbers": self.validate_numbers,
            "conversation_id": self.conversation_id,
        }


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def sync_papers_folder(rag: RagService) -> SyncReport | None:
    """Mirror `RAG_PAPERS_DIR` into the index, creating the folder if it does not exist yet.

    Run when the API starts, so a paper dropped in the folder is indexed on the next start.
    Unchanged files are skipped by their fingerprint (a restart takes seconds), but every new or
    changed PDF is parsed before the API accepts requests (~10 s each with Docling).
    """
    folder = rag.settings.papers_dir
    if folder is None:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    report = rag.sync_folder(folder)
    logger.info(
        "Papers folder %s: %d added, %d updated, %d unchanged, %d removed, %d failed",
        folder,
        len(report.added),
        len(report.updated),
        len(report.unchanged),
        len(report.removed),
        len(report.failed),
    )
    for failure in report.failed:
        logger.warning("Could not read %s: %s", failure.source, failure.error)
    return report


def create_app(service: RagService | None = None) -> FastAPI:
    rag = service or build_service()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Here and not in `create_app`: `app` below is built on import, and tests build many apps.
        await run_in_threadpool(sync_papers_folder, rag)
        yield

    application = FastAPI(title="Scientific Paper RAG", version="0.2.0", lifespan=lifespan)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/config")
    def describe_config() -> dict[str, object]:
        return asdict(rag.config())

    @application.get("/documents")
    def list_documents() -> list[dict[str, object]]:
        return [asdict(document) for document in rag.documents()]

    @application.post("/documents", status_code=201)
    def ingest_document(request: DocumentRequest) -> dict[str, int]:
        try:
            count = rag.ingest_text(title=request.title, text=request.text, source=request.source)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"chunks_created": count}

    @application.post("/documents/upload", status_code=201)
    def upload_document(file: UploadFile) -> dict[str, object]:
        filename = Path(file.filename or "").name
        if Path(filename).suffix.casefold() not in SUPPORTED_SUFFIXES:
            raise HTTPException(status_code=400, detail="Send a .pdf, .txt or .md file")
        with TemporaryDirectory(prefix="paper-rag-upload-") as directory:
            path = Path(directory) / filename
            path.write_bytes(file.file.read())
            try:
                # The temporary path changes on every upload; the file name is the stable source,
                # so uploading the same file again replaces it instead of duplicating it.
                count = rag.ingest_file(path, title=path.stem, source=filename)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        return {"filename": filename, "chunks_created": count}

    @application.post("/documents/sync")
    def sync_documents() -> dict[str, object]:
        """Mirror `RAG_PAPERS_DIR` into the index now (it is also synced when the API starts)."""
        folder = rag.settings.papers_dir
        if folder is None:
            raise HTTPException(status_code=400, detail="Set RAG_PAPERS_DIR to sync a folder")
        try:
            report = rag.sync_folder(folder)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return report.to_dict()

    @application.post("/questions")
    def ask_question(request: QuestionRequest) -> dict[str, object]:
        try:
            answer = rag.ask(request.question, request.top_k, **request.options())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except (ConnectionError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return answer.to_dict()

    @application.post("/questions/stream")
    def stream_question(request: QuestionRequest) -> StreamingResponse:
        """Server-Sent Events: `step`, `token`, then `answer` (or `error`)."""
        try:
            events = rag.stream(request.question, request.top_k, **request.options())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        def encode(stream: Iterator[dict[str, Any]]) -> Iterator[str]:
            try:
                for event in stream:
                    yield _sse(event["event"], event["data"])
            except (ConnectionError, RuntimeError) as error:
                yield _sse("error", {"detail": str(error)})

        return StreamingResponse(encode(events), media_type="text/event-stream")

    @application.get("/conversations")
    def list_conversations(
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> dict[str, object]:
        """The most recent conversations first; `total` counts them all (for "Ver mais")."""
        try:
            summaries, total = rag.conversation_list(limit)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"conversations": [asdict(summary) for summary in summaries], "total": total}

    @application.get("/conversations/{conversation_id}")
    def open_conversation(conversation_id: ConversationId) -> dict[str, object]:
        try:
            conversation = rag.conversation(conversation_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conversation.to_dict()

    @application.delete("/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: ConversationId) -> Response:
        try:
            deleted = rag.delete_conversation(conversation_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return Response(status_code=204)

    return application


app = create_app()
