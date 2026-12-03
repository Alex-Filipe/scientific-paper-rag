import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from paper_rag.generation import GenerationBackend
from paper_rag.graph import RagNodes, build_graph
from paper_rag.rerank import CrossEncoderReranker
from paper_rag.service import RagService, build_service
from paper_rag.settings import Settings

ServiceFactory = Callable[..., RagService]
WORD = re.compile(r"\w+")


class KeywordCrossEncoder:
    """Fake FastEmbed cross-encoder: one point per question word found in the chunk."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: Iterable[str]) -> list[float]:
        texts = list(documents)
        self.calls.append((query, texts))
        words = set(WORD.findall(query.casefold()))
        return [float(len(words & set(WORD.findall(text.casefold())))) for text in texts]


def fake_cross_encoder(service: RagService) -> KeywordCrossEncoder:
    """Give the service's reranker (shared with its graph) a fake model; nothing is downloaded."""
    assert isinstance(service.reranker, CrossEncoderReranker)
    fake = KeywordCrossEncoder()
    service.reranker._model = fake
    return fake


def make_pdf(pages: Sequence[Sequence[str]]) -> bytes:
    """Build a minimal text PDF (Helvetica, one line per entry) without extra dependencies."""
    page_ids = [4 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for page_id, lines in zip(page_ids, pages, strict=True):
        shown = " T* ".join(f"({line}) Tj" for line in lines)
        content = f"BT /F1 12 Tf 14 TL 72 720 Td {shown} ET".encode()
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (page_id + 1)
        )
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content))

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(pdf)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # No papers folder unless a test asks for one: the default (`data/artigos`) is relative to
    # the working directory, and an API started on it would create and sync it there. The
    # conversations go to the test's folder for the same reason.
    return Settings(
        chroma_dir=tmp_path / "chroma",
        papers_dir=None,
        conversations_db=tmp_path / "conversations.sqlite",
    )


@pytest.fixture
def make_service(settings: Settings) -> ServiceFactory:
    def factory(**overrides: object) -> RagService:
        return build_service(replace(settings, **overrides))  # type: ignore[arg-type]

    return factory


@pytest.fixture
def with_fake_llm() -> Callable[[RagService, Sequence[str]], FakeListChatModel]:
    """Swap the service graph for one driven by scripted LLM replies."""

    def install(
        service: RagService, replies: Sequence[str], max_rewrites: int = 1
    ) -> FakeListChatModel:
        llm = FakeListChatModel(responses=list(replies))
        service.graph = build_graph(
            RagNodes(
                search=service.search,
                llm=llm,
                backend=GenerationBackend.OLLAMA,
                max_rewrites=max_rewrites,
            )
        )
        return llm

    return install  # type: ignore[return-value]
