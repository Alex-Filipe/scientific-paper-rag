"""The paper and section are read by the search before each chunk's text (`RAG_CHUNK_HEADER`)."""

from pathlib import Path

import pytest
from conftest import ServiceFactory, fake_cross_encoder
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from paper_rag.documents import (
    SEARCH_HEADER_KEY,
    chunk_header,
    make_splitter,
    search_text,
    split_into_chunks,
    strip_search_header,
)
from paper_rag.embeddings import create_embeddings
from paper_rag.settings import Settings

RESNET = "Deep Residual Learning for Image Recognition"


@pytest.mark.parametrize(
    ("title", "source", "section", "expected"),
    [
        (RESNET, "He_ResNet_CVPR_2016.pdf", "3.1 Residual Learning",
         f"{RESNET} (He ResNet CVPR 2016) — 3.1 Residual Learning"),
        # A folder sync titles the paper with its file name: not repeated.
        ("He_ResNet_CVPR_2016", "papers/He_ResNet_CVPR_2016.pdf", "", "He_ResNet_CVPR_2016"),
        ("Notes", "Notes", " Abstract ", "Notes — Abstract"),
    ],
)  # fmt: skip
def test_chunk_header_names_the_paper_and_section(
    title: str, source: str, section: str, expected: str
) -> None:
    assert chunk_header(title, source, section) == expected


def test_chunks_keep_their_text_and_carry_the_header() -> None:
    pages = [Document(page_content="weight decay of 0.0001", metadata={"page": 0})]

    plain, headed = (
        split_into_chunks(
            pages, title=RESNET, source="resnet.pdf", splitter=make_splitter(220, 40), header=flag
        )[0]
        for flag in (False, True)
    )

    assert plain.page_content == headed.page_content == "weight decay of 0.0001"
    assert SEARCH_HEADER_KEY not in plain.metadata
    assert search_text(plain) == "weight decay of 0.0001"
    assert search_text(headed) == f"{RESNET} (resnet)\nweight decay of 0.0001"


def test_strip_search_header_undoes_search_text() -> None:
    chunk = Document(page_content="text", metadata={SEARCH_HEADER_KEY: "Paper"}, id="c")

    stored = Document(page_content=search_text(chunk), metadata=chunk.metadata, id="c")

    assert strip_search_header(stored).page_content == "text"
    assert strip_search_header(stored).id == "c"
    assert strip_search_header(chunk) is chunk  # no header line to remove
    assert strip_search_header(Document(page_content="text")).page_content == "text"


def test_the_search_finds_a_paper_named_only_in_its_header(make_service: ServiceFactory) -> None:
    service = make_service()
    for name, text in [("ResNet", "weight decay of 0.0001"), ("BERT", "weight decay of 0.01")]:
        service.ingest_text(f"{name} paper", text, f"{name}.txt")

    results = service.retrieve("BERT weight decay", top_k=1)

    assert results[0].metadata["source"] == "BERT.txt"
    assert results[0].page_content == "weight decay of 0.01"  # the header is not shown
    stored = service.search.index.store.get(include=["documents"])["documents"]
    assert sorted(stored) == ["BERT paper (BERT)\nweight decay of 0.01",
                              "ResNet paper (ResNet)\nweight decay of 0.0001"]  # fmt: skip
    assert {chunk.page_content for chunk in service.search.index.all_chunks()} == {
        "weight decay of 0.0001",
        "weight decay of 0.01",
    }


def test_header_can_be_turned_off(make_service: ServiceFactory) -> None:
    service = make_service(chunk_header=False)
    service.ingest_text("BERT paper", "weight decay of 0.01", "BERT.txt")

    assert service.search.index.store.get(include=["documents"])["documents"] == [
        "weight decay of 0.01"
    ]
    assert service.config().chunk_header is False


def test_the_reranker_reads_the_header(make_service: ServiceFactory) -> None:
    service = make_service(rerank=True)
    fake = fake_cross_encoder(service)
    service.ingest_text("BERT paper", "weight decay of 0.01", "BERT.txt")

    [result] = service.retrieve("BERT weight decay", top_k=1)

    assert fake.calls == [("BERT weight decay", ["BERT paper (BERT)\nweight decay of 0.01"])]
    assert result.page_content == "weight decay of 0.01"


def test_changing_the_header_setting_reindexes_the_folder(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    folder = tmp_path / "papers"
    folder.mkdir()
    (folder / "paper.txt").write_text("weight decay of 0.01", encoding="utf-8")
    make_service(chunk_header=False).sync_folder(folder)

    report = make_service().sync_folder(folder)

    assert report.updated == ("paper.txt",)


def test_ollama_embeddings_default_to_bge_m3(tmp_path: Path) -> None:
    configured = create_embeddings("ollama", "", tmp_path, "http://127.0.0.1:11434")

    assert isinstance(configured.embeddings, OllamaEmbeddings)
    assert configured.embeddings.model == "bge-m3"
    assert configured.embeddings.base_url == "http://127.0.0.1:11434"
    assert configured.embedding_space == "ollama:bge-m3"
    assert create_embeddings("ollama", "nomic", tmp_path).embedding_space == "ollama:nomic"
    semantic = create_embeddings("semantic", " ", tmp_path).embedding_space
    assert semantic == "fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    with pytest.raises(ValueError, match="ollama"):
        create_embeddings("word2vec", "", tmp_path)


def test_header_and_embedding_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().chunk_header is True
    assert Settings().embedding_model == ""
    monkeypatch.setenv("RAG_CHUNK_HEADER", "false")
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", "ollama")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "bge-m3")

    settings = Settings.from_environment()

    assert settings.chunk_header is False
    assert (settings.embedding_backend, settings.embedding_model) == ("ollama", "bge-m3")
