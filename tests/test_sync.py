"""Mirroring a folder of papers into the index (`RagService.sync_folder`)."""

from pathlib import Path

import pytest
from conftest import ServiceFactory, make_pdf

from paper_rag.documents import paper_files
from paper_rag.service import RagService
from paper_rag.settings import Settings


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def sources(service: RagService) -> list[str]:
    return [document.source for document in service.documents()]


def test_paper_files_skips_hidden_and_unsupported_files(tmp_path: Path) -> None:
    for name in ["a.md", "sub/b.txt", ".hidden.md", ".git/c.md", "notes.docx"]:
        write(tmp_path / name, "text")

    assert [path.relative_to(tmp_path).as_posix() for path in paper_files(tmp_path)] == [
        "a.md",
        "sub/b.txt",
    ]


def test_sync_mirrors_the_folder_and_skips_unchanged_files(
    tmp_path: Path, make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "papers"
    write(folder / "resnet.md", "Residual learning eases training.")
    (folder / "attention.pdf").write_bytes(make_pdf([["Attention is all you need."]]))
    service = make_service()

    first = service.sync_folder(folder)

    assert first.folder == str(folder.resolve())
    assert first.added == ("attention.pdf", "resnet.md")
    assert sources(service) == ["attention.pdf", "resnet.md"]

    write(folder / "resnet.md", "Residual learning eases the training of very deep networks.")
    (folder / "attention.pdf").unlink()
    write(folder / "sub" / "bert.txt", "BERT pre-trains bidirectional transformers.")
    second = service.sync_folder(folder)

    assert (second.added, second.updated, second.removed) == (
        ("sub/bert.txt",),
        ("resnet.md",),
        ("attention.pdf",),
    )
    assert sources(service) == ["sub/bert.txt", "resnet.md"]
    assert "very deep" in service.retrieve("deep networks", 1)[0].page_content

    def refuse(*_: object) -> None:
        raise AssertionError("an unchanged file was parsed again")

    monkeypatch.setattr("paper_rag.service.load_file", refuse)
    third = service.sync_folder(folder)

    assert third.unchanged == ("resnet.md", "sub/bert.txt")
    assert (third.added, third.updated, third.removed, third.failed) == ((), (), (), ())


def test_sync_replaces_copies_of_its_files_and_keeps_other_documents(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    paper = write(tmp_path / "papers" / "resnet.md", "Residual learning eases training.")
    service = make_service()
    service.ingest_text("Notes", "Transformers rely on attention.", "notes")
    service.ingest_file(paper)  # CLI: the absolute path is the source
    service.ingest_file(paper, title="resnet", source="resnet.md")  # API upload of the same name

    assert service.sync_folder(paper.parent).updated == ("resnet.md",)
    assert sources(service) == ["notes", "resnet.md"]

    paper.unlink()

    assert service.sync_folder(paper.parent).removed == ("resnet.md",)
    assert sources(service) == ["notes"]


def test_sync_reports_unreadable_files_and_redoes_files_on_new_settings(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    folder = tmp_path / "papers"
    write(folder / "empty.md", "   ")
    write(folder / "ok.md", "Residual learning.")
    service = make_service()

    report = service.sync_folder(folder)

    assert report.added == ("ok.md",)
    [failure] = report.failed
    assert failure.source == "empty.md" and "empty" in failure.error
    assert make_service(chunk_size=100).sync_folder(folder).updated == ("ok.md",)
    with pytest.raises(ValueError, match="not found"):
        service.sync_folder(tmp_path / "missing")


def test_papers_folder_defaults_to_data_artigos_and_an_empty_value_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_PAPERS_DIR", raising=False)
    assert Settings.from_environment().papers_dir == Path("data/artigos")
    monkeypatch.setenv("RAG_PAPERS_DIR", " ")
    assert Settings.from_environment().papers_dir is None
    monkeypatch.setenv("RAG_PAPERS_DIR", ".data/papers")
    assert Settings.from_environment().papers_dir == Path(".data/papers")
