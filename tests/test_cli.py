import json
from pathlib import Path

from pytest import MonkeyPatch
from typer.testing import CliRunner

from paper_rag.cli import app

runner = CliRunner()


def test_evaluate_command_passes_baseline() -> None:
    result = runner.invoke(
        app,
        [
            "evaluate",
            "evaluation/retrieval_baseline.json",
            "--top-k",
            "3",
            "--min-recall",
            "0.8",
            "--min-mrr",
            "0.7",
        ],
    )

    assert result.exit_code == 0
    assert "Recall@3:" in result.stdout
    assert "MRR:" in result.stdout


def test_evaluate_command_compares_vector_and_hybrid_search() -> None:
    result = runner.invoke(
        app,
        [
            "evaluate",
            "evaluation/retrieval_baseline.json",
            "--embedding",
            "hashing",
            "--retrieval-mode",
            "both",
        ],
    )

    assert result.exit_code == 0
    assert "[hashing/vector]" in result.stdout
    assert "[hashing/hybrid]" in result.stdout
    assert "Delta hybrid - vector (hashing)" in result.stdout


def test_evaluate_command_fails_quality_gate(tmp_path: Path) -> None:
    dataset = {
        "documents": [
            {
                "title": "Known paper",
                "source": "known-paper",
                "text": "retrieval embeddings context",
            }
        ],
        "cases": [
            {
                "question": "retrieval embeddings",
                "relevant_sources": ["missing-paper"],
            }
        ],
    }
    path = tmp_path / "failing-dataset.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    result = runner.invoke(app, ["evaluate", str(path), "--min-recall", "1.0"])

    assert result.exit_code == 1
    assert "Gate failed" in result.stderr


def test_ingest_and_ask_commands(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CHROMA_DIR", str(tmp_path / "chroma"))
    paper = tmp_path / "paper.md"
    paper.write_text("Chunking keeps context across boundaries.", encoding="utf-8")

    ingested = runner.invoke(app, ["ingest", str(paper), "--title", "Chunking"])
    answered = runner.invoke(app, ["ask", "What keeps context?", "--show-steps"])

    assert ingested.exit_code == 0
    assert "Ingested 1 chunks" in ingested.stdout
    assert answered.exit_code == 0
    assert "retrieve:" in answered.stdout
    assert "[1]  Chunking" in answered.stdout


def test_ingest_a_folder_syncs_it(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CHROMA_DIR", str(tmp_path / "chroma"))
    folder = tmp_path / "papers"
    folder.mkdir()
    (folder / "a.md").write_text("Chunking keeps context.", encoding="utf-8")
    (folder / "b.md").write_text("   ", encoding="utf-8")

    first = runner.invoke(app, ["ingest", str(folder)])

    assert first.exit_code == 1
    assert "added: 1 (a.md)" in first.stdout
    assert "failed: b.md" in first.stderr

    (folder / "b.md").unlink()
    second = runner.invoke(app, ["ingest", str(folder)])
    titled = runner.invoke(app, ["ingest", str(folder), "--title", "Papers"])

    assert second.exit_code == 0
    assert "unchanged: 1 (a.md)" in second.stdout
    assert titled.exit_code == 2


def test_ui_command_runs_streamlit_against_the_api(monkeypatch: MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_call(command: list[str], env: dict[str, str]) -> int:
        calls.append((command, env))
        return 0

    monkeypatch.setattr("paper_rag.cli.subprocess.call", fake_call)

    result = runner.invoke(app, ["ui", "--api-url", "http://127.0.0.1:9000", "--headless"])

    assert result.exit_code == 0
    [(command, env)] = calls
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert Path(command[4]).name == "app.py" and Path(command[4]).exists()
    assert command[command.index("--server.headless") + 1] == "true"
    assert command[command.index("--browser.gatherUsageStats") + 1] == "false"
    assert env["PAPER_RAG_API_URL"] == "http://127.0.0.1:9000"
