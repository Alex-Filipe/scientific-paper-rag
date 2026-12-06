"""The follow-up evaluation: four ways to build the search query of a follow-up question."""

import json
from collections import Counter
from pathlib import Path

import pytest
from conftest import ServiceFactory
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pytest import MonkeyPatch
from typer.testing import CliRunner

from paper_rag.cli import app
from paper_rag.evaluation.followups import (
    FollowupEvaluator,
    format_followup_report,
    load_followup_dataset,
)

CIFAR = "CIFAR-10 consists of 50k training images and 10k testing images in 10 classes."
RESNET = "ResNet-152 has 11.3 billion FLOPs and reaches 4.49% top-5 error."


def write_dataset(folder: Path, **case_overrides: object) -> Path:
    followup = {
        "id": "classes",
        "kind": "followup",
        "history": [["How many FLOPs does ResNet-152 have?", "11.3 billion [1]."]],
        "question": "How many classes does it have?",
        "standalone": "How many classes does CIFAR-10 have?",
        "evidence": [{"source": "cifar", "text": "in 10 classes"}],
    } | case_overrides
    switch = {
        "id": "switch",
        "kind": "switch",
        "history": [["How many classes does CIFAR-10 have?", "10 [1]."]],
        "question": "What top-5 error does ResNet-152 reach?",
        "standalone": "What top-5 error does ResNet-152 reach?",
        "evidence": [{"source": "resnet", "text": "4.49% top-5 error"}],
    }
    dataset = {
        "name": "tiny",
        "documents": [
            {"title": "CIFAR", "source": "cifar", "text": CIFAR},
            {"title": "ResNet", "source": "resnet", "text": RESNET},
        ],
        "cases": [followup, switch],
    }
    path = folder / "followups.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    return path


def test_the_repository_dataset_loads() -> None:
    dataset = load_followup_dataset(Path("evaluation/followups_papers.json"))

    assert Counter(case.kind for case in dataset.cases) == {"followup": 53, "switch": 16}
    assert len(dataset.documents) == 17
    assert all(case.history and case.evidence for case in dataset.cases)
    assert all(quote.source for case in dataset.cases for quote in case.evidence)
    # A subject switch already stands alone: its standalone version is the question itself.
    assert all(c.standalone == c.question for c in dataset.cases if c.kind == "switch")


def test_evaluator_compares_the_query_strategies(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    dataset = load_followup_dataset(write_dataset(tmp_path))
    model = FakeListChatModel(
        responses=[
            "How many classes does CIFAR-10 have?",
            "What top-5 error does ResNet-152 reach?",
        ]
    )
    evaluator = FollowupEvaluator(service=make_service(), model=model, top_k=1)
    evaluator.ingest(dataset, tmp_path)

    records = evaluator.run(dataset)

    by_strategy = {(r.case_id, r.strategy): r for r in records}
    assert [r.strategy for r in records[:4]] == ["raw", "concat", "rewrite", "standalone"]
    assert by_strategy["classes", "concat"].query == (
        "How many FLOPs does ResNet-152 have? How many classes does it have?"
    )
    assert by_strategy["classes", "rewrite"].query == "How many classes does CIFAR-10 have?"
    assert by_strategy["classes", "rewrite"].gold_rank == 1
    assert by_strategy["classes", "standalone"].hit
    assert by_strategy["switch", "rewrite"].hit
    report = format_followup_report(records, 1)
    assert "Gold chunk in the top-1" in report
    assert "| rewrite | 1/1 | 1/1 |" in report
    assert "| standalone | 1/1 | 1/1 |" in report


def test_evaluator_without_a_model_skips_the_rewrite(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    dataset = load_followup_dataset(write_dataset(tmp_path))
    evaluator = FollowupEvaluator(service=make_service(), model=None, top_k=2)
    evaluator.ingest(dataset, tmp_path)

    records = evaluator.run(dataset)

    assert {record.strategy for record in records} == {"raw", "concat", "standalone"}
    assert "| rewrite |" not in format_followup_report(records, 2)


def test_ingest_rejects_evidence_missing_from_the_text(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    dataset = load_followup_dataset(
        write_dataset(tmp_path, evidence=[{"source": "cifar", "text": "100 classes"}])
    )
    evaluator = FollowupEvaluator(service=make_service(), model=None)

    with pytest.raises(ValueError, match="classes"):
        evaluator.ingest(dataset, tmp_path)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"kind": "other"}, "kind"),
        ({"history": []}, "earlier exchange"),
        ({"history": [["only a question"]]}, "question, answer"),
        ({"evidence": []}, "evidence"),
    ],
)
def test_invalid_cases_are_rejected(
    tmp_path: Path, override: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_followup_dataset(write_dataset(tmp_path, **override))


def test_evaluate_followups_command(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_GENERATION_BACKEND", "extractive")
    output = tmp_path / "results.jsonl"

    result = CliRunner().invoke(
        app,
        ["evaluate-followups", str(write_dataset(tmp_path)), "--output", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert "skipping `rewrite`" in result.stderr
    assert "| standalone | 1/1 | 1/1 |" in result.stdout
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6  # 2 cases x 3 strategies
    assert json.loads(lines[0])["strategy"] == "raw"
