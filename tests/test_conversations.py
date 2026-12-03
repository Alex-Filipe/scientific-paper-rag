"""Conversations kept by LangGraph's checkpointer and the follow-up rewrite (`contextualize`)."""

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import ServiceFactory
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from paper_rag.api import create_app
from paper_rag.generation import GenerationBackend, format_history, standalone_question
from paper_rag.graph import STANDALONE_KEY, RagNodes, build_graph, exchanges
from paper_rag.models import AnswerStatus
from paper_rag.service import RagService
from paper_rag.settings import Settings

InstallLLM = Callable[..., FakeListChatModel]
RESNET = "ResNet-152 reaches 4.49% top-5 error and 19.38% top-1 error on ImageNet validation."
CIFAR = "CIFAR-10 has 50k training images and 10k testing images in 10 classes."


@pytest.fixture
def service(make_service: ServiceFactory) -> RagService:
    rag = make_service()
    rag.ingest_text("Deep Residual Learning", RESNET, "resnet")
    rag.ingest_text("CIFAR", CIFAR, "cifar")
    return rag


def nodes(service: RagService, question: str, **options: object) -> list[str]:
    return [step.node for step in service.ask(question, **options).steps]  # type: ignore[arg-type]


def checkpoints(settings: Settings) -> list[tuple[str, int]]:
    assert settings.conversations_db is not None
    with sqlite3.connect(settings.conversations_db) as connection:
        rows = connection.execute(
            "SELECT thread_id, COUNT(*) FROM checkpoints GROUP BY thread_id"
        ).fetchall()
    return [(str(thread), int(count)) for thread, count in rows]


def test_follow_up_is_rewritten_with_the_conversation(
    service: RagService, with_fake_llm: InstallLLM
) -> None:
    llm = with_fake_llm(
        service,
        [
            "sim",
            "sim",
            "4.49% [1].",
            "Qual é o erro top-1 do ResNet-152?",
            "sim",
            "sim",
            "19.38% [1].",
        ],
    )

    first = service.ask("Qual é o erro top-5 do ResNet-152?", conversation_id="c1")
    second = service.ask("E o top-1?", conversation_id="c1")

    assert [step.node for step in first.steps][0] == "retrieve"  # no history, no LLM call
    assert second.status is AnswerStatus.ANSWERED  # the second question is validated again
    assert [step.node for step in second.steps] == [
        "contextualize",
        "retrieve",
        "grade",
        "generate",
        "validate",
    ]
    assert second.steps[0].detail == (
        "Pergunta reescrita com a conversa: “Qual é o erro top-1 do ResNet-152?”."
    )
    assert second.search_query == "Qual é o erro top-1 do ResNet-152?"
    assert second.citations[0].source == "resnet"
    assert llm.i == 0  # every scripted reply was used, in order (the fake wraps around)


def test_conversation_survives_a_restart_and_keeps_one_checkpoint(
    service: RagService, make_service: ServiceFactory, settings: Settings
) -> None:
    service.ask("What does CIFAR-10 contain?", conversation_id="c1")
    service.ask("How many classes?", conversation_id="c1")

    restarted = make_service()
    conversation = restarted.conversation("c1")

    assert conversation is not None
    assert conversation.title == "What does CIFAR-10 contain?"
    assert [turn.question for turn in conversation.turns] == [
        "What does CIFAR-10 contain?",
        "How many classes?",
    ]
    assert conversation.turns[1].answer["status"] == "extractive"
    assert conversation.turns[1].answer["citations"]
    assert checkpoints(settings) == [("c1", 1)]  # older checkpoints were pruned
    # Extractive mode has no LLM: the follow-up is searched as typed, and the step says why.
    assert conversation.turns[1].answer["steps"][0] == {
        "node": "contextualize",
        "detail": "Pergunta usada como está (sem LLM).",
    }


def test_questions_outside_a_conversation_are_not_kept(
    service: RagService, settings: Settings
) -> None:
    assert nodes(service, "What does CIFAR-10 contain?") == ["retrieve", "grade", "generate"]
    assert service.conversation_list() == ([], 0)
    assert checkpoints(settings) == []


def test_list_shows_the_most_recent_first_and_counts_all(service: RagService) -> None:
    for conversation_id in ("old", "middle", "new"):
        service.ask(f"Question of {conversation_id}?", conversation_id=conversation_id)
    service.ask("Back to the old one?", conversation_id="old")

    summaries, total = service.conversation_list(limit=2)

    assert total == 3
    assert [summary.id for summary in summaries] == ["old", "new"]
    assert summaries[0].turns == 2
    assert summaries[0].title == "Question of old?"


def test_delete_forgets_a_conversation(service: RagService) -> None:
    service.ask("What does CIFAR-10 contain?", conversation_id="c1")

    assert service.delete_conversation("c1") is True
    assert service.conversation("c1") is None
    assert service.delete_conversation("c1") is False


def test_memory_can_be_turned_off(service: RagService) -> None:
    llm = FakeListChatModel(responses=["CIFAR-10 has 10 classes [1].", "50k [1]."])
    service.graph = build_graph(
        RagNodes(
            search=service.search,
            llm=llm,
            backend=GenerationBackend.OLLAMA,
            grade_documents=False,
            contextualize_questions=False,
        )
    )
    service.ask("How many classes has CIFAR-10?", conversation_id="c1")
    answer = service.ask("And images?", conversation_id="c1")

    assert answer.steps[0].detail == "Pergunta usada como está (memória desligada)."
    assert answer.search_query == "And images?"


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        ("42", "Reescrita com o histórico inválida; mantive a pergunta."),
        ("e o top-1?", "A pergunta já se sustenta sozinha."),
    ],
)
def test_unusable_or_identical_rewrites_keep_the_question(
    service: RagService, with_fake_llm: InstallLLM, reply: str, detail: str
) -> None:
    with_fake_llm(service, ["sim", "sim", "4.49% [1].", reply, "sim", "sim", "19.38% [1]."])
    service.ask("Qual é o erro top-5 do ResNet-152?", conversation_id="c1")

    answer = service.ask("E o top-1?", conversation_id="c1")

    assert answer.steps[0].detail == detail
    assert answer.search_query == "E o top-1?"


def test_conversations_can_be_turned_off(make_service: ServiceFactory) -> None:
    service = make_service(conversations_db=None)

    assert service.config().conversations is False
    with pytest.raises(ValueError, match="RAG_CONVERSATIONS_DB"):
        service.ask("What is RAG?", conversation_id="c1")
    with pytest.raises(ValueError, match="RAG_CONVERSATIONS_DB"):
        service.conversation_list()


def test_config_describes_conversations_and_memory(make_service: ServiceFactory) -> None:
    extractive = make_service().config()
    with_llm = make_service(generation_backend="ollama").config()

    assert (extractive.conversations, extractive.contextualize) == (True, False)
    memory_off = make_service(generation_backend="ollama", contextualize=False).config()
    assert (with_llm.conversations, with_llm.contextualize) == (True, True)
    assert memory_off.contextualize is False


def test_history_helpers() -> None:
    messages = [
        HumanMessage("E o top-1?", additional_kwargs={STANDALONE_KEY: "Top-1 do ResNet?"}),
        AIMessage("19,38% [1]."),
        HumanMessage("Unanswered question"),  # a run that failed before `remember`
    ]

    assert exchanges(messages) == [("Top-1 do ResNet?", "19,38% [1].")]
    long_answer = "palavra " * 60 + "[2]"
    history = format_history([("Pergunta  com\nespaços?", "Resposta [1]."), ("Q?", long_answer)])
    lines = history.splitlines()
    assert lines[:2] == ["Usuário: Pergunta com espaços?", "Assistente: Resposta."]
    assert lines[3].endswith("…") and "[2]" not in lines[3] and len(lines[3]) < 320


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Qual é o erro top-1 do VGG?", "Qual é o erro top-1 do VGG?"),
        ("Pergunta reescrita: “Qual é o erro top-1?”\nExplicação: ...", "Qual é o erro top-1?"),
        ("**Última pergunta:** E agora?", "E agora?"),
        ("4.49%", None),
        ("O erro top-1 é 19,38% [1].", None),
        ("x " * 200, None),
    ],
)
def test_standalone_question_cleans_the_reply(reply: str, expected: str | None) -> None:
    assert standalone_question(reply) == expected


def test_a_repeated_earlier_question_is_not_a_rewrite() -> None:
    earlier = ["What is the top-5 error of ResNet-152?"]

    assert standalone_question("What is the top-5 error of ResNet-152?", earlier) is None
    assert standalone_question("What is the top-1 error of ResNet-152?", earlier) == (
        "What is the top-1 error of ResNet-152?"
    )


def test_the_database_is_created_on_first_use(
    make_service: ServiceFactory, settings: Settings
) -> None:
    service = make_service()
    assert settings.conversations_db is not None

    service.ask("What is RAG?")
    assert not settings.conversations_db.exists()  # no conversation, no file

    assert service.conversation_list() == ([], 0)
    assert settings.conversations_db.exists()


def test_api_keeps_lists_opens_and_deletes_conversations(service: RagService) -> None:
    client = TestClient(create_app(service))

    first = client.post(
        "/questions", json={"question": "What is CIFAR-10?", "conversation_id": "a"}
    )
    streamed = client.post(
        "/questions/stream", json={"question": "How many classes?", "conversation_id": "a"}
    )
    client.post("/questions", json={"question": "Top-5 of ResNet?", "conversation_id": "b"})

    assert first.status_code == 200
    assert "event: answer" in streamed.text
    listing = client.get("/conversations", params={"limit": 1}).json()
    assert listing["total"] == 2
    assert [(item["id"], item["turns"]) for item in listing["conversations"]] == [("b", 1)]
    opened = client.get("/conversations/a").json()
    assert opened["title"] == "What is CIFAR-10?"
    assert [turn["question"] for turn in opened["turns"]] == [
        "What is CIFAR-10?",
        "How many classes?",
    ]
    assert opened["turns"][0]["answer"]["status"] == "extractive"
    assert set(opened["turns"][0]) == {"question", "answer", "draft"}
    assert client.delete("/conversations/a").status_code == 204
    assert client.get("/conversations/a").status_code == 404
    assert client.delete("/conversations/a").status_code == 404
    assert client.get("/conversations/not%20valid").status_code == 422
    bad_id = {"question": "What?", "conversation_id": "../etc"}
    assert client.post("/questions", json=bad_id).status_code == 422
    assert client.get("/conversations", params={"limit": 0}).status_code == 422


def test_api_without_conversations_rejects_them(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    client = TestClient(create_app(make_service(conversations_db=None)))

    question = {"question": "What?", "conversation_id": "a"}
    assert client.post("/questions", json=question).status_code == 400
    assert client.post("/questions/stream", json=question).status_code == 400
    assert client.get("/conversations").status_code == 400
    assert client.get("/conversations/a").status_code == 400
    assert client.delete("/conversations/a").status_code == 400
    assert client.get("/config").json()["conversations"] is False
    assert not (tmp_path / "conversations.sqlite").exists()
