"""The Streamlit screen run headless by `AppTest`, talking to the API in-process (no network)."""

from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import ServiceFactory
from fastapi.testclient import TestClient

from paper_rag.api import create_app
from paper_rag.service import RagService

pytest.importorskip("streamlit", reason="needs the `ui` extra")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).parents[1] / "src" / "paper_rag" / "ui" / "app.py"
InstallLLM = Callable[..., object]


def launch(http: httpx.Client) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["http_client"] = http
    return app.run()


def screen(service: RagService) -> AppTest:
    return launch(TestClient(create_app(service)))


def texts(elements: Iterable[Any]) -> str:
    return "\n".join(str(element.value) for element in elements)


@pytest.fixture
def service(make_service: ServiceFactory) -> RagService:
    rag = make_service()
    rag.ingest_text("Deep Residual Learning", "ResNet-152 reaches 4.49% top-5 error.", "resnet")
    return rag


def test_sidebar_counts_the_papers_and_folds_the_settings(service: RagService) -> None:
    app = screen(service)

    assert not app.exception
    assert not app.main.markdown  # nothing stray (Streamlit "magic" renders bare strings)
    assert app.sidebar.title[0].value == "Paper RAG"
    assert app.sidebar.button[0].label == "Nova conversa"
    sidebar = texts(app.sidebar.markdown)
    assert ":material/library_books: 1 artigo indexado" in sidebar
    assert "Deep Residual Learning" not in sidebar  # a count, not a list of the papers
    assert len(app.sidebar.get("popover")) == 1  # no papers folder: the upload is the way in
    assert "Geração: **extractive** (sem LLM)" in texts(app.sidebar.caption)
    assert [expander.label for expander in app.sidebar.expander] == [
        "Ajustes da resposta",
        "Sobre o sistema",
    ]
    settings = app.sidebar.expander[0]
    assert settings.slider[0].value == 4
    assert [toggle.label for toggle in settings.toggle] == [
        "Mostrar fontes",
        "Avaliar trechos",
        "Validar números",
    ]
    assert [toggle.disabled for toggle in settings.toggle] == [True, True, True]
    assert "sync_papers" not in [button.key for button in app.sidebar.button]


def test_sync_button_indexes_the_papers_folder(
    tmp_path: Path, make_service: ServiceFactory
) -> None:
    folder = tmp_path / "papers"
    folder.mkdir()
    (folder / "bert.md").write_text("BERT pre-trains bidirectional transformers.", encoding="utf-8")
    app = screen(make_service(papers_dir=folder))  # no `with`: the API skips its startup sync

    assert ":material/folder: Nenhum artigo indexado" in texts(app.sidebar.markdown)
    assert f"Coloque PDFs em `{folder}`" in texts(app.sidebar.caption)
    assert not app.sidebar.get("popover")  # with a folder, papers go in the folder

    app.button(key="sync_papers").click().run()

    assert not app.exception
    assert ":material/folder: 1 artigo indexado" in texts(app.sidebar.markdown)
    assert [toast.value for toast in app.toast] == ["Pasta sincronizada: 1 novo."]


def test_answer_replaces_tokens_and_shows_sources_on_request(
    service: RagService, with_fake_llm: InstallLLM
) -> None:
    with_fake_llm(service, ["O ResNet-152 chega a 4.49% de erro top-5 [1]."])
    # `/config` describes the model from the settings; the sidebar enables the switches with one.
    service.settings = replace(service.settings, generation_backend="ollama")
    app = screen(service)

    app.chat_input[0].set_value("Qual o erro top-5 do ResNet-152?").run()

    assert not app.exception
    shown = texts(app.markdown)
    assert "O ResNet-152 chega a 4.49% de erro top-5 [1]." in shown
    assert "**Validação:** Resposta com citações válidas: \\[1\\]." in shown
    assert app.session_state["turns"][0].answer.status == "answered"
    assert not app.toggle(key="show_sources").value
    assert not app.main.expander
    assert "1 fonte oculta" in texts(app.caption)
    assert ":orange-background" not in shown

    app.toggle(key="show_sources").set_value(True).run()

    labels = [expander.label for expander in app.main.expander]
    assert labels == ["[1] Deep Residual Learning · citada"]
    assert "ResNet-152 reaches :orange-background[**4.49**]% top-5 error." in texts(app.markdown)
    assert "fonte oculta" not in texts(app.caption)

    app.chat_input[0].set_value("E o top-1?").run()

    assert len(app.session_state["turns"]) == 2
    assert [message.name for message in app.chat_message] == ["user", "assistant"] * 2
    assert app.status[0].label.startswith("4 passos em ")


def test_fallback_shows_the_discarded_draft(service: RagService, with_fake_llm: InstallLLM) -> None:
    with_fake_llm(service, ["O erro é 5.71% [1]."])
    app = screen(service)

    app.chat_input[0].set_value("Qual o erro top-5?").run()

    labels = [expander.label for expander in app.main.expander]
    assert labels[0] == "Resposta do modelo descartada pela validação"
    assert "Números sem suporte nos trechos citados (5.71)" in texts(app.caption)
    assert "Evidências mais relevantes encontradas" in texts(app.markdown)
    # The switch is off by default, but a discarded answer always shows the chunks.
    assert any(label.startswith("[1] Deep Residual Learning") for label in labels)
    assert "fonte oculta" not in texts(app.caption)


def test_uncited_draft_replaces_the_evidence_with_a_warning(
    service: RagService, with_fake_llm: InstallLLM
) -> None:
    with_fake_llm(service, ["O ResNet-152 chega a 4.49% de erro top-5."])
    app = screen(service)

    app.chat_input[0].set_value("Qual o erro top-5?").run()

    assert not app.exception
    assert "Resposta não verificada" in texts(app.warning)
    shown = texts(app.markdown)
    assert "O ResNet-152 chega a 4.49% de erro top-5." in shown
    assert "Evidências mais relevantes encontradas" not in shown
    assert ":orange-background" not in shown
    labels = [expander.label for expander in app.main.expander]
    assert "Resposta do modelo descartada pela validação" not in labels
    assert "[1] Deep Residual Learning" in labels  # the warning tells the reader to check them
    assert app.status[0].label.endswith("resposta não verificada")


def test_unreachable_api_disables_the_chat() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    app = launch(httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(refuse)))

    assert not app.exception
    assert "Não consegui falar com a API" in texts(app.sidebar.error)
    assert app.chat_input[0].disabled


def test_first_question_starts_a_conversation_listed_in_the_sidebar(service: RagService) -> None:
    app = screen(service)
    assert "Nenhuma conversa ainda" in texts(app.sidebar.caption)
    heading = next(caption for caption in app.sidebar.caption if caption.value == "Conversas")
    assert "20 mais recentes" in heading.help
    assert "Nada é apagado sozinho" in heading.help

    app.chat_input[0].set_value("What reaches 4.49% top-5 error?").run()

    assert not app.exception
    conversation_id = app.session_state["conversation_id"]
    opened = app.button(key=f"open_{conversation_id}")
    assert opened.label == "What reaches 4.49% top-5 er…"  # cut to fit beside the delete icon
    assert "top-5 error?" in opened.help and "1 pergunta ·" in opened.help  # the full title
    assert opened.icon == ":material/chat_bubble:"  # the open conversation is marked

    app.chat_input[0].set_value("And the top-1 error?").run()

    summaries, total = service.conversation_list()
    assert total == 1 and summaries[0].turns == 2
    assert app.session_state["conversation_id"] == conversation_id

    app.sidebar.button[0].click().run()  # "Nova conversa"

    assert app.session_state["conversation_id"] is None
    assert not app.chat_message


def test_opening_and_deleting_a_conversation(service: RagService) -> None:
    service.ask("What reaches 4.49% top-5 error?", conversation_id="first")
    service.ask("And on CIFAR?", conversation_id="first")
    service.ask("Another subject?", conversation_id="second")
    app = screen(service)

    keys = [button.key for button in app.sidebar.button if button.key]
    assert keys[:4] == ["open_second", "delete_second", "open_first", "delete_first"]

    app.button(key="open_first").click().run()

    assert not app.exception
    questions = [turn.question for turn in app.session_state["turns"]]
    assert questions == ["What reaches 4.49% top-5 error?", "And on CIFAR?"]
    assert [message.name for message in app.chat_message] == ["user", "assistant"] * 2
    assert app.status[0].label == "3 passos"  # saved turns have no time
    assert app.button(key="open_first").icon == ":material/chat_bubble:"

    app.button(key="delete_first").click().run()

    assert service.conversation("first") is None
    assert app.session_state["conversation_id"] is None  # the open one was deleted
    assert not app.chat_message
    assert [button.key for button in app.sidebar.button if button.key][:2] == [
        "open_second",
        "delete_second",
    ]


def test_sidebar_lists_twenty_conversations_and_shows_more(service: RagService) -> None:
    for number in range(21):
        service.ask(f"Question {number}?", conversation_id=f"c{number}")
    app = screen(service)

    opened = [button for button in app.sidebar.button if (button.key or "").startswith("open_")]
    assert len(opened) == 20
    assert opened[0].label == "Question 20?"  # newest first
    more = next(button for button in app.sidebar.button if button.label.startswith("Ver mais"))
    assert more.label == "Ver mais (1 anterior)"

    more.click().run()

    opened = [button for button in app.sidebar.button if (button.key or "").startswith("open_")]
    assert len(opened) == 21
    assert not any(button.label.startswith("Ver mais") for button in app.sidebar.button)


def test_without_conversations_the_sidebar_has_no_list(make_service: ServiceFactory) -> None:
    app = screen(make_service(conversations_db=None))

    assert not app.exception
    assert "Conversas" not in texts(app.sidebar.caption)
    app.chat_input[0].set_value("What is RAG?").run()

    assert not app.exception
    assert app.session_state["turns"][0].answer.status == "abstained"  # empty index, no list
