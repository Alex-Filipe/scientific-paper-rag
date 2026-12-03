"""Streamlit chat screen: `paper-rag ui` (or `streamlit run src/paper_rag/ui/app.py`).

Talks only to the HTTP API (`paper-rag serve`), whose address comes from `PAPER_RAG_API_URL`.
"""

import os
import time
import uuid
from dataclasses import dataclass

import httpx
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from paper_rag.models import AnswerStatus, ServiceConfig, Step
from paper_rag.ui import view
from paper_rag.ui.client import DEFAULT_API_URL, ApiClient, ApiError

API_URL_ENV = "PAPER_RAG_API_URL"
MAX_TOP_K = 10
# Session key of the sidebar switch. A comment, not a docstring: Streamlit's "magic" would render
# a bare string literal on the page. It is a display choice, so it is not sent to the API.
SHOW_SOURCES = "show_sources"
SYNC_BUTTON = "sync_papers"
# The open conversation (None: a new one, created by its first question) and how many of the
# most recent conversations the sidebar lists ("Ver mais" adds a page).
CONVERSATION = "conversation_id"
SHOWN_CONVERSATIONS = "shown_conversations"
CONVERSATIONS_PAGE = 20


@dataclass(frozen=True, slots=True)
class QuestionOptions:
    top_k: int
    grade_documents: bool
    validate_numbers: bool


@dataclass(frozen=True, slots=True)
class Sidebar:
    options: QuestionOptions | None
    """None when the API is unreachable."""
    config: ServiceConfig | None


@st.cache_resource
def shared_http_client(base_url: str) -> httpx.Client:
    return ApiClient.connect(base_url).http


def api_client() -> ApiClient:
    """A new wrapper on every run around a long-lived `httpx.Client`.

    When a project file changes, Streamlit unloads every `paper_rag` module, so an `ApiClient`
    kept from an earlier run would yield events of the old classes and the `isinstance` checks
    of the new ones would drop them all. `httpx` is not reloaded. Tests inject `http_client`.
    """
    http = st.session_state.get("http_client") or shared_http_client(
        os.getenv(API_URL_ENV, DEFAULT_API_URL)
    )
    return ApiClient(http)


def sidebar(client: ApiClient) -> Sidebar:
    """The title, "new chat" and the conversations on top, then one line counting the papers;
    the answer settings and the description of the system are folded, since few people change
    or read them."""
    with st.sidebar:
        st.title("Paper RAG")
        st.button(
            "Nova conversa",
            icon=":material/add_comment:",
            width="stretch",
            on_click=new_conversation,
        )
        conversations = st.container()
        try:
            config = client.config()
        except ApiError as error:
            st.error(str(error), icon=":material/cloud_off:")
            st.caption("Suba a API em outro terminal com `paper-rag serve` e recarregue a página.")
            return Sidebar(options=None, config=None)
        has_llm = config.model is not None
        if config.conversations:
            conversation_list(client, config, conversations)

        papers(client, config)

        with st.expander("Ajustes da resposta", icon=":material/tune:"):
            st.toggle(
                "Mostrar fontes",
                value=False,
                key=SHOW_SOURCES,
                disabled=not has_llm,
                help=(
                    "Sem LLM, os trechos são a própria resposta."
                    if not has_llm
                    else "Mostra os trechos de onde saiu cada resposta, com página e os números "
                    "grifados. Desligada, a resposta fica só com as citações [n]; quando a "
                    "validação descarta ou não confere a resposta, os trechos aparecem sempre."
                ),
            )
            top_k = st.slider(
                "Trechos por resposta",
                1,
                MAX_TOP_K,
                min(config.top_k, MAX_TOP_K),
                help="Quantos trechos da busca vão para o modelo (top-k).",
            )
            no_llm = "Sem LLM na API (modo extrativo)." if not has_llm else None
            grade = st.toggle(
                "Avaliar trechos",
                value=config.grade_documents and has_llm,
                disabled=not has_llm,
                help=no_llm or "Nó grade: o LLM julga cada trecho antes da geração.",
            )
            if grade and (warning := view.grade_warning(config)):
                st.caption(warning)
            validate = st.toggle(
                "Validar números",
                value=config.validate_numbers,
                disabled=not has_llm,
                help=no_llm
                or "Nó validate: descarta a resposta se um número não estiver nos trechos citados.",
            )

        with st.expander("Sobre o sistema", icon=":material/info:"):
            for line in view.model_lines(config):
                st.caption(line)
            if memory := view.memory_line(config):
                st.caption(memory)
            if config.papers_dir:
                st.caption(f"Pasta de artigos: `{config.papers_dir}`")
            st.caption(f"API em {client.base_url}")
    options = QuestionOptions(top_k=top_k, grade_documents=grade, validate_numbers=validate)
    return Sidebar(options=options, config=config)


def new_conversation() -> None:
    st.session_state.turns = []
    st.session_state[CONVERSATION] = None


def open_conversation(conversation_id: str) -> None:
    """Button callback: runs before the script, so the history below already shows this one."""
    try:
        saved = api_client().conversation(conversation_id)
    except ApiError as error:
        st.toast(str(error), icon=":material/error:")
        return
    st.session_state.turns = [view.saved_turn(turn) for turn in saved]
    st.session_state[CONVERSATION] = conversation_id


def delete_conversation(conversation_id: str) -> None:
    try:
        api_client().delete_conversation(conversation_id)
    except ApiError as error:
        st.toast(str(error), icon=":material/error:")
        return
    if st.session_state.get(CONVERSATION) == conversation_id:
        new_conversation()
    st.toast("Conversa apagada.", icon=":material/delete:")


def show_more_conversations() -> None:
    shown = st.session_state.get(SHOWN_CONVERSATIONS, CONVERSATIONS_PAGE)
    st.session_state[SHOWN_CONVERSATIONS] = shown + CONVERSATIONS_PAGE


def conversation_list(client: ApiClient, config: ServiceConfig, slot: DeltaGenerator) -> None:
    """The most recent conversations, one row each: open on the title, delete on the bin.

    How they are kept, the limit and the memory are explained in the heading's tooltip, next to
    the list they describe, instead of in a caption that would sit there on every page.
    """
    shown = st.session_state.get(SHOWN_CONVERSATIONS, CONVERSATIONS_PAGE)
    with slot:
        st.caption("Conversas", help=view.conversations_help(config, CONVERSATIONS_PAGE))
        try:
            summaries, total = client.conversations(shown)
        except ApiError as error:
            st.caption(str(error))
            return
        if not summaries:
            st.caption("Nenhuma conversa ainda: a primeira pergunta abre uma.")
            return
        current = st.session_state.get(CONVERSATION)
        for summary in summaries:
            # Columns, not a horizontal container: there the title, stretched to fill the row,
            # pushed the bin to the next line.
            title, bin_ = st.columns([6, 1], gap="small", vertical_alignment="center")
            title.button(
                view.conversation_label(summary),
                key=f"open_{summary.id}",
                icon=":material/chat_bubble:" if summary.id == current else None,
                type="tertiary",
                width="stretch",
                help=view.conversation_help(summary),
                on_click=open_conversation,
                args=(summary.id,),
            )
            bin_.button(
                ":material/delete:",
                key=f"delete_{summary.id}",
                type="tertiary",
                help="Apagar esta conversa",
                on_click=delete_conversation,
                args=(summary.id,),
            )
        if total > len(summaries):
            st.button(
                view.more_label(total - len(summaries)),
                icon=":material/expand_more:",
                type="tertiary",
                on_click=show_more_conversations,
            )


def papers(client: ApiClient, config: ServiceConfig) -> None:
    """One line counting the papers, not a list: a list does not fit a hundred of them.

    With a papers folder (which the API syncs when it starts) a small button beside the count
    syncs it again; without one, the upload goes below it, or there would be no way to add one.
    """
    row = st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    )
    count = row.empty()  # filled after the action, so it already counts what it added
    if config.papers_dir:
        if row.button(
            ":material/sync:",
            key=SYNC_BUTTON,
            type="tertiary",
            help=view.sync_help(config.papers_dir),
        ):
            sync(client)
    else:
        with st.popover("Adicionar artigo", icon=":material/add:", width="stretch"):
            upload_form(client)
    try:
        documents = client.documents()
    except ApiError as error:
        count.error(str(error))
        return
    count.markdown(view.paper_count(len(documents), config.papers_dir))
    if not documents:
        st.caption(view.empty_papers_hint(config.papers_dir))


def sync(client: ApiClient) -> None:
    with st.spinner("Sincronizando a pasta…"):
        try:
            report = client.sync()
        except ApiError as error:
            st.error(str(error))
            return
    st.toast(view.sync_summary(report), icon=":material/check:")
    if failures := view.sync_failures(report):
        st.warning(failures)


def upload_form(client: ApiClient) -> None:
    with st.form("upload", clear_on_submit=True, border=False):
        file = st.file_uploader("Arquivo PDF, TXT ou MD", type=["pdf", "txt", "md"])
        submitted = st.form_submit_button("Indexar", icon=":material/upload_file:")
    if not submitted or file is None:
        return
    with st.spinner(f"Indexando {file.name}…"):
        try:
            chunks = client.upload(file.name, file.getvalue())
        except ApiError as error:
            st.error(str(error))
            return
    st.toast(f"{file.name}: {chunks} trechos indexados.", icon=":material/check:")


def render_result(turn: view.Turn, slot: DeltaGenerator, show_sources: bool) -> None:
    """Final text (replacing the streamed tokens), status badge, notices and sources."""
    if turn.error:
        slot.error(turn.error, icon=":material/error:")
        return
    answer = turn.answer
    if answer is None:
        slot.warning("A API encerrou o stream sem enviar a resposta final.")
        return
    if unverified := turn.unverified_draft:
        # The evidence list the API sent instead repeats the sources below; the draft is the
        # useful part, so it takes the answer's place with a warning.
        with slot.container():
            st.warning(view.UNVERIFIED_WARNING, icon=":material/help:")
            st.markdown(view.answer_markdown(unverified))
    else:
        slot.markdown(view.answer_markdown(answer.text))
    if badge := view.badge(turn):
        st.badge(badge.label, icon=badge.icon, color=badge.color, help=badge.help)
    if fix := turn.citation_fix:
        st.info(fix.detail, icon=":material/build:")
    if (draft := turn.discarded_draft) and not unverified:
        with st.expander("Resposta do modelo descartada pela validação", icon=":material/undo:"):
            if note := turn.validation_note:
                st.caption(note)
            st.markdown(view.answer_markdown(draft))
    if not answer.citations:
        return
    if view.sources_hidden(answer, show_sources):
        st.caption(view.hidden_sources_label(answer))
        return
    st.caption(view.sources_heading(answer))
    expand_cited = answer.status == AnswerStatus.ANSWERED
    highlight = view.highlight_readings(turn)
    for citation in answer.citations:
        with st.expander(
            view.source_label(citation),
            expanded=citation.cited and expand_cited,
            icon=view.source_icon(citation),
        ):
            st.markdown(view.source_markdown(citation, highlight))
            st.caption(view.source_caption(citation))


def render_history(turns: list[view.Turn], show_sources: bool) -> None:
    for turn in turns:
        with st.chat_message("user"):
            st.markdown(view.escape_markdown(turn.question))
        with st.chat_message("assistant"):
            with st.status(view.summary_label(turn), state="error" if turn.error else "complete"):
                for step in turn.steps:
                    st.markdown(view.step_markdown(step))
            render_result(turn, st.empty(), show_sources)


def ask(
    client: ApiClient,
    question: str,
    options: QuestionOptions,
    show_sources: bool,
    conversation_id: str | None,
) -> view.Turn:
    turn = view.Turn(question=question)
    with st.chat_message("user"):
        st.markdown(view.escape_markdown(question))
    with st.chat_message("assistant"):
        status = st.status("Consultando o grafo…", expanded=True)
        slot = st.empty()

        def on_step(step: Step) -> None:
            status.markdown(view.step_markdown(step))
            # Without `expanded`, the update clears the field and the browser collapses the box.
            status.update(label=view.running_label(step), expanded=True)

        started = time.perf_counter()
        try:
            events = client.stream(
                question,
                top_k=options.top_k,
                grade_documents=options.grade_documents,
                validate_numbers=options.validate_numbers,
                conversation_id=conversation_id,
            )
            slot.write_stream(view.follow(events, turn, on_step))
        except ApiError as error:
            turn.error = str(error)
        turn.seconds = time.perf_counter() - started
        status.update(
            label=view.summary_label(turn),
            state="error" if turn.error else "complete",
            expanded=False,
        )
        render_result(turn, slot, show_sources)
    return turn


def conversation_for_question(config: ServiceConfig) -> str | None:
    """The open conversation, starting one on the first question; None if the API keeps none."""
    if not config.conversations:
        return None
    if not st.session_state.get(CONVERSATION):
        st.session_state[CONVERSATION] = uuid.uuid4().hex
    return str(st.session_state[CONVERSATION])


def main() -> None:
    st.set_page_config(page_title="Paper RAG", page_icon=":material/menu_book:")
    client = api_client()
    bar = sidebar(client)
    turns = [view.revive(turn) for turn in st.session_state.get("turns", [])]
    st.session_state.turns = turns

    st.title("Perguntas sobre os artigos")
    if not turns:
        st.caption(view.empty_chat_hint(bar.config))
    show_sources = bool(st.session_state.get(SHOW_SOURCES, False))
    render_history(turns, show_sources)
    options, config = bar.options, bar.config
    question = st.chat_input("Pergunte sobre os artigos indexados", disabled=options is None)
    if question and options is not None and config is not None:
        started_new = config.conversations and not st.session_state.get(CONVERSATION)
        conversation_id = conversation_for_question(config)
        turns.append(ask(client, str(question), options, show_sources, conversation_id))
        if started_new:
            # The sidebar was drawn before the question existed; draw again to list it.
            st.rerun()


main()
