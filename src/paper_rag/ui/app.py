"""Streamlit chat screen: `paper-rag ui` (or `streamlit run src/paper_rag/ui/app.py`).

Talks only to the HTTP API (`paper-rag serve`), whose address comes from `PAPER_RAG_API_URL`.
"""

import os
import time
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


@dataclass(frozen=True, slots=True)
class QuestionOptions:
    top_k: int
    grade_documents: bool
    validate_numbers: bool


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


def sidebar(client: ApiClient) -> QuestionOptions | None:
    """The title and "new chat" on top, then one line counting the papers; the answer settings
    and the description of the system are folded, since few people change or read them."""
    with st.sidebar:
        st.title("Paper RAG")
        if st.button("Nova conversa", icon=":material/add_comment:", width="stretch"):
            st.session_state.turns = []
        try:
            config = client.config()
        except ApiError as error:
            st.error(str(error), icon=":material/cloud_off:")
            st.caption("Suba a API em outro terminal com `paper-rag serve` e recarregue a página.")
            return None
        has_llm = config.model is not None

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
            if config.papers_dir:
                st.caption(f"Pasta de artigos: `{config.papers_dir}`")
            st.caption(f"API em {client.base_url}")
    return QuestionOptions(top_k=top_k, grade_documents=grade, validate_numbers=validate)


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
    client: ApiClient, question: str, options: QuestionOptions, show_sources: bool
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


def main() -> None:
    st.set_page_config(page_title="Paper RAG", page_icon=":material/menu_book:")
    client = api_client()
    options = sidebar(client)
    turns = [view.revive(turn) for turn in st.session_state.get("turns", [])]
    st.session_state.turns = turns

    st.title("Perguntas sobre os artigos")
    if not turns:
        st.caption(
            "As respostas citam os trechos como [1], [2]…; os passos do grafo aparecem "
            "enquanto a resposta é gerada."
        )
    show_sources = bool(st.session_state.get(SHOW_SOURCES, False))
    render_history(turns, show_sources)
    question = st.chat_input("Pergunte sobre os artigos indexados", disabled=options is None)
    if question and options is not None:
        turns.append(ask(client, str(question), options, show_sources))


main()
