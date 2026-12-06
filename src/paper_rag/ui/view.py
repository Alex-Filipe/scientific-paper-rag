"""Presentation logic of the chat screen, free of Streamlit so it can be unit tested."""

import re
from collections.abc import Callable, Iterable, Iterator, Set
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import Literal

from paper_rag.models import (
    Answer,
    AnswerStatus,
    Citation,
    ConversationSummary,
    ConversationTurn,
    ServiceConfig,
    Step,
    SyncReport,
)
from paper_rag.numbers import NUMBER, claimed_readings, number_readings
from paper_rag.ui.client import (
    AnswerEvent,
    ErrorEvent,
    StepEvent,
    StreamEvent,
    TokenEvent,
    answer_from_dict,
)

MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~$])")
LIST_MARKER = re.compile(r"^(\s*)(\d+)([.)])(?=\s)|^(\s*)([-+])(?=\s)")
BadgeColor = Literal["green", "blue", "orange", "gray"]


@dataclass(frozen=True, slots=True)
class Badge:
    label: str
    color: BadgeColor
    icon: str
    help: str


STATUS_BADGES = {
    AnswerStatus.ANSWERED: Badge(
        "respondida",
        "green",
        ":material/check_circle:",
        "Resposta do modelo com citações e números conferidos pelo nó validate.",
    ),
    AnswerStatus.EXTRACTIVE: Badge(
        "extrativa",
        "blue",
        ":material/format_list_bulleted:",
        "Sem LLM configurado: a resposta lista os trechos recuperados.",
    ),
    AnswerStatus.FALLBACK: Badge(
        "fallback",
        "orange",
        ":material/warning:",
        "A validação descartou a resposta do modelo; os trechos aparecem no lugar dela.",
    ),
    AnswerStatus.ABSTAINED: Badge(
        "abstenção",
        "gray",
        ":material/block:",
        "Não há evidência suficiente nos artigos indexados.",
    ),
}

UNVERIFIED_BADGE = Badge(
    "não verificada",
    "orange",
    ":material/help:",
    "O modelo não citou os trechos, então a validação não conferiu a resposta; confira nas fontes.",
)
UNVERIFIED_WARNING = (
    "Resposta não verificada: o modelo não citou os trechos, então a validação não conferiu nem "
    "as fontes nem os números. Confira nos trechos recuperados abaixo."
)
MISSING_CITATIONS = "Citações ausentes"
"""Start of the `validate` detail when the draft has no valid `[n]` (see `graph.validate`)."""

STEP_TITLES = {
    "contextualize": "Contexto da conversa",
    "retrieve": "Busca",
    "rerank": "Reordenação",
    "grade": "Avaliação dos trechos",
    "rewrite": "Reescrita da pergunta",
    "generate": "Geração",
    "validate": "Validação",
    "abstain": "Abstenção",
}


@dataclass(slots=True)
class Turn:
    """One question and everything its stream produced, kept to redraw the chat history."""

    question: str
    steps: list[Step] = field(default_factory=list)
    draft: str = ""
    """Tokens of the `generate` node, streamed before validation."""
    answer: Answer | None = None
    error: str | None = None
    seconds: float | None = None

    def apply(self, event: StreamEvent) -> str:
        """Record one event; returns the token text to show (empty for other events)."""
        if isinstance(event, StepEvent):
            self.steps.append(event.step)
        elif isinstance(event, TokenEvent):
            self.draft += event.text
            return event.text
        elif isinstance(event, AnswerEvent):
            self.answer = event.answer
        elif isinstance(event, ErrorEvent):
            self.error = event.detail
        return ""

    @property
    def citation_fix(self) -> Step | None:
        """The `validate` step that re-cited the answer to another chunk, if any."""
        return next((step for step in self.steps if is_citation_fix(step)), None)

    @property
    def discarded_draft(self) -> str | None:
        """The model's draft when validation replaced it with the evidence (`fallback`)."""
        if self.answer is None or self.answer.status != AnswerStatus.FALLBACK:
            return None
        return self.draft.strip() or None

    @property
    def validation_note(self) -> str | None:
        """Why the draft fell back, from the `validate` step."""
        if self.discarded_draft is None:
            return None
        return next((step.detail for step in self.steps if step.node == "validate"), None)

    @property
    def unverified_draft(self) -> str | None:
        """The draft of a fallback caused only by missing citations, shown flagged as unverified.

        Such a draft is often a faithful paraphrase that forgot its `[n]`, and the evidence shown
        instead is no better. A draft rejected for unsupported numbers stays hidden: it is wrong.
        """
        note = self.validation_note
        return self.discarded_draft if note and note.startswith(MISSING_CITATIONS) else None


def saved_turn(turn: ConversationTurn) -> Turn:
    """A turn of a conversation kept by the API, drawn like one just asked (without the time)."""
    answer = answer_from_dict(turn.answer)
    return Turn(question=turn.question, steps=list(answer.steps), draft=turn.draft, answer=answer)


def revive(turn: object) -> Turn:
    """A turn kept in the session, rebuilt with the current `Turn` class if it is an old one.

    Streamlit reloads `paper_rag.ui` when a file changes; turns stored before that are instances
    of the previous class and would miss any property added since.
    """
    if isinstance(turn, Turn):
        return turn
    return Turn(**{item.name: getattr(turn, item.name) for item in fields(Turn)})


def follow(
    events: Iterable[StreamEvent], turn: Turn, on_step: Callable[[Step], None]
) -> Iterator[str]:
    """Feed `events` into `turn`, call `on_step` for each step and yield the token text.

    This is the generator `st.write_stream` consumes: steps go to the status box as they
    arrive, tokens to the answer area; the final `answer` event replaces the tokens afterwards.
    """
    for event in events:
        text = turn.apply(event)
        if isinstance(event, StepEvent):
            on_step(event.step)
        if text:
            yield text


def is_citation_fix(step: Step) -> bool:
    return step.node == "validate" and step.detail.startswith("Citação corrigida")


def step_title(node: str) -> str:
    return STEP_TITLES.get(node, node)


def step_markdown(step: Step) -> str:
    icon = ":material/build:" if is_citation_fix(step) else ":material/check:"
    return f"{icon} **{step_title(step.node)}:** {escape_markdown(step.detail)}"


def summary_label(turn: Turn) -> str:
    """Label of the closed status box, e.g. `4 passos em 3,2 s · citação corrigida`."""
    if turn.error:
        return "Erro ao consultar a API"
    label = f"{len(turn.steps)} passo{'s' if len(turn.steps) != 1 else ''}"
    if turn.seconds is not None:
        label += f" em {format_seconds(turn.seconds)}"
    if turn.citation_fix is not None:
        label += " · citação corrigida"
    elif turn.unverified_draft is not None:
        label += " · resposta não verificada"
    elif turn.discarded_draft is not None:
        label += " · resposta descartada"
    return label


def running_label(step: Step) -> str:
    return f"{step_title(step.node)} concluída…"


def format_seconds(seconds: float) -> str:
    return f"{seconds:.1f}".replace(".", ",") + " s"


def format_score(score: float) -> str:
    return f"{score:.4f}".replace(".", ",")


def source_label(citation: Citation) -> str:
    page = f", p. {citation.page}" if citation.page is not None else ""
    section = f" · {escape_markdown(citation.section)}" if citation.section else ""
    cited = " · citada" if citation.cited else ""
    return f"[{citation.index}] {escape_markdown(citation.title)}{page}{section}{cited}"


def source_caption(citation: Citation) -> str:
    """Where the chunk came from and its score, e.g. `posição 1 (7ª na busca) · nota 7,35`."""
    if citation.search_rank is None or citation.rerank_score is None:
        return (
            f"{citation.source} · posição {citation.rank} na busca · "
            f"RRF {format_score(citation.score)}"
        )
    score = f"{citation.rerank_score:.2f}".replace(".", ",")
    return (
        f"{citation.source} · posição {citation.rank} após reordenar "
        f"({citation.search_rank}ª na busca) · nota {score}"
    )


def source_icon(citation: Citation) -> str:
    return ":material/bookmark:" if citation.cited else ":material/description:"


def sources_heading(answer: Answer) -> str:
    # Equality, not identity: turns kept in the session survive Streamlit's module reloads.
    return "Fontes" if answer.status == AnswerStatus.ANSWERED else "Trechos recuperados"


def sources_hidden(answer: Answer, show_sources: bool) -> bool:
    """Hide the chunks of a verified answer unless the reader asks for them.

    Only `answered` keeps just its `[n]`: in the other statuses the chunks are the evidence itself
    or what the reader is told to check (fallback, unverified draft, extractive mode).
    """
    return not show_sources and answer.status == AnswerStatus.ANSWERED and bool(answer.citations)


def hidden_sources_label(answer: Answer) -> str:
    count = len(answer.citations)
    noun = "fonte oculta" if count == 1 else "fontes ocultas"
    return f"{count} {noun} · ligue “Mostrar fontes” em “Ajustes da resposta” para ver os trechos"


def paper_count(count: int, folder: str | None) -> str:
    """`34 artigos indexados`: the papers the chat answers from.

    It does not say "na pasta": the index may also hold uploads and copies synced from another
    folder, and those answer questions too.
    """
    icon = ":material/folder:" if folder else ":material/library_books:"
    if not count:
        return f"{icon} Nenhum artigo indexado"
    return f"{icon} {count} {'artigo indexado' if count == 1 else 'artigos indexados'}"


def empty_papers_hint(folder: str | None) -> str:
    if folder:
        return f"Coloque PDFs em `{folder}` e clique em :material/sync: para indexar."
    return "Envie um PDF em “Adicionar artigo”."


def sync_help(folder: str) -> str:
    return (
        f"Sincronizar agora a pasta `{folder}` (a API também sincroniza ao subir): indexa os "
        "arquivos novos ou alterados, pula os que não mudaram e tira do índice os que saíram."
    )


def sync_summary(report: SyncReport) -> str:
    counts = (
        (len(report.added), "novo", "novos"),
        (len(report.updated), "atualizado", "atualizados"),
        (len(report.removed), "removido", "removidos"),
        (len(report.unchanged), "sem mudança", "sem mudança"),
    )
    parts = [f"{count} {one if count == 1 else many}" for count, one, many in counts if count]
    return "Pasta sincronizada: " + (", ".join(parts) if parts else "nenhum arquivo") + "."


def sync_failures(report: SyncReport) -> str | None:
    if not report.failed:
        return None
    lines = "\n".join(
        f"- {escape_markdown(failure.source)}: {escape_markdown(failure.error)}"
        for failure in report.failed
    )
    files = "arquivo" if len(report.failed) == 1 else "arquivos"
    return f"Não consegui ler {len(report.failed)} {files}:\n{lines}"


def model_lines(config: ServiceConfig) -> list[str]:
    if config.model is None:
        lines = [f"Geração: **{config.generation_backend}** (sem LLM)"]
    else:
        lines = [f"Geração: **{config.generation_backend}** · `{config.model}`"]
        if config.grader_model:
            lines.append(f"Avaliador (grade): `{config.grader_model}`")
    header = " · artigo e seção em cada trecho" if config.chunk_header else ""
    lines.append(f"Busca: {config.retrieval_mode} · embeddings {config.embedding_backend}{header}")
    if config.rerank_model:
        lines.append(f"Reordenação: `{config.rerank_model}` ({config.candidate_k} candidatos)")
    references = "" if config.index_references else " · sem bibliografia no índice"
    sections = references if config.pdf_parser != "pypdf" else ""
    lines.append(f"Leitura de PDF: {config.pdf_parser}{sections}")
    return lines


CONVERSATION_LABEL_CHARS = 28


def conversations_help(config: ServiceConfig, page: int) -> str:
    """The tooltip of the “Conversas” heading: where they live, the limit, and the memory."""
    memory = (
        "Dentro de uma conversa, perguntas de continuação, como “e o top-1?”, são reescritas com "
        "as últimas trocas antes da busca; o passo “Contexto da conversa” mostra a reescrita."
        if config.contextualize
        else "A memória está desligada (sem LLM ou `RAG_CONTEXTUALIZE=false`): cada pergunta é "
        "buscada como foi escrita, então repita o assunto nas perguntas de continuação."
    )
    return (
        "As conversas ficam guardadas pela API e continuam aqui depois de reiniciar. A lista "
        f"mostra as {page} mais recentes; “Ver mais” traz as anteriores. Nada é apagado sozinho: "
        f"use :material/delete: ao lado de uma conversa para apagá-la. {memory}"
    )


def empty_chat_hint(config: ServiceConfig | None) -> str:
    hint = (
        "As respostas citam os trechos como [1], [2]…; os passos do grafo aparecem enquanto a "
        "resposta é gerada."
    )
    if config is not None and config.conversations and config.contextualize:
        hint += " Dá para continuar a pergunta anterior, como em “e o top-1?”."
    return hint


def memory_line(config: ServiceConfig) -> str | None:
    """The “Sobre o sistema” line on the conversation memory; None without conversations."""
    if not config.conversations:
        return None
    if config.contextualize:
        return "Memória: perguntas de continuação reescritas com as últimas 3 trocas"
    return "Memória: desligada (cada pergunta é buscada como foi escrita)"


def conversation_label(summary: ConversationSummary) -> str:
    title = summary.title
    if len(title) > CONVERSATION_LABEL_CHARS:
        title = title[: CONVERSATION_LABEL_CHARS - 1].rstrip() + "…"
    return escape_markdown(title)


def conversation_help(summary: ConversationSummary) -> str:
    """`3 perguntas · 02/12 14:05` (local time), the full title before it."""
    count = f"{summary.turns} pergunta{'s' if summary.turns != 1 else ''}"
    try:
        when = datetime.fromisoformat(summary.updated_at).astimezone().strftime("%d/%m %H:%M")
    except ValueError:
        when = summary.updated_at
    return f"{escape_markdown(summary.title)}  \n{count} · {when}"


def more_label(hidden: int) -> str:
    return f"Ver mais ({hidden} anterior{'es' if hidden != 1 else ''})"


def grade_warning(config: ServiceConfig) -> str | None:
    """Warn when grading would reuse the small generator, which the evaluation advised against."""
    if config.model is None or config.grader_model:
        return None
    return (
        f"O grade vai usar o próprio `{config.model}`. Com o 1,5B ele troca acertos por "
        "abstenções; prefira `RAG_GRADER_MODEL=qwen2.5:7b-instruct` ao subir a API."
    )


def escape_markdown(text: str) -> str:
    return MARKDOWN_SPECIAL.sub(r"\\\1", text)


def answer_markdown(text: str) -> str:
    """Model text keeps its Markdown, but `$` must not turn into LaTeX."""
    return text.replace("$", r"\$")


def badge(turn: Turn) -> Badge | None:
    if turn.answer is None:
        return None
    return UNVERIFIED_BADGE if turn.unverified_draft else STATUS_BADGES[turn.answer.status]


def highlight_readings(turn: Turn) -> set[float]:
    """Numbers to mark in the sources: the ones an accepted answer adds to the question.

    These are the numbers the `validate` node looked for in the cited chunks, so marking them
    lets the reader check the support without hunting through a table. Unverified drafts get
    none: in practice their numbers were figure and equation references (`Fig. 3`, `Eqn.(1)`).
    """
    if turn.answer is None or turn.answer.status != AnswerStatus.ANSWERED:
        return set()
    return claimed_readings(turn.answer.text, turn.question)


def source_markdown(citation: Citation, highlight: Set[float] = frozenset()) -> str:
    """The whole chunk (older APIs only send the excerpt), with the given numbers marked."""
    return excerpt_markdown(citation.text or citation.excerpt, highlight)


def excerpt_markdown(text: str, highlight: Set[float] = frozenset()) -> str:
    """Chunk text as Markdown with its line breaks (table rows) kept and no accidental lists."""
    return "  \n".join(_escape_line(line, highlight) for line in text.strip().splitlines())


def _escape_line(line: str, highlight: Set[float]) -> str:
    escaped = LIST_MARKER.sub(
        lambda match: (
            f"{match[1]}{match[2]}\\{match[3]}" if match[2] else f"{match[4]}\\{match[5]}"
        ),
        escape_markdown(line),
    )
    if not highlight:
        return escaped
    # Escaping never touches digits, dots or commas, so numbers survive it intact.
    return NUMBER.sub(lambda match: _mark(match[0], highlight), escaped)


def _mark(token: str, highlight: Set[float]) -> str:
    if not number_readings(token) & highlight:
        return token
    number = token.rstrip()  # NUMBER may swallow the space before the next table cell
    return f":orange-background[**{number}**]{token[len(number) :]}"
