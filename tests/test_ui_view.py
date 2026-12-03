import re
from dataclasses import asdict, dataclass

from paper_rag.models import (
    Answer,
    AnswerStatus,
    Citation,
    ConversationSummary,
    ConversationTurn,
    ServiceConfig,
    Step,
    SyncFailure,
    SyncReport,
)
from paper_rag.ui import view
from paper_rag.ui.client import AnswerEvent, ErrorEvent, StepEvent, TokenEvent

FIX = Step("validate", "Citação corrigida de [1] para [2], o trecho que contém 4.49.")


def citation(
    index: int = 1, *, cited: bool = True, page: int | None = 7, section: str = ""
) -> Citation:
    return Citation(
        index=index,
        chunk_id=f"doc:{index}",
        title="Deep Residual Learning",
        source="resnet.pdf",
        page=page,
        excerpt="ResNet-152 19.38 4.49",
        rank=index,
        score=0.0325,
        cited=cited,
        section=section,
    )


def answer(status: AnswerStatus, text: str = "Erro de 4,49% [2].") -> Answer:
    return Answer(text, status, (citation(1, cited=False), citation(2)), (), "erro")


def config(**overrides: object) -> ServiceConfig:
    values: dict[str, object] = {
        "generation_backend": "ollama",
        "model": "qwen2.5:1.5b-instruct",
        "grader_model": None,
        "embedding_backend": "hashing",
        "retrieval_mode": "hybrid",
        "top_k": 4,
        "grade_documents": False,
        "max_rewrites": 0,
        "validate_numbers": True,
    }
    return ServiceConfig(**(values | overrides))  # type: ignore[arg-type]


def test_follow_routes_steps_and_yields_tokens() -> None:
    turn = view.Turn("Qual o erro?")
    seen: list[str] = []
    final = answer(AnswerStatus.ANSWERED)
    events = [
        StepEvent(Step("retrieve", "4 trechos")),
        TokenEvent("Erro "),
        TokenEvent("de 4,49% [1]."),
        StepEvent(Step("generate", "ok")),
        StepEvent(FIX),
        AnswerEvent(final),
    ]

    tokens = list(view.follow(events, turn, lambda step: seen.append(step.node)))

    assert tokens == ["Erro ", "de 4,49% [1]."]
    assert seen == ["retrieve", "generate", "validate"]
    assert turn.draft == "Erro de 4,49% [1]."
    assert turn.answer is final
    assert turn.citation_fix == FIX
    assert turn.discarded_draft is None


def test_fallback_keeps_the_discarded_draft_and_its_reason() -> None:
    turn = view.Turn("Qual o erro?")
    reason = Step("validate", "Números sem suporte nos trechos citados (5.71); mostrando…")
    for event in [TokenEvent("Erro de 5,71% [1]."), StepEvent(reason)]:
        turn.apply(event)
    turn.apply(AnswerEvent(answer(AnswerStatus.FALLBACK, "Evidências mais relevantes...")))

    assert turn.discarded_draft == "Erro de 5,71% [1]."
    assert turn.validation_note == reason.detail
    assert turn.citation_fix is None


def test_error_event_is_recorded() -> None:
    turn = view.Turn("Qual o erro?")

    turn.apply(ErrorEvent("Ollama is not running"))

    assert turn.error == "Ollama is not running"
    assert view.summary_label(turn) == "Erro ao consultar a API"


def test_summary_label_counts_steps_and_flags_validation() -> None:
    turn = view.Turn("Qual o erro?", steps=[Step("retrieve", "x"), FIX], seconds=3.24)
    single = view.Turn("Oi", steps=[Step("abstain", "x")])
    dropped = view.Turn("Oi", steps=[Step("validate", "x")], draft="5,71% [1].")
    dropped.answer = answer(AnswerStatus.FALLBACK)

    assert view.summary_label(turn) == "2 passos em 3,2 s · citação corrigida"
    assert view.summary_label(single) == "1 passo"
    assert view.summary_label(dropped) == "1 passo · resposta descartada"


def test_step_markdown_highlights_citation_fixes_and_escapes() -> None:
    assert view.step_markdown(FIX).startswith(":material/build: **Validação:** Citação corrigida")
    assert r"\[1\]" in view.step_markdown(FIX)
    assert view.step_markdown(Step("custom", "$5")) == r":material/check: **custom:** \$5"
    assert view.running_label(Step("retrieve", "x")) == "Busca concluída…"


def test_source_labels_show_page_and_citation() -> None:
    assert view.source_label(citation(2)) == "[2] Deep Residual Learning, p. 7 · citada"
    assert view.source_label(citation(1, cited=False, page=None)) == "[1] Deep Residual Learning"
    assert view.source_label(citation(3, section="4.1. ImageNet *Classification*")) == (
        r"[3] Deep Residual Learning, p. 7 · 4.1. ImageNet \*Classification\* · citada"
    )
    assert view.source_icon(citation(1, cited=False)) == ":material/description:"
    assert view.sources_heading(answer(AnswerStatus.ANSWERED)) == "Fontes"
    assert view.sources_heading(answer(AnswerStatus.FALLBACK)) == "Trechos recuperados"
    assert view.format_score(0.0325) == "0,0325"


def test_only_verified_answers_hide_their_sources() -> None:
    verified = answer(AnswerStatus.ANSWERED)

    assert view.sources_hidden(verified, show_sources=False)
    assert not view.sources_hidden(verified, show_sources=True)
    for status in (AnswerStatus.FALLBACK, AnswerStatus.EXTRACTIVE, AnswerStatus.ABSTAINED):
        assert not view.sources_hidden(answer(status), show_sources=False)
    assert not view.sources_hidden(Answer("Oi [1].", AnswerStatus.ANSWERED, (), (), "oi"), False)
    assert view.hidden_sources_label(verified).startswith("2 fontes ocultas · ligue")
    single = Answer("Erro [1].", AnswerStatus.ANSWERED, (citation(1),), (), "erro")
    assert view.hidden_sources_label(single).startswith("1 fonte oculta · ")


def test_paper_count_and_model_descriptions() -> None:
    assert view.paper_count(34, "data/artigos") == ":material/folder: 34 artigos indexados"
    assert view.paper_count(0, "data/artigos") == ":material/folder: Nenhum artigo indexado"
    assert view.paper_count(1, None) == ":material/library_books: 1 artigo indexado"
    assert view.paper_count(3, None) == ":material/library_books: 3 artigos indexados"
    assert view.paper_count(0, None) == ":material/library_books: Nenhum artigo indexado"
    assert "`data/artigos`" in view.empty_papers_hint("data/artigos")
    assert "Adicionar artigo" in view.empty_papers_hint(None)
    assert view.model_lines(config(grader_model="qwen2.5:7b-instruct")) == [
        "Geração: **ollama** · `qwen2.5:1.5b-instruct`",
        "Avaliador (grade): `qwen2.5:7b-instruct`",
        "Busca: hybrid · embeddings hashing",
        "Leitura de PDF: pypdf",
    ]
    assert view.model_lines(config(generation_backend="extractive", model=None))[0] == (
        "Geração: **extractive** (sem LLM)"
    )
    assert view.model_lines(config(pdf_parser="docling"))[-1] == (
        "Leitura de PDF: docling · sem bibliografia no índice"
    )
    assert view.model_lines(config(pdf_parser="docling", index_references=True))[-1] == (
        "Leitura de PDF: docling"
    )


def test_sync_messages_count_what_changed_and_list_failures() -> None:
    report = SyncReport("papers", added=("a.pdf",), unchanged=("b.pdf", "c.pdf"), removed=("d",))
    failed = SyncReport("papers", failed=(SyncFailure("x_1.pdf", "bad"),))

    assert view.sync_summary(report) == "Pasta sincronizada: 1 novo, 1 removido, 2 sem mudança."
    assert view.sync_summary(SyncReport("papers")) == "Pasta sincronizada: nenhum arquivo."
    assert view.sync_failures(report) is None
    assert view.sync_failures(failed) == "Não consegui ler 1 arquivo:\n- x\\_1.pdf: bad"
    assert "`papers`" in view.sync_help("papers")


def test_grade_warning_only_when_the_generator_grades() -> None:
    assert "RAG_GRADER_MODEL" in (view.grade_warning(config()) or "")
    assert view.grade_warning(config(grader_model="qwen2.5:7b-instruct")) is None
    assert view.grade_warning(config(model=None)) is None


def test_markdown_helpers_keep_lines_and_avoid_latex() -> None:
    assert view.excerpt_markdown("Table 3\nResNet-152 *19.38*\n") == (
        "Table 3  \nResNet-152 \\*19.38\\*"
    )
    assert view.excerpt_markdown("1. Introduction\n- item\n2) x\n12.5 error") == (
        "1\\. Introduction  \n\\- item  \n2\\) x  \n12.5 error"
    )
    assert view.answer_markdown("Custa $5 e $6 [1].") == r"Custa \$5 e \$6 [1]."
    assert view.format_seconds(14.66) == "14,7 s"


def test_sources_show_the_whole_chunk_with_claimed_numbers_marked() -> None:
    table = "ResNet-101 21.75 6.05\nResNet-152 21.43 5.71\n1. Introduction"
    whole = Citation(**(asdict(citation()) | {"text": table}))
    turn = view.Turn("Erro top-5 do ResNet-152?")
    turn.apply(AnswerEvent(answer(AnswerStatus.ANSWERED, "O ResNet-152 chega a 5,71% [2].")))

    highlight = view.highlight_readings(turn)

    assert highlight == {5.71}
    assert view.source_markdown(whole, highlight) == (
        "ResNet-101 21.75 6.05  \n"
        "ResNet-152 21.43 :orange-background[**5.71**]  \n"
        "1\\. Introduction"
    )
    assert view.source_markdown(citation()) == "ResNet-152 19.38 4.49"


def test_marks_keep_table_spacing_and_skip_unchecked_answers() -> None:
    fallback = view.Turn("Erro?", answer=answer(AnswerStatus.FALLBACK, "Evidências: 5.71"))

    assert view.excerpt_markdown("plain 28.54 10.02", {28.54}) == (
        "plain :orange-background[**28.54**] 10.02"
    )
    assert view.highlight_readings(fallback) == set()
    assert view.highlight_readings(view.Turn("Erro?")) == set()


def test_uncited_draft_is_shown_as_unverified() -> None:
    uncited = Step("validate", "Citações ausentes ou inválidas; mostrando evidências.")
    turn = view.Turn("Erro top-5 do ResNet-152?", steps=[uncited], draft="Chega a 5,71%.")
    turn.answer = answer(AnswerStatus.FALLBACK, "Evidências mais relevantes encontradas: ...")
    numbers = view.Turn("Erro?", steps=[Step("validate", "Números sem suporte (5.71)")])
    numbers.draft, numbers.answer = "Chega a 5,71% [1].", turn.answer

    assert turn.unverified_draft == "Chega a 5,71%."
    assert view.badge(turn) == view.UNVERIFIED_BADGE
    assert view.summary_label(turn) == "1 passo · resposta não verificada"
    assert view.highlight_readings(turn) == set()
    assert numbers.unverified_draft is None
    assert view.badge(numbers) == view.STATUS_BADGES[AnswerStatus.FALLBACK]
    assert view.highlight_readings(numbers) == set()
    assert view.badge(view.Turn("Erro?")) is None


def test_revive_rebuilds_turns_of_a_reloaded_class() -> None:
    @dataclass
    class OldTurn:
        question: str
        steps: list[Step]
        draft: str
        answer: Answer | None
        error: str | None
        seconds: float | None

    old = OldTurn("Erro?", [FIX], "", None, None, 1.0)
    current = view.Turn("Erro?")

    revived = view.revive(old)

    assert isinstance(revived, view.Turn)
    assert revived.citation_fix == FIX
    assert view.revive(current) is current


def test_source_caption_shows_where_a_reranked_chunk_came_from() -> None:
    reranked = Citation(**(asdict(citation()) | {"search_rank": 7, "rerank_score": 7.346}))

    assert view.source_caption(citation()) == "resnet.pdf · posição 1 na busca · RRF 0,0325"
    assert view.source_caption(reranked) == (
        "resnet.pdf · posição 1 após reordenar (7ª na busca) · nota 7,35"
    )


def test_model_lines_name_the_reranker() -> None:
    lines = view.model_lines(config(rerank_model="org/cross-encoder", candidate_k=20))

    assert "Reordenação: `org/cross-encoder` (20 candidatos)" in lines
    assert not any(line.startswith("Reordenação") for line in view.model_lines(config()))
    assert view.step_title("rerank") == "Reordenação"


def summary(title: str, turns: int = 3) -> ConversationSummary:
    return ConversationSummary("c1", title, turns, "2026-12-02T17:05:00+00:00")


def test_conversation_rows_are_short_with_details_on_hover() -> None:
    long = summary("Qual é o erro top-5 do ResNet-152 como modelo único na validação?")

    label = view.conversation_label(long)
    assert label.endswith("…") and len(label) == view.CONVERSATION_LABEL_CHARS
    assert view.conversation_label(summary("E o *top-1*?")) == "E o \\*top-1\\*?"
    assert re.fullmatch(
        r"Qual é o erro top-5 do ResNet-152 como modelo único na validação\?  \n"
        r"3 perguntas · \d\d/12 \d\d:05",
        view.conversation_help(long),
    )
    assert "1 pergunta ·" in view.conversation_help(summary("Q?", turns=1))
    assert view.more_label(1) == "Ver mais (1 anterior)"
    assert view.more_label(5) == "Ver mais (5 anteriores)"


def test_conversation_texts_explain_the_list_and_the_memory() -> None:
    memory = config(conversations=True, contextualize=True)
    no_memory = config(conversations=True, contextualize=False)

    explained = view.conversations_help(memory, 20)
    assert "continuam aqui depois de reiniciar" in explained
    assert "20 mais recentes" in explained and "Nada é apagado sozinho" in explained
    assert "“e o top-1?”" in explained and "Contexto da conversa" in explained
    assert "memória está desligada" in view.conversations_help(no_memory, 20)
    assert view.memory_line(memory) == (
        "Memória: perguntas de continuação reescritas com as últimas 3 trocas"
    )
    assert view.memory_line(no_memory) == (
        "Memória: desligada (cada pergunta é buscada como foi escrita)"
    )
    assert view.memory_line(config()) is None  # the API keeps no conversations
    assert "“e o top-1?”" in view.empty_chat_hint(memory)
    assert "top-1" not in view.empty_chat_hint(no_memory)
    assert "top-1" not in view.empty_chat_hint(None)
    assert view.step_title("contextualize") == "Contexto da conversa"


def test_saved_turn_is_drawn_like_one_just_asked() -> None:
    steps = (Step("retrieve", "4 trechos"), Step("validate", "Números sem suporte (21)."))
    saved = Answer("Evidências…", AnswerStatus.FALLBACK, (citation(),), steps, "erro")
    turn = view.saved_turn(
        ConversationTurn("E o top-1?", saved.to_dict(), draft="O erro é 21% [1].")
    )

    assert turn.question == "E o top-1?"
    assert turn.steps == list(steps)
    assert turn.answer == saved
    assert turn.discarded_draft == "O erro é 21% [1]."
    assert turn.seconds is None
    assert view.summary_label(turn) == "2 passos · resposta descartada"
