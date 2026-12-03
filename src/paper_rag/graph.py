"""Corrective RAG flow as a LangGraph state machine.

    contextualize -> retrieve -> [rerank] -> grade -> generate -> validate -> remember -> END
                                               |         \\-> remember (extractive or abstention)
                                               |  \\-> abstain -> remember
                                               \\-> rewrite -> retrieve   (at most `max_rewrites`)

Without an LLM (extractive backend) contextualizing, grading and rewriting are skipped, so the
flow is retrieve -> generate (extractive) or retrieve -> abstain. Grade and rewrite are off by
default. The rerank node exists only when a reranker is configured (off by default).

`contextualize` and `remember` are the conversation memory: compiled with a checkpointer, the
graph keeps `messages` per thread (one thread per conversation), `remember` appends each question
and answer to it, and `contextualize` rewrites a follow-up question ("e o top-1?") into one that
stands alone before the search. Compiled without one (CLI, evaluation), `messages` starts empty on
every run and `contextualize` passes the question through.
"""

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from paper_rag.generation import (
    ABSTENTION_ANSWER,
    CITATION_PATTERN,
    CONTEXTUALIZE_PROMPT,
    GRADE_PROMPT,
    REWRITE_PROMPT,
    GenerationBackend,
    answer_instructions,
    answer_prompt_for,
    cited_indexes,
    echoes_instructions,
    extractive_answer,
    format_evidence,
    format_history,
    is_abstention,
    is_usable_query,
    parse_grade,
    recitation_target,
    standalone_question,
    unsupported_numbers,
)
from paper_rag.models import Answer, AnswerStatus, Citation, Step
from paper_rag.rerank import Reranker
from paper_rag.retrieval import HybridSearch

EXCERPT_CHARS = 280
HISTORY_TURNS = 3
"""Earlier exchanges of the conversation that `contextualize` shows the model."""
STANDALONE_KEY = "standalone"
"""`additional_kwargs` key of a remembered question: the standalone version the graph searched."""


class RagState(TypedDict, total=False):
    question: str
    """The question every node works on: the standalone version after `contextualize`."""
    asked: str
    """The question as the user typed it; `remember` keeps it in the conversation."""
    top_k: int
    search_query: str
    rewrites: int
    contexts: list[Document]
    draft: str
    """The model's answer before validation."""
    answer: str
    status: AnswerStatus | None
    """None until a node settles the answer (each question of a conversation starts at None)."""
    cited: list[int]
    steps: Annotated[list[Step], operator.add]
    grade_documents: bool | None
    """Per-question override of `RagNodes.grade_documents` (None: the node's default)."""
    validate_numbers: bool | None
    """Per-question override of `RagNodes.validate_numbers` (None: the node's default)."""
    messages: Annotated[list[AnyMessage], add_messages]
    """The conversation so far: a question and an answer message per finished turn."""


@dataclass(slots=True)
class RagNodes:
    search: HybridSearch
    llm: BaseChatModel | None
    backend: GenerationBackend
    grade_documents: bool = True
    max_rewrites: int = 1
    grader: BaseChatModel | None = None
    """Model for contextualize, grade and rewrite; None uses `llm`."""
    validate_numbers: bool = True
    """Reject answers whose numbers are not in the question or the cited chunks."""
    reranker: Reranker | None = None
    """Cross-encoder that reorders the search candidates; None skips the rerank node."""
    contextualize_questions: bool = True
    """Rewrite follow-up questions with the conversation history before the search."""

    @property
    def judge(self) -> BaseChatModel:
        assert self.llm is not None
        return self.grader or self.llm

    def contextualize(self, state: RagState) -> dict[str, Any]:
        """Turn a follow-up into a standalone question, using the last exchanges.

        The first question of a conversation (and every question outside one) has no history
        and passes through without a step or an LLM call.
        """
        history = exchanges(state.get("messages", []))[-HISTORY_TURNS:]
        if not history:
            return {}
        if self.llm is None or not self.contextualize_questions:
            reason = "sem LLM" if self.llm is None else "memória desligada"
            return {"steps": [Step("contextualize", f"Pergunta usada como está ({reason}).")]}
        question = state["question"].strip()
        candidate = contextualize_question(self.judge, history, question)
        if candidate is None:
            detail = "Reescrita com o histórico inválida; mantive a pergunta."
            return {"steps": [Step("contextualize", detail)]}
        if candidate.casefold() == question.casefold():
            return {"steps": [Step("contextualize", "A pergunta já se sustenta sozinha.")]}
        return {
            "question": candidate,
            "search_query": candidate,
            "steps": [Step("contextualize", f"Pergunta reescrita com a conversa: “{candidate}”.")],
        }

    def retrieve(self, state: RagState) -> dict[str, Any]:
        query = state["search_query"]
        if self.reranker is None:
            contexts = self.search.search(query, state["top_k"])
            detail = f"Busca por “{query}”: {len(contexts)} trecho(s)."
        else:
            contexts = self.search.search(query, max(self.search.candidate_k, state["top_k"]))
            detail = f"Busca por “{query}”: {len(contexts)} candidato(s) para reordenar."
        return {"contexts": contexts, "steps": [Step("retrieve", detail)]}

    def rerank(self, state: RagState) -> dict[str, Any]:
        """Keep the `top_k` candidates the cross-encoder scores highest for the question."""
        assert self.reranker is not None
        candidates = state["contexts"]
        if not candidates:
            return {"steps": [Step("rerank", "Nenhum candidato para reordenar.")]}
        contexts = self.reranker.rerank(state["question"], candidates, state["top_k"])
        origins = ", ".join(str(context.metadata["search_rank"]) for context in contexts)
        detail = (
            f"{len(candidates)} candidato(s) reordenados; ficaram {len(contexts)}, "
            f"que estavam nas posições {origins} da busca."
        )
        return {"contexts": contexts, "steps": [Step("rerank", detail)]}

    def grade(self, state: RagState) -> dict[str, Any]:
        contexts = state["contexts"]
        if not contexts:
            return {"steps": [Step("grade", "Nenhum trecho para avaliar.")]}
        if self.llm is None or not _option(state, "grade_documents", self.grade_documents):
            return {"steps": [Step("grade", "Avaliação pulada (sem LLM ou desativada).")]}

        # Sequential calls keep replies aligned with chunks (and local servers serialize anyway).
        chain = GRADE_PROMPT | self.judge
        kept: list[Document] = []
        unreadable = 0
        for context in contexts:
            reply = chain.invoke(
                {"question": state["question"], "chunk": context.page_content[:4_000].strip()}
            )
            verdict = parse_grade(reply.text)
            if verdict is None:
                unreadable += 1
            if verdict is not False:  # an unreadable verdict keeps the chunk
                kept.append(context)
        detail = f"{len(kept)} de {len(contexts)} trecho(s) úteis."
        if unreadable:
            detail += f" {unreadable} resposta(s) ilegível(is) do avaliador; trecho(s) mantido(s)."
        return {"contexts": kept, "steps": [Step("grade", detail)]}

    def route_after_grade(self, state: RagState) -> Literal["generate", "rewrite", "abstain"]:
        if state["contexts"]:
            return "generate"
        if self.llm is not None and state.get("rewrites", 0) < self.max_rewrites:
            return "rewrite"
        return "abstain"

    def rewrite(self, state: RagState) -> dict[str, Any]:
        reply = (REWRITE_PROMPT | self.judge).invoke({"question": state["question"]})
        candidate = reply.text.strip().strip("\"'“”")
        if is_usable_query(candidate):
            new_query = candidate
            detail = f"Evidência fraca; nova consulta: “{new_query}”."
        else:
            new_query = state["question"].strip()
            detail = f"Consulta reescrita inválida (“{candidate}”); mantive a pergunta original."
        return {
            "search_query": new_query,
            "rewrites": state.get("rewrites", 0) + 1,
            "steps": [Step("rewrite", detail)],
        }

    def generate(self, state: RagState) -> dict[str, Any]:
        contexts = state["contexts"]
        if self.llm is None:
            return {
                "answer": extractive_answer(contexts),
                "status": AnswerStatus.EXTRACTIVE,
                "cited": [],
                "steps": [Step("generate", "Modo extrativo: listando as evidências.")],
            }

        reply = (answer_prompt_for(self.backend) | self.llm).invoke(
            {"question": state["question"].strip(), "evidence": format_evidence(contexts)}
        )
        text = reply.text.strip()
        if is_abstention(text):
            return {
                "answer": ABSTENTION_ANSWER,
                "status": AnswerStatus.ABSTAINED,
                "cited": [],
                "steps": [Step("generate", "O modelo se absteve por falta de evidência.")],
            }
        return {"draft": text, "steps": [Step("generate", "Resposta gerada pelo modelo.")]}

    def route_after_generate(self, state: RagState) -> Literal["validate", "remember"]:
        return "validate" if state.get("status") is None else "remember"

    def validate(self, state: RagState) -> dict[str, Any]:
        """Keep the draft only if its citations exist and its numbers come from what it cites.

        A draft citing one chunk whose numbers sit in another retrieved chunk's matching line is
        re-cited to that chunk instead of falling back. A draft that repeats the prompt's
        instructions falls back even when it carries a valid `[1]`.
        """
        draft, contexts = state["draft"], state["contexts"]
        if echoes_instructions(draft, answer_instructions(self.backend)):
            return _fallback(
                contexts, "A resposta repete as instruções do prompt; mostrando evidências."
            )
        cited = cited_indexes(draft, len(contexts))
        if cited is None:
            return _fallback(contexts, "Citações ausentes ou inválidas; mostrando evidências.")
        if _option(state, "validate_numbers", self.validate_numbers):
            sources = [contexts[index - 1].page_content for index in cited]
            missing = unsupported_numbers(draft, state["question"], sources)
            if missing:
                texts = [context.page_content for context in contexts]
                target = (
                    recitation_target(draft, state["question"], texts) if len(cited) == 1 else None
                )
                if target is None:
                    return _fallback(
                        contexts,
                        f"Números sem suporte nos trechos citados ({', '.join(missing)}); "
                        "mostrando evidências.",
                    )
                return {
                    "answer": CITATION_PATTERN.sub(f"[{target}]", draft),
                    "status": AnswerStatus.ANSWERED,
                    "cited": [target],
                    "steps": [
                        Step(
                            "validate",
                            f"Citação corrigida de {cited} para [{target}], o trecho que "
                            f"contém {', '.join(missing)}.",
                        )
                    ],
                }
        return {
            "answer": draft,
            "status": AnswerStatus.ANSWERED,
            "cited": cited,
            "steps": [Step("validate", f"Resposta com citações válidas: {cited}.")],
        }

    def abstain(self, state: RagState) -> dict[str, Any]:
        del state
        return {
            "answer": ABSTENTION_ANSWER,
            "status": AnswerStatus.ABSTAINED,
            "cited": [],
            "steps": [Step("abstain", "Sem evidência suficiente para responder.")],
        }

    def remember(self, state: RagState) -> dict[str, Any]:
        """Append the question and the full answer to the conversation (no step: no decision).

        The answer message carries what the screen needs to redraw the turn when the
        conversation is opened again: the answer as the API sends it and the model's draft.
        """
        answer = answer_from_state(state)
        asked = state.get("asked") or state["question"]
        return {
            "messages": [
                HumanMessage(asked, additional_kwargs={STANDALONE_KEY: state["question"]}),
                AIMessage(
                    answer.text,
                    additional_kwargs={"answer": answer.to_dict(), "draft": state.get("draft")},
                ),
            ]
        }


def contextualize_question(
    model: BaseChatModel, history: Sequence[tuple[str, str]], question: str
) -> str | None:
    """`question` rewritten to stand alone given the earlier (question, answer) pairs.

    None when the reply is not a usable question. Shared by the node and the evaluation.
    """
    reply = (CONTEXTUALIZE_PROMPT | model).invoke(
        {"history": format_history(history), "question": question}
    )
    return standalone_question(reply.text, [earlier for earlier, _ in history])


def exchanges(messages: list[AnyMessage]) -> list[tuple[str, str]]:
    """(question, answer) pairs of a conversation; questions in their standalone version.

    The standalone version keeps a chain of follow-ups ("e o top-1?" then "e no CIFAR?") tied to
    its subject even after the first question leaves the `HISTORY_TURNS` window.
    """
    pairs: list[tuple[str, str]] = []
    question: str | None = None
    for message in messages:
        if isinstance(message, HumanMessage):
            question = str(message.additional_kwargs.get(STANDALONE_KEY) or message.text)
        elif isinstance(message, AIMessage) and question is not None:
            pairs.append((question, message.text))
            question = None
    return pairs


def answer_from_state(state: RagState | dict[str, Any]) -> Answer:
    contexts: list[Document] = state.get("contexts") or []
    cited = set(state.get("cited") or [])
    citations = tuple(
        Citation(
            index=index,
            chunk_id=str(context.metadata.get("chunk_id", context.id or "")),
            title=str(context.metadata.get("document_title", "")),
            source=str(context.metadata.get("source", "")),
            page=_optional_int(context.metadata.get("page")),
            excerpt=context.page_content[:EXCERPT_CHARS],
            rank=int(context.metadata.get("rank", index)),
            score=float(context.metadata.get("score", 0.0)),
            cited=index in cited,
            text=context.page_content,
            section=str(context.metadata.get("section", "")),
            search_rank=_optional_int(context.metadata.get("search_rank")),
            rerank_score=_optional_float(context.metadata.get("rerank_score")),
        )
        for index, context in enumerate(contexts, start=1)
    )
    steps: list[Step] = state.get("steps") or []
    return Answer(
        text=str(state.get("answer") or ""),
        status=AnswerStatus(state.get("status") or AnswerStatus.ABSTAINED),
        citations=citations,
        steps=tuple(steps),
        search_query=str(state.get("search_query") or ""),
    )


OptionKey = Literal["grade_documents", "validate_numbers"]


def _option(state: RagState, key: OptionKey, default: bool) -> bool:
    value = state.get(key)
    return default if value is None else value


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _optional_float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _fallback(contexts: list[Document], detail: str) -> dict[str, Any]:
    return {
        "answer": extractive_answer(contexts),
        "status": AnswerStatus.FALLBACK,
        "cited": [],
        "steps": [Step("validate", detail)],
    }


def build_graph(nodes: RagNodes) -> CompiledStateGraph[RagState, None, RagState, RagState]:
    """The graph without a checkpointer; `RagService` compiles its builder again with one."""
    graph = StateGraph(RagState)
    graph.add_node("contextualize", nodes.contextualize)
    graph.add_node("retrieve", nodes.retrieve)
    if nodes.reranker is not None:
        graph.add_node("rerank", nodes.rerank)
    graph.add_node("grade", nodes.grade)
    graph.add_node("rewrite", nodes.rewrite)
    graph.add_node("generate", nodes.generate)
    graph.add_node("validate", nodes.validate)
    graph.add_node("abstain", nodes.abstain)
    graph.add_node("remember", nodes.remember)

    graph.add_edge(START, "contextualize")
    graph.add_edge("contextualize", "retrieve")
    if nodes.reranker is not None:
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "grade")
    else:
        graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", nodes.route_after_grade)
    graph.add_edge("rewrite", "retrieve")
    graph.add_conditional_edges("generate", nodes.route_after_generate)
    graph.add_edge("validate", "remember")
    graph.add_edge("abstain", "remember")
    graph.add_edge("remember", END)
    return graph.compile()
