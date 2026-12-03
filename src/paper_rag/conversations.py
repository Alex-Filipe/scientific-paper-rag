"""Conversations kept by LangGraph's SQLite checkpointer: one thread per conversation.

The checkpointer stores the graph state of each thread, `messages` included, so the history
needs no table of its own. This module adds what the checkpointer does not offer: listing the
threads, keeping only the latest checkpoint of each and reading a conversation back.
"""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from paper_rag.models import Conversation, ConversationSummary, ConversationTurn

TITLE_CHARS = 120
STATE_TYPES = [("paper_rag.models", "Step"), ("paper_rag.models", "AnswerStatus")]
"""Project types in the graph state; the serializer warns about (and will refuse) any other."""


def thread_config(conversation_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": conversation_id}}


class ConversationStore:
    """Opened on first use, so commands that never touch a conversation create no file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._saver: SqliteSaver | None = None
        self._opening = threading.Lock()

    @property
    def saver(self) -> SqliteSaver:
        with self._opening:
            if self._saver is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # The API answers in a thread pool; the saver serializes access with its lock.
                connection = sqlite3.connect(self.path, check_same_thread=False)
                saver = SqliteSaver(
                    connection, serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
                )
                saver.setup()
                self._saver = saver
            return self._saver

    def summaries(self, limit: int) -> list[ConversationSummary]:
        """The `limit` conversations with the most recent activity, newest first."""
        with self._cursor() as cursor:
            rows = cursor.execute(
                "SELECT thread_id FROM checkpoints WHERE checkpoint_ns = '' "
                "GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC LIMIT ?",
                (limit,),
            ).fetchall()
        summaries = []
        for (thread_id,) in rows:
            conversation = self.get(str(thread_id))
            if conversation is not None:
                summaries.append(conversation.summary())
        return summaries

    def count(self) -> int:
        with self._cursor() as cursor:
            row = cursor.execute(
                "SELECT COUNT(DISTINCT thread_id) FROM checkpoints WHERE checkpoint_ns = ''"
            ).fetchone()
        return int(row[0])

    def get(self, conversation_id: str) -> Conversation | None:
        saved = self.saver.get_tuple(thread_config(conversation_id))
        if saved is None:
            return None
        values: dict[str, Any] = saved.checkpoint["channel_values"]
        turns = _turns(values.get("messages", []))
        if not turns:  # a first question that failed before `remember`
            return None
        return Conversation(
            id=conversation_id,
            title=_title(turns[0].question),
            updated_at=saved.checkpoint["ts"],
            turns=tuple(turns),
        )

    def keep_latest(self, conversation_id: str) -> None:
        """Drop the older checkpoints of a conversation: no feature here goes back in time.

        The latest one holds the whole history, so keeping every checkpoint would make the file
        grow with the square of the number of questions.
        """
        with self._cursor() as cursor:
            for table in ("checkpoints", "writes"):
                cursor.execute(
                    f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_ns = '' AND "
                    "checkpoint_id < (SELECT MAX(checkpoint_id) FROM checkpoints "
                    "WHERE thread_id = ? AND checkpoint_ns = '')",
                    (conversation_id, conversation_id),
                )

    def delete(self, conversation_id: str) -> bool:
        if self.saver.get_tuple(thread_config(conversation_id)) is None:
            return False
        self.saver.delete_thread(conversation_id)
        return True

    @contextmanager
    def _cursor(self) -> Iterator[sqlite3.Cursor]:
        """A cursor on the saver's connection, under the saver's lock, committed at the end.

        The queries read the saver's own tables (`checkpoints`, `writes`): listing threads and
        pruning are not part of `BaseCheckpointSaver`, and `SqliteSaver.prune` is not implemented.
        """
        saver = self.saver
        with saver.lock:
            cursor = saver.conn.cursor()
            try:
                yield cursor
                saver.conn.commit()
            finally:
                cursor.close()


def _turns(messages: list[AnyMessage]) -> list[ConversationTurn]:
    turns: list[ConversationTurn] = []
    question: str | None = None
    for message in messages:
        if isinstance(message, HumanMessage):
            question = message.text
        elif isinstance(message, AIMessage) and question is not None:
            extra = message.additional_kwargs
            turns.append(
                ConversationTurn(
                    question=question,
                    answer=dict(extra.get("answer") or {"answer": message.text}),
                    draft=str(extra.get("draft") or ""),
                )
            )
            question = None
    return turns


def _title(question: str) -> str:
    title = " ".join(question.split())
    return title if len(title) <= TITLE_CHARS else title[: TITLE_CHARS - 1].rstrip() + "…"
