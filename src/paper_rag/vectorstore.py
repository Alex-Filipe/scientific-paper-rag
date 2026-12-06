import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from paper_rag.documents import search_text, strip_search_header


def collection_name_for(embedding_space: str) -> str:
    """Each embedding space gets its own collection, so incompatible vectors never mix."""
    return "chunks-" + hashlib.sha1(embedding_space.encode()).hexdigest()[:12]


class ChunkIndex:
    """Persistent Chroma collection holding the chunks of one embedding space.

    Chunks with a `search_header` are stored (and embedded) as `search_text`, header line
    first; every read gives back the chunk's own text.
    """

    def __init__(self, directory: Path, embeddings: Embeddings, embedding_space: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.embedding_space = embedding_space
        self.store = Chroma(
            collection_name=collection_name_for(embedding_space),
            embedding_function=embeddings,
            persist_directory=str(directory),
            client_settings=ChromaSettings(anonymized_telemetry=False),
            collection_metadata={"embedding_space": embedding_space},
            collection_configuration={"hnsw": {"space": "cosine"}},
        )

    def replace_document(self, document_id: str, chunks: Sequence[Document]) -> None:
        """Drop every chunk of a document before adding its new version (no orphans)."""
        self.store.delete(where={"document_id": document_id})
        if chunks:
            self.store.add_documents(
                [
                    Document(page_content=search_text(chunk), metadata=chunk.metadata, id=chunk.id)
                    for chunk in chunks
                ],
                ids=[str(chunk.metadata["chunk_id"]) for chunk in chunks],
            )

    def delete_document(self, document_id: str) -> None:
        self.store.delete(where={"document_id": document_id})

    def all_chunks(self) -> list[Document]:
        stored = self.store.get(include=["documents", "metadatas"])
        return [
            strip_search_header(
                Document(page_content=text, metadata=dict(metadata or {}), id=chunk_id)
            )
            for chunk_id, text, metadata in zip(
                stored["ids"], stored["documents"], stored["metadatas"], strict=True
            )
        ]

    def all_metadata(self) -> list[dict[str, Any]]:
        """Metadata of every chunk, without loading texts or vectors."""
        stored = self.store.get(include=["metadatas"])
        return [dict(metadata or {}) for metadata in stored["metadatas"] or []]

    def count(self) -> int:
        return len(self.store.get(include=[])["ids"])

    def as_retriever(self, k: int) -> BaseRetriever:
        return VectorRetriever(index=self, k=k)


class VectorRetriever(BaseRetriever):
    """Nearest chunks by embedding (cosine), with their own text (no search header)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: ChunkIndex
    k: int = 20

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        del run_manager
        return [
            strip_search_header(document)
            for document in self.index.store.similarity_search(query, k=self.k)
        ]
