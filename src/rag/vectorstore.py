import chromadb
import numpy as np

from pathlib  import Path
from langchain_core.documents import Document



ROOT = Path(__file__).resolve().parents[2]

PERSIST_DIR = ROOT / "artifacts" / "chroma_store"


class VectorStore:
    def __init__(self, persist_dir:Path = PERSIST_DIR,collection_name:str="agrihelp"):
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            configuration={
                "hnsw":{
                    "space":"cosine"
                }
            }
        )


    def add_documents(self,chunks:list[Document],embeddings:np.ndarray):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings count mismatch")

        ids = [
            f"chunk_{chunk.metadata['chunk_id']}"
            for chunk in chunks
        ]

        documents = [
            chunk.page_content
            for chunk in chunks
        ]

        metadatas = [
            chunk.metadata
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas
        )

        print(f"total chunks stored : {self.collection.count()}")


    def search(self,query_embedding:np.ndarray,crop:str | None = None,top_k:int = 5):

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where={"crop":crop} if crop else None,
            include=["documents","metadatas","distances"]
        )

        return results

    def count(self) -> int:
        return self.collection.count()


    


if __name__ == "__main__":

    from chunking import (
        load_documents,
        chunk_documents,
        DATA_PATH
    )

    from embeddings import EmbeddingPipeline

    store = VectorStore()

    pipeline = EmbeddingPipeline()

    if store.count() == 0:

        print("Building vector database...")

        documents = load_documents(DATA_PATH)

        chunks = chunk_documents(documents)

        embeddings = pipeline.embed_docs(chunks)

        store.add_documents(chunks, embeddings)

    else:
        print("Existing vector database loaded.")

    print("Total chunks:", store.count())

    query = "How frequently should I irrigate papaya?"

    query_embedding = pipeline.embed_query(query)

    results = store.search(
        query_embedding=query_embedding,
        crop="papaya",
        top_k=5
    )

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print("Chunk ID:", results["ids"][0][i])
        print("Similarity:", round(1 - distance, 4))
        print("Crop:", metadata["crop"])
        print("Page:", metadata["pdf_page"])
        print("Content:", document[:500])
        print("-" * 50)