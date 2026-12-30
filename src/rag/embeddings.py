import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from chunking import (load_documents,chunk_documents,DATA_PATH)


class EmbeddingPipeline:
    def __init__(self,model_name:str="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)


    def embed_docs(self,chunks:list[Document]) -> np.ndarray:
        # texts = [chunk.page_content for chunk in chunks]

        texts = [
            f"Crop: {chunk.metadata['crop']}\n"
            f"{chunk.page_content}"
            for chunk in chunks
        ]

        embeddings = self.model.encode_document(texts,batch_size=32,show_progress_bar=True,normalize_embeddings=True,convert_to_numpy=True)

        return embeddings

    def embed_query(self,query:str) -> np.ndarray :
        return self.model.encode_query(
            query,normalize_embeddings=True,convert_to_numpy=True
        )



if __name__ == "__main__":

    documents = load_documents(DATA_PATH)
    chunks = chunk_documents(documents)

    pipeline = EmbeddingPipeline()

    embeddings = pipeline.embed_docs(chunks)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)

    print("Vector magnitude:",
          np.linalg.norm(embeddings[0]))

    query = "How frequently should I irrigate papaya?"

    query_embedding = pipeline.embed_query(query)

    print("Query shape:", query_embedding.shape)

    scores = embeddings @ query_embedding

    top_indices = np.argsort(scores)[::-1][:5]

    # for idx in top_indices:
    #     print("Score:", scores[idx])
    #     print("Crop:", chunks[idx].metadata["crop"])
    #     print("Content:", chunks[idx].page_content[:300])
    #     print("-" * 50)

    # keywords = ["irrigation", "irrigate", "watering"]

    # for idx, chunk in enumerate(chunks):

    #     if chunk.metadata["crop"] != "papaya":
    #         continue

    #     if any(word in chunk.page_content.lower()
    #         for word in keywords):

    #         print("Chunk ID:", idx)
    #         print("Similarity:", scores[idx])
    #         print("Page:", chunk.metadata["pdf_page"])
    #         print("Content:", chunk.page_content)
    #         print("-" * 50)
    