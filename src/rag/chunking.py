import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT/"data"/"processed"/"crop_pages.jsonl"

MODEL_NAME = "all-MiniLM-L6-v2"

def load_documents(path:Path) -> list[Document]:
    documents = []

    with open(path,'r',encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            documents.append(
                Document(
                    page_content=record["page_content"],
                    metadata=record["metadata"]
                )
            )

    return documents


def chunk_documents(documents:list[Document],chunk_size:int=192,chunk_overlap:int=32) -> list[Document]:
    model = SentenceTransformer(MODEL_NAME)

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=model.tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n","\n",". "," ",""]
    )

    chunks = splitter.split_documents(documents)

    for idx,chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    return chunks


if __name__ == "__main__":
    documents = load_documents(DATA_PATH)
    chunks = chunk_documents(documents)
    print("Total docs :",len(documents))
    print("total chunks : ", len(chunks))

    print(chunks[3].page_content)
    print(chunks[3].metadata)