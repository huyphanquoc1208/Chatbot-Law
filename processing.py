# rag_pipeline.py
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS  # not used here (kept import commented)
import requests
import os
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import warnings
from dotenv import load_dotenv
from typing import List, Tuple, Dict, Any

load_dotenv()
warnings.filterwarnings("ignore")


class RAG:
    """
    RAG pipeline:
      - read HTML files -> extract text
      - split text into chunks (Documents)
      - compute embeddings with SentenceTransformer
      - upsert vectors into Pinecone (serverless index)
      - query Pinecone for relevant docs
      - call a local generation service to produce final answer
    """

    def __init__(self, api_key_env: str = "API_KEY", index_name: str = "my-vector-db"):
        # embedding model
        self.vector_model = SentenceTransformer("all-MiniLM-L6-v2")

        # Pinecone client (using the import style from your snippet)
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise ValueError(f"Pinecone API key not found in environment variable '{api_key_env}'")

        self.pinecone = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.context: List[Dict[str, Any]] = []

        # Create index if it doesn't exist (robust check)
        try:
            # different Pinecone SDK versions expose different methods;
            # try common patterns and fall back if attribute doesn't exist.
            existing_indexes = []
            if hasattr(self.pinecone, "list_indexes"):
                # attempt to call list_indexes (may return list or object)
                maybe = self.pinecone.list_indexes()
                if isinstance(maybe, list):
                    existing_indexes = maybe
                elif hasattr(maybe, "names"):
                    existing_indexes = maybe.names()
                else:
                    # try iterating
                    try:
                        existing_indexes = list(maybe)
                    except Exception:
                        existing_indexes = []
            if self.index_name not in existing_indexes:
                self.pinecone.create_index(
                    name=self.index_name,
                    dimension=384,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )
        except Exception as e:
            # If the SDK behaves differently, log and continue — subsequent Index(...) may still work.
            print(f"[RAG.__init__] Warning while checking/creating index: {e}")

        # instantiate index object
        self.index = self.pinecone.Index(self.index_name)

    def read_html(self, path: str) -> Tuple[str, str]:
        """
        Read an HTML file and return cleaned text + filename.
        """
        with open(path, "r", encoding="utf-8") as file:
            content = file.read()

        soup = BeautifulSoup(content, features="html.parser")

        # remove scripts/styles
        for script in soup(["script", "style"]):
            script.extract()

        # get text, normalize spaces and newlines
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        # split on spaces inside each line, then re-join keeping non-empty tokens
        chunks = (phrase.strip() for line in lines for phrase in line.split(" ") )
        clean_text = "\n".join(chunk for chunk in chunks if chunk)

        filename = os.path.basename(path)
        return clean_text, filename

    def text_to_docs(self, text: str | List[str], filename: str) -> List[Document]:
        """
        Convert a string or list of pages into langchain Documents, split into chunks.
        Returns list of Documents with metadata: page, chunk, source, filename.
        """
        if isinstance(text, str):
            text_list = [text]
        else:
            text_list = text

        page_docs = [Document(page_content=page) for page in text_list]

        # set page metadata (1-indexed)
        for i, doc in enumerate(page_docs):
            doc.metadata["page"] = i + 1

        doc_chunks: List[Document] = []

        for doc in page_docs:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=4000,
                separators=["\n\n", "\n", ".", "!", "?", ";", ",", " "],
                chunk_overlap=0,
            )

            chunks = text_splitter.split_text(doc.page_content)

            for j, chunk in enumerate(chunks):
                chunk_doc = Document(
                    page_content=chunk,
                    metadata={"page": doc.metadata["page"], "chunk": j},
                )

                # create a unique source id for the chunk (page-chunk)
                chunk_doc.metadata["source"] = f"{chunk_doc.metadata['page']}-{chunk_doc.metadata['chunk']}"
                chunk_doc.metadata["filename"] = filename
                # also keep the chunk text in metadata for easy retrieval (optional)
                chunk_doc.metadata["text"] = chunk

                doc_chunks.append(chunk_doc)

        return doc_chunks

    def docs_to_index(self, docs: List[Document]) -> None:
        """
        Compute embeddings and upsert docs into Pinecone index.
        Each vector is upserted with id = doc.metadata['source'] and metadata including page/chunk/filename/text.
        """
        # process in batches if needed; here we do one-by-one for clarity.
        for doc in docs:
            try:
                embeddings = self.vector_model.encode([doc.page_content])
                vector = embeddings[0].tolist()
                metadata = {
                    "page": doc.metadata.get("page"),
                    "chunk": doc.metadata.get("chunk"),
                    "filename": doc.metadata.get("filename"),
                    "text": doc.metadata.get("text"),
                }
                self.index.upsert(
                    vectors=[(doc.metadata["source"], vector, metadata)]
                )
            except Exception as e:
                print(f"[docs_to_index] Failed to upsert doc {doc.metadata.get('source')}: {e}")

    def create_vectordb(self, paths: List[str]) -> None:
        """
        Given a list of file paths (HTML), read and index them into Pinecone.
        """
        documents: List[Document] = []
        for path in paths:
            text, filename = self.read_html(path)
            documents.extend(self.text_to_docs(text, filename))

        # upsert all documents
        self.docs_to_index(documents)

    def retrieve_relevant_docs(self, query: str, top_k: int = 5, threshold: float = 0.8):
        """
        Query Pinecone with the query embedding and return matches filtered by score threshold.
        Returns list of match dicts (Pinecone match format).
        """
        query_embedding = self.vector_model.encode([query])[0].tolist()
        results = self.index.query(
            vector=query_embedding, top_k=top_k, include_metadata=True
        )

        # Depending on Pinecone SDK, results may be dict-like or object-like; handle common shapes:
        matches = []
        if isinstance(results, dict) and "matches" in results:
            matches = results["matches"]
        elif hasattr(results, "matches"):
            matches = results.matches
        else:
            # fallback: try to interpret results directly
            try:
                matches = list(results)
            except Exception:
                matches = []

        filtered_results = [m for m in matches if (m.get("score") or getattr(m, "score", 0)) > threshold]
        return filtered_results

    def generate_response(self, query: str) -> str:
        """
        Retrieve relevant docs, build a prompt and call a local model-serving endpoint to generate an answer.
        The function also updates self.context from the model response if the API returns a context field.
        """
        relevant_docs = self.retrieve_relevant_docs(query)

        # Build context string from retrieved metadata text fields
        context = " ".join(
            (match.get("metadata", {}) or {}).get("text", "")
            for match in relevant_docs
            if (match.get("metadata", {}) or {}).get("text")
        )

        # Compose input for the local model
        input_text = f"""
        Bạn là một người cực kì am hiểu luật có suy luận logic xuất sắc, bạn sẽ được hỏi một số câu hỏi về luật của Việt Nam.
        Câu trả lời nên ngắn gọn, súc tích và dễ hiểu.
        Thông tin: {context}
        Người dùng: {query}
        """

        payload = {
            "model": "llama-3.1",
            "prompt": input_text,
            "context": self.context,
            "stream": False,
        }

        try:
            response = requests.post(
                url="http://localhost:11434/api/generate", json=payload, timeout=60
            )
            response.raise_for_status()
            result = response.json()
        except Exception as e:
            print(f"[generate_response] Error calling generation API: {e}")
            return "Xin lỗi, đã có lỗi khi gọi dịch vụ sinh văn bản."

        # Update local dialog context if API returned new context
        if isinstance(result, dict) and "context" in result:
            self.context = result["context"]

        answer = ""
        if isinstance(result, dict) and "response" in result:
            answer = result["response"]
        else:
            # try to fall back to other common keys
            answer = result.get("text") or result.get("generated_text") or ""

        return answer


"""if __name__ == "__main__":
    # Example usage (thay đường dẫn bằng file HTML thực tế của bạn)
    rag = RAG()
    # paths = ["./docs/example1.html", "./docs/example2.html"]
    # rag.create_vectordb(paths)
    # print(rag.generate_response("Quyền lợi khi ký hợp đồng lao động thời hạn 1 năm là gì?"))
    print("RAG module loaded. Uncomment example usage in __main__ to run.")"""
