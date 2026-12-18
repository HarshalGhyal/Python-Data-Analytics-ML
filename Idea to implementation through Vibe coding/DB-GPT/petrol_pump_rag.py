import os
import sqlite3
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

DB_PATH = "petrol_pump.db"
INDEX_DIR = "faiss_petrol_index"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


def load_documents_from_db(db_path: str) -> list[Document]:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    docs: list[Document] = []

    # 1. Operational logs (primary unstructured text for RAG)
    log_rows = cursor.execute(
        """
        SELECT log_id, log_date, category, severity, notes
        FROM station_logs
        ORDER BY log_id;
        """
    ).fetchall()
    for log_id, log_date, category, severity, notes in log_rows:
        text = (
            f"[Station Log #{log_id}] Date: {log_date} | Category: {category} | "
            f"Severity: {severity} | Notes: {notes}"
        )
        docs.append(Document(page_content=text, metadata={"source": "station_logs", "id": log_id}))

    # 2. Nozzle status & fuel assignment summaries
    nozzle_rows = cursor.execute(
        """
        SELECT n.nozzle_code, p.fuel_name, n.island_number, n.status
        FROM nozzles n
        JOIN fuel_products p ON n.product_id = p.product_id
        ORDER BY n.nozzle_id;
        """
    ).fetchall()
    for code, fuel_name, island, status in nozzle_rows:
        text = (
            f"[Nozzle {code}] Fuel: {fuel_name} | Island: {island} | Status: {status}"
        )
        docs.append(Document(page_content=text, metadata={"source": "nozzles", "nozzle_code": code}))

    # 3. Fuel stock & rate snapshots
    product_rows = cursor.execute(
        """
        SELECT fuel_name, unit, price_per_unit, current_stock_liters, tank_capacity_liters
        FROM fuel_products
        ORDER BY product_id;
        """
    ).fetchall()
    for fuel_name, unit, price, stock, capacity in product_rows:
        text = (
            f"[Fuel Product: {fuel_name}] Rate: {price} per {unit} | "
            f"Stock: {stock} / {capacity} {unit}"
        )
        docs.append(Document(page_content=text, metadata={"source": "fuel_products", "fuel": fuel_name}))

    conn.close()
    return docs


def get_or_build_vectorstore(embeddings: OllamaEmbeddings, rebuild: bool = False) -> FAISS:
    if os.path.exists(INDEX_DIR) and not rebuild:
        return FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )

    docs = load_documents_from_db(DB_PATH)
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


def ask_petrol_pump_rag(question: str, rebuild_index: bool = False) -> str:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = get_or_build_vectorstore(embeddings, rebuild=rebuild_index)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    retrieved_docs = retriever.invoke(question)
    context_block = "\n".join(f"- {doc.page_content}" for doc in retrieved_docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an assistant for a petrol pump operations database. "
                "Answer ONLY using the provided database context. "
                "If the context does not contain the answer, say you do not have enough data in the database.",
            ),
            (
                "human",
                "Database Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    llm = ChatOllama(model=CHAT_MODEL, temperature=0.1)
    chain = prompt | llm
    response = chain.invoke({"context": context_block, "question": question})
    return response.content


if __name__ == "__main__":
    q = "Which nozzle had a calibration issue and what is its current status?"
    print("Question:", q)
    print("\nAnswer:\n", ask_petrol_pump_rag(q))