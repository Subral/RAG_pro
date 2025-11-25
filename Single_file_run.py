from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Iterable, List, Tuple

import faiss
import numpy as np
import ollama


SOURCE_PATH = r"assests\SF_RCM_Admin.pdf"  
pdf_name = Path(SOURCE_PATH).stem

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:F32"
# LANGUAGE_MODEL = "mixtral:8x7b"
LANGUAGE_MODEL= "llama3.1:8b"

MAX_CHARS_PER_CHUNK = 1200
EMBED_BATCH_SIZE = 256  
DB_PATH = fr"model_files\{pdf_name}_chunks.db"
INDEX_PATH = fr"model_files\{pdf_name}_hnsw.index"


def _clean_text(s: str) -> str:
    """Collapse excessive whitespace, fix soft hyphenations, etc."""
    s = s.replace("\u00ad", "")  # soft hyphen
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s+\n", "\n", s)
    return s.strip()


def load_pdf_text(path: str, password: str | None = None) -> List[str]:
    """Return a list of lines from a text-based PDF (no OCR)."""
    import fitz  # PyMuPDF

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    doc = fitz.open(p.as_posix())
    if doc.needs_pass:
        if not password:
            raise ValueError("PDF is encrypted and no password was provided.")
        if not doc.authenticate(password):
            raise ValueError("Invalid PDF password.")

    lines: List[str] = []
    for page in doc:
        text = page.get_text("text")
        text = _clean_text(text)
        if text:
            lines.extend([ln for ln in text.splitlines() if ln.strip()])
    doc.close()
    return lines


def load_docx_text(path: str) -> List[str]:
    """Return a list of lines from a .docx file (no OCR)."""
    import docx  # python-docx

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    doc = docx.Document(p.as_posix())
    lines: List[str] = []

    for para in doc.paragraphs:
        t = _clean_text(para.text)
        if t:
            lines.append(t)

    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                t = _clean_text(cell.text)
                if t:
                    lines.append(t)

    return lines


def iter_lines(path: str) -> Iterable[str]:
    ext = Path(path).suffix.lower()

    if ext == ".pdf":
        for ln in load_pdf_text(path):
            yield _clean_text(ln)
    elif ext == ".docx":
        for ln in load_docx_text(path):
            yield _clean_text(ln)
    elif ext in (".txt", ".md", ".csv"):
        # True streaming for large text files
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = _clean_text(line.rstrip("\n"))
                if line:
                    yield line
    else:
        raise ValueError(
            f"Unsupported file type: {ext} (supported: .pdf, .docx, .txt, .md, .csv)"
        )


def iter_chunks_from_lines(
    line_iter: Iterable[str], max_chars: int = MAX_CHARS_PER_CHUNK
) -> Iterable[str]:

    buffer = ""
    for line in line_iter:
        if not line:
            continue

        # +1 for space we add
        if len(buffer) + len(line) + 1 <= max_chars:
            buffer += line + " "
        else:
            if buffer:
                yield buffer.strip()
            buffer = line + " "

    if buffer:
        yield buffer.strip()


def count_chunks(path: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> int:
    n = 0
    buffer = ""
    for line in iter_lines(path):
        if len(buffer) + len(line) + 1 <= max_chars:
            buffer += line + " "
        else:
            if buffer:
                n += 1
            buffer = line + " "
    if buffer:
        n += 1
    return n


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    # id matches FAISS vector index (0-based)
    cur.execute(
        "CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY, text TEXT NOT NULL)"
    )
    conn.commit()
    return conn


def insert_chunks(
    conn: sqlite3.Connection, start_id: int, chunks: List[str]
) -> None:
    """
    Insert chunks with explicit IDs so they align with FAISS indices.
    """
    cur = conn.cursor()
    rows = [(start_id + i, chunk) for i, chunk in enumerate(chunks)]
    cur.executemany("INSERT OR REPLACE INTO docs (id, text) VALUES (?, ?)", rows)
    conn.commit()


def fetch_chunk_by_id(conn: sqlite3.Connection, idx: int) -> str:
    cur = conn.cursor()
    cur.execute("SELECT text FROM docs WHERE id=?", (idx,))
    row = cur.fetchone()
    return row[0] if row else ""


def embed_batch(text_batch: List[str]) -> np.ndarray:
    resp = ollama.embed(model=EMBEDDING_MODEL, input=text_batch)
    embs = np.array(resp["embeddings"], dtype="float32")
    return embs


def embed_in_batches(
    chunk_iter: Iterable[str], batch_size: int = EMBED_BATCH_SIZE
) -> Iterable[Tuple[List[str], np.ndarray]]:
    """
    Yield (text_batch, emb_batch) tuples.
    """
    batch: List[str] = []
    for chunk in chunk_iter:
        batch.append(chunk)
        if len(batch) >= batch_size:
            embs = embed_batch(batch)
            yield batch, embs
            batch = []

    if batch:
        embs = embed_batch(batch)
        yield batch, embs


def build_or_load_index(
    source_path: str = SOURCE_PATH,
    db_path: str = DB_PATH,
    index_path: str = INDEX_PATH,
) -> Tuple[faiss.Index, sqlite3.Connection]:
    # If already built, just load and reuse
    if os.path.exists(index_path) and os.path.exists(db_path):
        print(f"[INFO] Loading existing FAISS index from {index_path}")
        index = faiss.read_index(index_path)
        conn = sqlite3.connect(db_path)
        return index, conn

    # Otherwise, build
    print("[INFO] No existing index found. Building from scratch...")
    total_chunks = count_chunks(source_path, MAX_CHARS_PER_CHUNK)
    print(f"[INFO] Estimated number of chunks: {total_chunks}")

    conn = init_db(db_path)
    index: faiss.Index | None = None

    next_id = 0
    line_iter = iter_lines(source_path)
    chunk_iter = iter_chunks_from_lines(line_iter, max_chars=MAX_CHARS_PER_CHUNK)

    for batch_num, (text_batch, emb_batch) in enumerate(
        embed_in_batches(chunk_iter, batch_size=EMBED_BATCH_SIZE), start=1
    ):
        if index is None:
            # Initialize HNSW index once we know embedding dimension
            d = emb_batch.shape[1]
            print(f"[INFO] Initializing HNSW index with dim={d}")
            index = faiss.IndexHNSWFlat(d, 64)  # 64 = M (neighbors per node)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 64

        # Add to FAISS
        index.add(emb_batch)

        # Insert chunk texts with aligned IDs
        insert_chunks(conn, next_id, text_batch)
        next_id += len(text_batch)

        print(
            f"[BUILD] Processed batch {batch_num}, total vectors so far: {next_id}",
            flush=True,
        )

    if index is None:
        raise RuntimeError("No chunks were generated; index is empty.")

    print(f"[INFO] Built index with {next_id} vectors. Saving to disk...")
    faiss.write_index(index, index_path)
    print("[INFO] Index saved.")

    return index, conn


def embed_query(query: str) -> np.ndarray:
    resp = ollama.embed(model=EMBEDDING_MODEL, input=[query])
    q_emb = np.array(resp["embeddings"][0], dtype="float32").reshape(1, -1)
    # Normalize for cosine similarity if using Inner Product index
    faiss.normalize_L2(q_emb)
    return q_emb


def retrieve(
    index: faiss.Index,
    conn: sqlite3.Connection,
    query: str,
    top_n: int = 4,
) -> List[Tuple[str, float]]:
    q_emb = embed_query(query)
    sims, idxs = index.search(q_emb, top_n)

    results: List[Tuple[str, float]] = []
    for j, idx in enumerate(idxs[0]):
        if idx < 0:
            continue
        text = fetch_chunk_by_id(conn, int(idx))
        score = float(sims[0][j])
        results.append((text, score))

    return results


def build_context_from_retrieval(retrieved: List[Tuple[str, float]]) -> str:
    parts = []
    for i, (chunk, score) in enumerate(retrieved, start=1):
        parts.append(f"### {i}. (similarity: {score:.2f})\n{chunk}")
    return "\n\n".join(parts)


def chat_loop(index: faiss.Index, conn: sqlite3.Connection) -> None:
    print("\n[READY] RAG system initialized. Ask questions about the document.\n")
    while True:
        try:
            user_q = input("Ask me a question (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting.")
            break

        if not user_q:
            continue
        if user_q.lower() in {"exit", "quit", "q"}:
            print("[INFO] Exiting.")
            break

        retrieved = retrieve(index, conn, user_q, top_n=8)

        print("\nRetrieved knowledge:\n")
        for chunk, sim in retrieved:
            print(f"- (similarity: {sim:.2f}) {chunk[:200]}{'...' if len(chunk) > 200 else ''}")
        print()

        context = build_context_from_retrieval(retrieved)

        instruction_prompt = (
            "You are a knowledgeable AI assistant.\n"
            "Use ONLY the context below to answer accurately and concisely.\n"
            "If the context doesn't contain the answer, say "
            "'The provided documents do not contain enough information.'\n\n"
            f"Context:\n{context}\n\n"
        )

        stream = ollama.chat(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system", "content": instruction_prompt},
                {"role": "user", "content": user_q},
            ],
            stream=True,
        )

        print("Chatbot response:\n")
        for part in stream:
            print(part["message"]["content"], end="", flush=True)
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    index, conn = build_or_load_index(SOURCE_PATH, DB_PATH, INDEX_PATH)
    try:
        chat_loop(index, conn)
    finally:
        conn.close()

