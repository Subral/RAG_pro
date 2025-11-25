from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Iterable, List, Tuple

import faiss
import numpy as np
import ollama

# 👇 Add all your PDFs here (paths relative to this script or absolute)
PDF_FILES = [
    r"assests\SF_RCM_Admin.pdf",
    r"assests\cat.txt",
    r"assests\cat-facts.txt",
]

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:F32"
# LANGUAGE_MODEL = "mixtral:8x7b"
LANGUAGE_MODEL = "llama3.1:8b"

MAX_CHARS_PER_CHUNK = 1200
EMBED_BATCH_SIZE = 256

def get_paths_for_pdf(pdf_path: str) -> tuple[str, str, str]:
    pdf_name = Path(pdf_path).stem
    folder = Path("model_files") / pdf_name
    folder.mkdir(parents=True, exist_ok=True)

    db_path = folder / f"{pdf_name}_chunks.db"
    index_path = folder / f"{pdf_name}_hnsw.index"
    return pdf_name, str(db_path), str(index_path)


def _clean_text(s: str) -> str:
    """Collapse excessive whitespace, fix soft hyphenations, etc."""
    s = s.replace("\u00ad", "") 
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s+\n", "\n", s)
    return s.strip()


def load_pdf_text(path: str, password: str | None = None) -> List[str]:
    """Return a list of lines from a text-based PDF."""
    import fitz 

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
    """Yield cleaned lines from a file (.pdf, .docx, .txt, .md, .csv)."""
    ext = Path(path).suffix.lower()

    if ext == ".pdf":
        for ln in load_pdf_text(path):
            yield _clean_text(ln)
    elif ext == ".docx":
        for ln in load_docx_text(path):
            yield _clean_text(ln)
    elif ext in (".txt", ".md", ".csv"):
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
    """Group lines into chunks up to max_chars."""
    buffer = ""
    for line in line_iter:
        if not line:
            continue

        # +1 for the space we add
        if len(buffer) + len(line) + 1 <= max_chars:
            buffer += line + " "
        else:
            if buffer:
                yield buffer.strip()
            buffer = line + " "

    if buffer:
        yield buffer.strip()


def count_chunks(path: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> int:
    """Estimate number of chunks for logging."""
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

def init_db(db_path: str) -> sqlite3.Connection:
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
    # For cosine similarity we normalize (and use inner-product index)
    faiss.normalize_L2(embs)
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


def embed_query(query: str) -> np.ndarray:
    resp = ollama.embed(model=EMBEDDING_MODEL, input=[query])
    q_emb = np.array(resp["embeddings"][0], dtype="float32").reshape(1, -1)
    faiss.normalize_L2(q_emb)
    return q_emb

def build_or_load_index(
    source_path: str,
    db_path: str,
    index_path: str,
) -> Tuple[faiss.Index, sqlite3.Connection]:
    """
    For a single PDF/doc:
      - If index + DB exist: load and return.
      - Else: build index from scratch, save, and return.
    """
    if os.path.exists(index_path) and os.path.exists(db_path):
        print(f"[INFO] Loading existing FAISS index from {index_path}")
        index = faiss.read_index(index_path)
        conn = sqlite3.connect(db_path)
        return index, conn

    print(f"[INFO] No existing index found for {source_path}. Building from scratch...")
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
            # use inner product (cosine because we normalized)
            index.metric_type = faiss.METRIC_INNER_PRODUCT
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 64

        # Add to FAISS
        index.add(emb_batch)

        # Insert chunk texts with aligned IDs
        insert_chunks(conn, next_id, text_batch)
        next_id += len(text_batch)

        print(
            f"[BUILD] {Path(source_path).name} - batch {batch_num}, "
            f"total vectors so far: {next_id}",
            flush=True,
        )

    if index is None:
        raise RuntimeError("No chunks were generated; index is empty.")

    print(f"[INFO] Built index with {next_id} vectors. Saving to disk...")
    faiss.write_index(index, index_path)
    print(f"[INFO] Index saved to {index_path}.")
    return index, conn

def retrieve(
    index: faiss.Index,
    conn: sqlite3.Connection,
    query: str,
    top_n: int = 4,
) -> List[Tuple[str, float]]:
    """
    Retrieve top_n chunks from a single index/DB.
    Returns list of (text, similarity).
    """
    q_emb = embed_query(query)
    sims, idxs = index.search(q_emb, top_n)

    results: List[Tuple[str, float]] = []
    for j, idx in enumerate(idxs[0]):
        if idx < 0:
            continue
        text = fetch_chunk_by_id(conn, int(idx))
        score = float(sims[0][j])  # higher = more similar (inner product)
        results.append((text, score))

    return results

def retrieve_from_all(
    indexes: List[faiss.Index],
    conns: List[sqlite3.Connection],
    query: str,
    per_index_top_n: int = 4,
    final_top_n: int = 8,
) -> List[Tuple[str, float]]:
    """
    Run retrieval on all indexes, merge results, sort by similarity (desc),
    and return final_top_n results overall.
    """
    all_results: List[Tuple[str, float]] = []

    # To avoid embedding the query multiple times, embed once
    q_emb = embed_query(query)

    for index, conn in zip(indexes, conns):
        sims, idxs = index.search(q_emb, per_index_top_n)
        for j, idx in enumerate(idxs[0]):
            if idx < 0:
                continue
            text = fetch_chunk_by_id(conn, int(idx))
            score = float(sims[0][j])  # inner product similarity
            all_results.append((text, score))

    # Sort across ALL PDFs by similarity (high -> low)
    all_results.sort(key=lambda x: x[1], reverse=True)

    return all_results[:final_top_n]

def build_context_from_retrieval(retrieved: List[Tuple[str, float]]) -> str:
    parts = []
    for i, (chunk, score) in enumerate(retrieved, start=1):
        parts.append(f"### {i}. (similarity: {score:.2f})\n{chunk}")
    return "\n\n".join(parts)


def build_all_indexes():
    """
    Build or load indexes for all PDFs in PDF_FILES.
    Returns:
      - list of faiss.Index
      - list of sqlite3.Connection
      - list of pdf_names (for logging if needed)
    """
    all_indexes: List[faiss.Index] = []
    all_conns: List[sqlite3.Connection] = []
    all_names: List[str] = []

    for pdf in PDF_FILES:
        pdf_name, db_path, index_path = get_paths_for_pdf(pdf)

        print(f"\n==============================")
        print(f"[PDF] {pdf_name}")
        print(f"      Source: {pdf}")
        print(f"      DB:     {db_path}")
        print(f"      Index:  {index_path}")
        print(f"==============================\n")

        index, conn = build_or_load_index(
            source_path=pdf,
            db_path=db_path,
            index_path=index_path,
        )

        all_indexes.append(index)
        all_conns.append(conn)
        all_names.append(pdf_name)

    return all_indexes, all_conns, all_names

def chat_loop_multi(all_indexes: List[faiss.Index], all_conns: List[sqlite3.Connection]) -> None:
    print("\n[READY] Multi-PDF RAG system initialized. Ask questions about ALL documents.\n")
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

        retrieved = retrieve_from_all(
            indexes=all_indexes,
            conns=all_conns,
            query=user_q,
            per_index_top_n=4,
            final_top_n=8,
        )

        print("\nRetrieved knowledge:\n")
        for chunk, sim in retrieved:
            preview = chunk[:200].replace("\n", " ")
            print(f"- (similarity: {sim:.2f}) {preview}{'...' if len(chunk) > 200 else ''}")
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
    # Build / load per-PDF indexes
    indexes, conns, names = build_all_indexes()

    try:
        chat_loop_multi(indexes, conns)
    finally:
        for c in conns:
            c.close()
