"""Bounded local knowledge catalog. Only explicitly approved chunks are served."""
import hashlib
import io
import re
import sqlite3
import zipfile
from pathlib import Path

MAX_BYTES = 4 * 1024 * 1024
MAX_TEXT = 80000
MAX_CHUNKS = 300
CHUNK_SIZE = 1000
OVERLAP = 150
EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

def extract(filename, data):
    suffix = Path(filename).suffix.lower()
    if suffix not in EXTENSIONS or not data or len(data) > MAX_BYTES:
        raise ValueError("Use a non-empty TXT, MD, PDF or DOCX up to 4 MiB.")
    try:
        if suffix in {".txt", ".md"}:
            text = data.decode("utf-8-sig")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted or len(reader.pages) > 100:
                raise ValueError("Encrypted PDF or more than 100 pages.")
            parts = []
            for page in reader.pages:
                parts.append(page.extract_text() or "")
                if sum(map(len, parts)) > MAX_TEXT:
                    raise ValueError("Extracted text exceeds 80000 characters.")
            text = "\n".join(parts)
        else:
            from docx import Document
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                entries = z.infolist()
                if len(entries) > 1000 or sum(e.file_size for e in entries) > 20 * 1024 * 1024:
                    raise ValueError("DOCX expanded size exceeds limits.")
                if "word/document.xml" not in z.namelist():
                    raise ValueError("Invalid DOCX.")
            doc = Document(io.BytesIO(data))
            text = "\n".join([p.text for p in doc.paragraphs] +
                             [" | ".join(c.text for c in r.cells)
                              for t in doc.tables for r in t.rows])
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Unable to extract text; verify format and file integrity.") from exc
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) > MAX_TEXT or "\x00" in text:
        raise ValueError("No usable text, binary input, or extracted text exceeds 80000 characters.")
    return text

def chunk_text(text):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            split = text.rfind(" ", start + CHUNK_SIZE // 2, end)
            if split > start:
                end = split
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - OVERLAP
    return chunks

class Catalog:
    def __init__(self, path):
        self.path = Path(path).resolve()

    def _connect(self, readonly=False):
        if readonly:
            con = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=10)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def initialize(self):
        from contextlib import closing
        with closing(self._connect()) as c, c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, digest TEXT NOT NULL UNIQUE,
                    active INTEGER NOT NULL CHECK(active IN (0,1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    doc_id TEXT NOT NULL REFERENCES documents(id),
                    n INTEGER NOT NULL, text TEXT NOT NULL,
                    PRIMARY KEY(doc_id,n)
                );
            """)

    def add(self, filename, data):
        from contextlib import closing
        if not filename or len(filename) > 160 or "/" in filename or "\\" in filename or any(ord(x)<32 for x in filename):
            raise ValueError("Invalid document filename.")
        text = extract(filename, data)
        digest = hashlib.sha256(data).hexdigest()
        doc_id = digest[:16]
        chunks = chunk_text(text)
        self.initialize()
        with closing(self._connect()) as c, c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute("SELECT 1 FROM documents WHERE digest=?", (digest,)).fetchone():
                raise ValueError("Identical document already exists in catalog.")
            total = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
            if total + len(chunks) > MAX_CHUNKS:
                raise ValueError("Catalog chunk limit reached (300 total).")
            c.execute("INSERT INTO documents(id,name,digest,active) VALUES(?,?,?,1)", (doc_id,filename,digest))
            c.executemany("INSERT INTO chunks VALUES(?,?,?)", [(doc_id,i,s) for i,s in enumerate(chunks,1)])
        return {"id":doc_id,"name":filename,"chunks":len(chunks),"active":True}

    def list(self):
        from contextlib import closing
        with closing(self._connect(readonly=True)) as c:
            rows = c.execute("""SELECT d.id,d.name,d.active,d.created_at,count(ch.n) AS chunks
              FROM documents d JOIN chunks ch ON ch.doc_id=d.id GROUP BY d.id ORDER BY d.created_at,d.id""")
            return [dict(r) for r in rows]

    def disable(self, doc_id):
        from contextlib import closing
        with closing(self._connect()) as c,c:
            return c.execute("UPDATE documents SET active=0 WHERE id=?", (doc_id,)).rowcount == 1

    def sources(self):
        from contextlib import closing
        with closing(self._connect(readonly=True)) as c:
            rows = c.execute("""SELECT d.id,d.name,ch.n,ch.text FROM documents d
              JOIN chunks ch ON ch.doc_id=d.id WHERE d.active=1 ORDER BY d.id,ch.n""")
            return [{"id":f"DOC-{r['id']}-{r['n']:03d}", "title":f"{r['name']} (chunk {r['n']})", "text":r["text"]} for r in rows]
