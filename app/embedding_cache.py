"""Persist normalized embeddings as validated float32 data, not native FAISS files."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

MAX_DIM = 8192
MAX_ROWS = 512

def fingerprint(docs, base, model, revision):
    payload = json.dumps(
        {"schema":1,"base":base,"model":model,"revision":revision,
         "documents":[[d["id"],d["title"],d["text"]] for d in docs]},
        ensure_ascii=False,separators=(",",":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

class EmbeddingCache:
    def __init__(self, path):
        self.path=Path(path).resolve()

    def load(self, key, rows):
        if not self.path.is_file() or not 1<=rows<=MAX_ROWS:
            return None
        try:
            with closing(sqlite3.connect(self.path.as_uri()+"?mode=ro",uri=True,timeout=10)) as c:
                row=c.execute("""SELECT n,d,sha,data FROM vectors
                    WHERE id=1 AND fingerprint=? AND n=? AND d BETWEEN 1 AND ?
                    AND length(data)=n*d*4""",(key,rows,MAX_DIM)).fetchone()
            if not row:
                return None
            n,d,sha,data=row
            if hashlib.sha256(data).hexdigest()!=sha:
                return None
            x=np.frombuffer(data,dtype="<f4").reshape(n,d).copy()
            if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4):
                return None
            return x
        except (sqlite3.Error,OSError,ValueError,TypeError,OverflowError):
            return None

    def save(self,key,matrix):
        x=np.ascontiguousarray(matrix,dtype="<f4")
        if x.ndim!=2 or not 1<=x.shape[0]<=MAX_ROWS or not 1<=x.shape[1]<=MAX_DIM:
            raise ValueError("Embedding cache shape outside supported limits")
        if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4):
            raise ValueError("Invalid normalized embeddings")
        data=x.tobytes()
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with closing(sqlite3.connect(self.path,timeout=10)) as c,c:
            c.execute("""CREATE TABLE IF NOT EXISTS vectors (
                id INTEGER PRIMARY KEY CHECK(id=1), fingerprint TEXT NOT NULL,
                n INTEGER NOT NULL,d INTEGER NOT NULL,sha TEXT NOT NULL,data BLOB NOT NULL
            )""")
            c.execute("""INSERT OR REPLACE INTO vectors VALUES(1,?,?,?,?,?)""",
                      (key,*x.shape,hashlib.sha256(data).hexdigest(),data))
        return x
