"""Document registry: original sample PDF + generated format versions + uploads."""
from pathlib import Path
from .config import DATA
from .hashing import sha256_file

EXT2FMT = {".pdf": "pdf", ".docx": "docx", ".txt": "txt", ".md": "txt", ".html": "html", ".htm": "html", ".csv": "csv", ".json": "json"}

def list_documents() -> list[dict]:
    docs = []
    src = DATA / "source" / "handbook.pdf"
    if src.exists():
        docs.append(dict(doc_id="sample_pdf", filename=src.name, format="pdf", source="sample", path=src))
    for p in sorted((DATA / "generated").glob("handbook.*")):
        fmt = EXT2FMT.get(p.suffix)
        if fmt:
            docs.append(dict(doc_id=f"gen_{fmt}", filename=p.name, format=fmt, source="generated", path=p))
    for p in sorted((DATA / "uploads").glob("*")):
        fmt = EXT2FMT.get(p.suffix.lower())
        if fmt:
            docs.append(dict(doc_id=f"up_{p.stem}_{fmt}", filename=p.name, format=fmt, source="upload", path=p))
    for d in docs:
        d["bytes"] = d["path"].stat().st_size
        d["sha256"] = sha256_file(d["path"])[:16]
    return docs

def get_doc(doc_id: str) -> dict:
    for d in list_documents():
        if d["doc_id"] == doc_id:
            return d
    raise KeyError(f"unknown doc_id {doc_id}")
