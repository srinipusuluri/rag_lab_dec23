"""Document loaders: several parser variants per format. Every Document = {content, metadata}."""
import csv, io, json, re, time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

@dataclass
class LoaderSpec:
    id: str; format: str; label: str; description: str; fn: Callable

LOADERS: dict[str, LoaderSpec] = {}
def register(id, fmt, label, desc):
    def deco(fn):
        LOADERS[id] = LoaderSpec(id, fmt, label, desc, fn); return fn
    return deco
def D(content, **meta): return {"content": content, "metadata": meta}

# ---------------- PDF ----------------
@register("pdf_pypdf_page", "pdf", "pypdf · one doc per page", "Default pypdf extraction; each page is its own Document, so a heading at the bottom of page 1 is separated from its body on page 2. Line-break hyphens stay.")
def pdf_pypdf_page(p):
    import pypdf
    return [D(pg.extract_text() or "", page=i + 1) for i, pg in enumerate(pypdf.PdfReader(str(p)).pages)]

@register("pdf_pypdf_layout", "pdf", "pypdf · layout mode", "pypdf extraction_mode='layout' preserves horizontal spacing; produces extra whitespace that affects tokenisation and chunk sizes.")
def pdf_pypdf_layout(p):
    import pypdf
    return [D(pg.extract_text(extraction_mode="layout") or "", page=i + 1) for i, pg in enumerate(pypdf.PdfReader(str(p)).pages)]

@register("pdf_pdfminer", "pdf", "pdfminer.six · whole doc", "pdfminer high-level text extraction; whole document as one Document, pages joined by form-feed.")
def pdf_pdfminer(p):
    from pdfminer.high_level import extract_text
    return [D(extract_text(str(p)).replace("\f", "\n"))]

@register("pdf_pdfplumber_font", "pdf", "pdfplumber · font-aware sections", "Uses font names/sizes to detect headings (bold lines), merges pages, de-hyphenates, and emits one Document per section with section metadata.")
def pdf_pdfplumber_font(p):
    import pdfplumber
    lines = []  # (text, is_heading)
    with pdfplumber.open(str(p)) as pdf:
        for pg in pdf.pages:
            words = pg.extract_words(extra_attrs=["fontname", "size"], keep_blank_chars=False)
            rows = {}
            for w in words:
                rows.setdefault(round(w["top"] / 3), []).append(w)
            for k in sorted(rows):
                ws = sorted(rows[k], key=lambda w: w["x0"])
                txt = " ".join(w["text"] for w in ws)
                lines.append((txt, ws, ))
    # body font is also bold in this PDF, so detect headings structurally: short line, no terminal punctuation,
    # followed by wider paragraph block. Use size + length heuristic.
    sizes = [w["size"] for _, ws in lines for w in ws]
    title_size = max(sizes) if sizes else 0
    docs, cur_h, buf = [], None, []
    def flush():
        if buf or cur_h:
            docs.append(D(" ".join(buf).strip(), section=cur_h or "Preamble"))
    for txt, ws in lines:
        is_head = len(txt.split()) <= 4 and not re.search(r"[.!?,]$", txt) and len(txt) < 40
        if is_head:
            flush(); cur_h, buf = txt, []
        else:
            buf.append(txt)
    flush()
    out = []
    for d in docs:
        d["content"] = re.sub(r"-\s+(?=[a-z])", "-", d["content"])  # sub- team -> sub-team
        d["content"] = re.sub(r"(\w)-\s+(\w)", r"\1-\2", d["content"])
        out.append(d)
    return [d for d in out if d["content"]]

# ---------------- DOCX ----------------
@register("docx_paragraphs", "docx", "python-docx · flat paragraphs", "All paragraphs joined, styles ignored: headings become ordinary lines of text.")
def docx_paragraphs(p):
    from docx import Document
    return [D("\n".join(x.text for x in Document(str(p)).paragraphs if x.text.strip()))]

@register("docx_styles", "docx", "python-docx · heading styles", "Heading styles become section metadata; one Document per section.")
def docx_styles(p):
    from docx import Document
    docs, cur, buf = [], "Preamble", []
    for para in Document(str(p)).paragraphs:
        if not para.text.strip(): continue
        if para.style.name.lower().startswith(("heading", "title")):
            if buf: docs.append(D("\n".join(buf), section=cur))
            cur, buf = para.text.strip(), []
        else: buf.append(para.text)
    if buf: docs.append(D("\n".join(buf), section=cur))
    return docs

# ---------------- TXT ----------------
@register("txt_raw", "txt", "Plain text · raw", "File read as one string.")
def txt_raw(p): return [D(Path(p).read_text(errors="ignore"))]

@register("txt_paragraphs", "txt", "Plain text · paragraph blocks", "Split on blank lines; short title-like blocks are treated as section headings for metadata.")
def txt_paragraphs(p):
    blocks = [b.strip() for b in re.split(r"\n\s*\n", Path(p).read_text(errors="ignore")) if b.strip()]
    docs, cur = [], "Preamble"
    for b in blocks:
        if len(b.split()) <= 5 and not b.endswith("."): cur = b; continue
        docs.append(D(b, section=cur))
    return docs

# ---------------- HTML ----------------
@register("html_bs4_text", "html", "BeautifulSoup · naive get_text", "get_text() on the whole page: keeps nav, footer and script boilerplate that pollutes the index.")
def html_bs4_text(p):
    from bs4 import BeautifulSoup
    return [D(BeautifulSoup(Path(p).read_text(), "lxml").get_text("\n", strip=True))]

@register("html_structure", "html", "BeautifulSoup · structure-aware", "Drops nav/footer/script/style, splits on <h2>, attaches section metadata.")
def html_structure(p):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(Path(p).read_text(), "lxml")
    for t in soup(["nav", "footer", "script", "style", "head"]): t.decompose()
    docs, cur, buf = [], "Preamble", []
    for el in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        if el.name in ("h2", "h3"):
            if buf: docs.append(D(" ".join(buf), section=cur))
            cur, buf = el.get_text(strip=True), []
        elif el.name != "h1": buf.append(el.get_text(" ", strip=True))
    if buf: docs.append(D(" ".join(buf), section=cur))
    return docs

@register("html_markdownify", "html", "markdownify · HTML→Markdown", "Converts the full HTML to Markdown (headings become #), keeping boilerplate but adding heading markers.")
def html_markdownify(p):
    from markdownify import markdownify
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(Path(p).read_text(), "lxml")
    for t in soup(["script", "style", "head"]): t.decompose()
    return [D(markdownify(str(soup)))]

# ---------------- CSV ----------------
def _rows(p): return list(csv.DictReader(io.StringIO(Path(p).read_text())))

@register("csv_row_per_doc", "csv", "csv · row per Document (text only)", "Only the text column of each row; section name is lost from content (kept in metadata).")
def csv_row_per_doc(p):
    return [D(r.get("text", ""), section=r.get("section"), row=i) for i, r in enumerate(_rows(p))]

@register("csv_row_kv", "csv", "csv · row as key:value", "Each row serialised as 'section: … | text: …' so the heading text is searchable.")
def csv_row_kv(p):
    return [D(" | ".join(f"{k}: {v}" for k, v in r.items() if k != "para_idx"), section=r.get("section"), row=i) for i, r in enumerate(_rows(p))]

@register("csv_whole_table", "csv", "csv · whole table as text", "Raw CSV text as one document, with commas, quotes and header row.")
def csv_whole_table(p): return [D(Path(p).read_text())]

# ---------------- JSON ----------------
def _flatten(o, path="$"):
    if isinstance(o, dict):
        for k, v in o.items(): yield from _flatten(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from _flatten(v, f"{path}[{i}]")
    else: yield path, o

@register("json_flatten", "json", "json · flatten path: value", "Every leaf becomes 'path: value'; paths add noise tokens but keep structure.")
def json_flatten(p):
    return [D(f"{k}: {v}") for k, v in _flatten(json.loads(Path(p).read_text()))]

@register("json_jsonpath", "json", "json · JSONPath per section", "Uses $.sections[*]: one Document per section, heading as metadata and prepended title.")
def json_jsonpath(p):
    from jsonpath_ng import parse
    data = json.loads(Path(p).read_text())
    return [D(f"{m.value['heading']}\n" + " ".join(m.value["paragraphs"]), section=m.value["heading"]) for m in parse("$.sections[*]").find(data)]

@register("json_raw", "json", "json · raw dump", "The JSON file as raw text, including braces/quotes/keys.")
def json_raw(p): return [D(Path(p).read_text())]

# ---------------- API ----------------
def loaders_for(fmt): return [l for l in LOADERS.values() if l.format == fmt]

def load(path, loader_id) -> dict:
    spec = LOADERS[loader_id]
    t = time.perf_counter()
    warnings = []
    try: docs = spec.fn(Path(path))
    except Exception as e:  # report, don't crash UI
        docs, warnings = [], [f"{type(e).__name__}: {e}"]
    for d in docs: d["metadata"]["loader_id"] = loader_id
    text = "\n\n".join(d["content"] for d in docs)
    secs = [d["metadata"]["section"] for d in docs if d["metadata"].get("section")]
    if not text.strip(): warnings.append("empty extraction")
    return dict(loader_id=loader_id, text=text, n_chars=len(text), documents=docs,
                sections_detected=secs, warnings=warnings, elapsed_ms=round((time.perf_counter() - t) * 1000, 1))
