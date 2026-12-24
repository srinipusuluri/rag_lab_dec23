"""Render whitepaper.html to PDF with headless Chrome (all <details> expanded).
Usage: python scripts/make_pdf.py   -> whitepaper.pdf"""
import subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PRINT_CSS = "<style>@media print{body{max-width:none;margin:0 6mm;font-size:13px}figure,table,tr{break-inside:avoid}h2,h3{break-after:avoid}details>summary{display:none}a{color:inherit;text-decoration:none}}</style>"
def render(name):
    src = ROOT / f"{name}.html"
    if not src.exists(): print("skip", name); return
    with tempfile.TemporaryDirectory() as td:
        html = src.read_text().replace("<details>", "<details open>").replace("</head>", PRINT_CSS + "</head>", 1)
        tmp = Path(td) / f"{name}.html"; tmp.write_text(html)
        # symlink assets the paper references (paper/figs, rag-flow.png)
        for a in ("paper", "rag-flow.png"):
            if (ROOT / a).exists(): (Path(td) / a).symlink_to(ROOT / a)
        out = ROOT / f"{name}.pdf"
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={td}/profile", f"--print-to-pdf={out}", f"file://{tmp}"], check=True, capture_output=True, timeout=180)
        print("wrote", out, f"{out.stat().st_size // 1024} KB")
for n in sys.argv[1:] or ["whitepaper"]: render(n)
