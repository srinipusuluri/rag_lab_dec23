"""Generate the same handbook content in pdf/docx/txt/html/csv/json from data/canonical/handbook.json."""
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main(canonical=ROOT / "data/canonical/handbook.json", out=ROOT / "data/generated"):
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(Path(canonical).read_text())
    # json
    (out / "handbook.json").write_text(json.dumps(d, indent=2))
    # txt
    lines = [d["title"], ""]
    for s in d["sections"]:
        lines += [s["heading"], ""] + [p for p in s["paragraphs"]] + [""]
    (out / "handbook.txt").write_text("\n".join(lines))
    # csv
    with open(out / "handbook.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["section", "para_idx", "text"])
        for s in d["sections"]:
            for i, p in enumerate(s["paragraphs"]):
                w.writerow([s["heading"], i, p])
    # html (deliberate nav/footer/script boilerplate = parser stress test)
    h = ["<html><head><title>%s</title><script>var track=1; console.log('analytics');</script></head><body>" % d["title"],
         "<nav>Home | About | Join Now | Sponsors | Contact | Login</nav>", "<main><h1>%s</h1>" % d["title"]]
    for s in d["sections"]:
        h.append("<h2>%s</h2>" % s["heading"])
        h += ["<p>%s</p>" % p.replace('"', "&quot;") for p in s["paragraphs"]]
    h.append("</main><footer>Copyright Circuit Owls. All rights reserved. Privacy Policy | Terms | Cookie Settings</footer></body></html>")
    (out / "handbook.html").write_text("\n".join(h))
    # docx
    from docx import Document
    doc = Document(); doc.add_heading(d["title"], 0)
    for s in d["sections"]:
        doc.add_heading(s["heading"], 1)
        for p in s["paragraphs"]: doc.add_paragraph(p)
    doc.save(out / "handbook.docx")
    # pdf (reportlab, regenerated; the original is data/source/handbook.pdf)
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    st = getSampleStyleSheet(); els = [Paragraph(d["title"], st["Title"])]
    for s in d["sections"]:
        els.append(Paragraph(s["heading"], st["Heading2"]))
        els += [Paragraph(p.replace("&", "&amp;"), st["BodyText"]) for p in s["paragraphs"]] + [Spacer(1, 6)]
    SimpleDocTemplate(str(out / "handbook.pdf"), pagesize=letter).build(els)
    print("generated:", sorted(p.name for p in out.iterdir()))

if __name__ == "__main__":
    main()
