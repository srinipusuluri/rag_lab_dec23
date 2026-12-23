import re
ABBR = ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "vs.", "e.g.", "i.e."]
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"])")
def split_sentences(text: str) -> list[str]:
    t = text.replace("\n", " ")
    for a in ABBR: t = t.replace(a, a.replace(".", "\u2024"))     # protect abbreviation dots
    return [s.replace("\u2024", ".").strip() for s in _SENT.split(t) if s.strip()]
