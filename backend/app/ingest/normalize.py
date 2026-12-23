import re
def normalize_for_match(s: str) -> str:
    s = s.lower()
    s = re.sub(r"-\s*\n\s*", "-", s)           # hyphen + newline -> hyphen
    s = re.sub(r"(?<=[a-z])-\s*(?=[a-z])", "", s)   # join hyphenated compounds and line-break hyphenation
    s = re.sub(r"[^a-z0-9: ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
def norm_tokens(s: str) -> list[str]:
    return normalize_for_match(s).split()
