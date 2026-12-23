import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY")
GEN_MODEL = os.environ.get("RAG_GEN_MODEL", "claude-sonnet-5-5")
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", "claude-haiku-5-5")
