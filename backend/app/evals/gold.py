import json
from ..config import DATA
FILES = {"v1": "gold_v1.jsonl", "sample_v2": "gold_sample_v2.jsonl", "real_ai_index_v1": "gold_real_ai_index_v1.jsonl"}
def load_gold(split="all", name="v1"):
    items = [json.loads(l) for l in open(DATA / "gold" / FILES[name])]
    return items if split == "all" else [i for i in items if i["split"] == split]
