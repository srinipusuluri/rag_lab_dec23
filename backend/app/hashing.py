import hashlib, json
def config_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]
def sha256_file(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
