from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from .api import routes_docs
app = FastAPI(title="RAG Lab")
# Only the local UI may call the API from a browser (the Vite dev server proxies /api, so no cross-origin access is needed at all).
app.add_middleware(CORSMiddleware, allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$", allow_methods=["*"], allow_headers=["*"])

@app.exception_handler(RequestValidationError)
async def _validation(request: Request, exc: RequestValidationError):
    # drop the offending input from the error body: it may be a secret (API key) and must never be echoed
    return JSONResponse(status_code=422, content=dict(detail=[{k: v for k, v in e.items() if k not in ("input", "ctx")} for e in exc.errors()]))

app.include_router(routes_docs.r)
try:
    from .api import routes_memory, routes_evals
    app.include_router(routes_memory.r); app.include_router(routes_evals.r)
except ImportError:
    pass
