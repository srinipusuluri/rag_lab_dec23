PY=.venv/bin/python
setup:
	python3 -m venv .venv && .venv/bin/pip install -q -r backend/requirements.txt && cd web && npm ci && cd .. && $(PY) scripts/gen_formats.py
dev:
	./scripts/dev.sh
test:
	cd backend && ../$(PY) -m pytest -q && cd ../web && npx tsc -b
sweep:
	cd backend && ../$(PY) -m app.evals.cli $(EXP)
paper:
	$(PY) scripts/build_paper.py
gold-real:
	$(PY) scripts/build_gold_real.py
sweep-real:
	cd backend && ../$(PY) -m app.evals.cli r1_loaders r2a_chunk_size r2b_chunk_strategy r3_methods r4_embeddings r8_model_combos r7_rag_with_llm r6_top_p_top_k r5_temperature r9_top_p r10_top_k r11_hybrid_alpha r12_mmr_lambda r13_rewriter_reranker_offline r14_rewriter_reranker_llm
paper-real:
	$(PY) scripts/build_paper_real.py
