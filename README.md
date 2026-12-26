# DocsPilot

Ask a question about [FastAPI](https://fastapi.tiangolo.com) and get an answer written only
from the official docs, with links to the sources. It is a RAG (retrieval-augmented
generation) system whose search is written from scratch in Python, without LangChain or a
vector database.

**Live demo:** add your link here

## How it works

```
BUILD ONCE   docs -> clean -> split at headings -> embed -> data/index
EACH QUESTION   question -> vector search + BM25 keyword search -> merge (RRF)
                -> off-topic check -> LLM writes a cited answer
```

| File | Job |
| --- | --- |
| `scripts/prepare_docs.py` | Cleans the docs and puts the code examples back in |
| `app/chunking.py` | Splits pages into 1,789 chunks at their headings |
| `app/models.py` | Runs the embedding model (all-MiniLM-L6-v2, ONNX) |
| `app/search.py` | Vector search, BM25, and rank fusion |
| `app/generate.py` | Prompt, LLM call, citation check |
| `app/main.py` | FastAPI app and web page |
| `scripts/evaluate.py` | Measures every search version |

## Results

50 hand-labelled questions, measured on a 2-core CPU:

| Version | Hit@1 | Hit@5 | MRR | Time per question |
| --- | --- | --- | --- | --- |
| Keyword only (BM25) | 34% | 66% | 0.46 | 1 ms |
| Vector only | 68% | 82% | 0.74 | 2 ms |
| **Both merged (used in the app)** | 66% | **90%** | **0.76** | 5 ms |
| Both + cross-encoder reranker | 64% | 90% | 0.75 | 1,373 ms |

- **The reranker was left out.** It found no more correct answers and took over 250 times longer.
- **Off-topic questions:** the similarity check refused 8 of 12 and refused no real question.
  The LLM's instructions are the second check for the rest.

Limits: 50 questions is a small test, so a gap of one or two questions (2 to 4 points) is
noise. The off-topic limit was chosen on these same questions. The score covers search only,
not the wording of the LLM's answers.

## Run it

You need Python 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/download_models.py
cp .env.example .env               # Windows: copy .env.example .env
python -m uvicorn app.main:app --env-file .env
```

Open http://localhost:8000. Without an API key it still works, but shows matching sections
instead of a written answer. Any provider with an OpenAI-compatible API will work.

```bash
python -m pytest                              # tests
python scripts/download_models.py --all       # also gets the reranker
python scripts/evaluate.py --misses           # the table above, plus the failures
python scripts/build_index.py                 # rebuild after changing docs or chunking
```

## Credits

The FastAPI docs in `data/docs` are by Sebastián Ramírez, under the MIT License (copy included).
Models: `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` from sentence-transformers, Apache 2.0.
