import os
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .ingest import IngestConfig, Ingestor

# Optional OpenAI usage: if OPENAI_API_KEY set, responses will be generated via OpenAI.
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))
if USE_OPENAI:
    from openai import OpenAI
    openai_client = OpenAI()

app = FastAPI(title="AI-PDF-RAG")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cfg = IngestConfig(
    embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    index_path=os.getenv("FAISS_INDEX_PATH", "data/faiss.index"),
    metadata_path=os.getenv("METADATA_PATH", "data/metadata.jsonl"),
)
ingestor = Ingestor(cfg)


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5


@app.get("/status")
async def status():
    return ingestor.status()


@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    results = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=422, detail=f"{f.filename} is not a PDF")
        content = await f.read()
        os.makedirs("/tmp/uploads", exist_ok=True)
        tmp_path = os.path.join("/tmp/uploads", f.filename)
        with open(tmp_path, "wb") as out:
            out.write(content)
        res = ingestor.ingest_pdf(tmp_path)
        results.append({"file": f.filename, **res})
    return {"ingested": results, **ingestor.status()}


def build_prompt(question: str, contexts):
    header = (
        "You are a strict RAG assistant. Answer only from the provided excerpts.\n"
        "If the answer isn't in the excerpts, reply: 'I don't know based on the uploaded documents.'\n"
        "Cite sources like [pdf - page].\n\n"
        "Excerpts:\n"
    )
    ctx_lines = []
    for i, (_, meta) in enumerate(contexts, start=1):
        ctx_lines.append(f"---\n[{i}] {meta['pdf']} - page {meta['page']}\n{meta['text']}")
    ctx = "\n".join(ctx_lines)
    return f"{header}{ctx}\n\nQuestion: {question}\nAnswer:"


@app.post("/query")
async def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="Empty question")
    hits = ingestor.search(req.question, top_k=req.top_k or 5)

    if USE_OPENAI:
        prompt = build_prompt(req.question, hits)
        completion = openai_client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "system", "content": "You answer strictly from context."},
                      {"role": "user", "content": prompt}],
            temperature=0.0,
        )
        answer = completion.choices[0].message.content
    else:
        snippets = " \n\n".join([m[1]["text"] for m in hits])
        answer = "(No LLM configured) Here are the most relevant excerpts: \n\n" + snippets

    sources = [
        {
            "pdf": meta["pdf"],
            "page": meta["page"],
            "chunk": meta["chunk"],
            "preview": meta["text"][:200],
        }
        for _, meta in hits
    ]
    return {"answer": answer, "sources": sources}
