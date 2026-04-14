from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal
import uvicorn
from pipeline import RegulatoryRAGPipeline

app = FastAPI(title="Regulatory RAG API", version="1.0.0")
pipeline = RegulatoryRAGPipeline()
pipeline.load_existing()


class QueryRequest(BaseModel):
    question: str
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(req: QueryRequest):
    try:
        return pipeline.query(req.question, mode=req.mode)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)