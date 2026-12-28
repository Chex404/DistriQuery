"""FastAPI application — Phase D.

/documents no longer does the actual parsing/chunking/embedding — it
saves the file, creates a "pending" Document row, and publishes an event
to Kafka. A separate process (scripts/ingestion_worker.py) consumes that
event and does the real work, writing to the same Qdrant collection this
API's /query endpoint reads from.
"""

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from distriquery.api.auth import get_current_tenant
from distriquery.config import settings
from distriquery.db.models import Document, Tenant
from distriquery.db.session import get_db
from distriquery.content_type import is_supported_file
from distriquery.corpus import compute_corpus_fingerprint
from distriquery.pipeline import Pipeline
from distriquery.tenancy import get_pipeline_for_tenant

app = FastAPI(title="DistriQuery API", version="phase-d")

_kafka_producer = None


def get_kafka_producer():
    global _kafka_producer
    if _kafka_producer is None:
        from kafka import KafkaProducer

        _kafka_producer = KafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
    return _kafka_producer


def get_tenant_pipeline(tenant: Tenant = Depends(get_current_tenant)) -> Pipeline:
    return get_pipeline_for_tenant(tenant.id)


def _upload_dir() -> Path:
    path = Path(os.environ.get("UPLOAD_DIR", "uploads"))
    path.mkdir(parents=True, exist_ok=True)
    return path

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = Field(default=None, ge=1)
    rerank: Optional[bool] = None
    use_agent: Optional[bool] = None
    source: Optional[str] = None
    include_visual: Optional[bool] = False
    visual_top_k: Optional[int] = 1

@app.get("/health")
def health():
    return {"status": "ok"}


def _safe_filename(filename) -> str:
    """Reduce a client-supplied filename to a bare file name.

    The name comes from the client, so it can contain directory parts
    ("../1/policy.txt"), an absolute path ("/etc/x.txt", which pathlib's
    `/` operator treats as REPLACING the base directory), or Windows
    separators. Keep only the final component.
    """
    name = Path((filename or "").replace("\\", "/")).name
    if name in ("", ".", ".."):
        raise HTTPException(status_code=400, detail="Invalid file name.")
    return name


@app.post("/documents")
def upload_document(
    file: UploadFile,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    producer=Depends(get_kafka_producer),
):
    filename = _safe_filename(file.filename)
    if not is_supported_file(filename):
        extension = Path(filename).suffix.lower()
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{extension}'.",
        )
    
    tenant_dir = _upload_dir() / str(tenant.id)
    tenant_dir.mkdir(parents=True, exist_ok=True)
    dest_path = tenant_dir / filename
    # Defence in depth: the final path must stay inside this tenant's folder.
    if tenant_dir.resolve() not in dest_path.resolve().parents:
        raise HTTPException(status_code=400, detail="Invalid file name.")
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    existing = (
        db.query(Document)
        .filter(Document.tenant_id == tenant.id, Document.source == str(dest_path))
        .one_or_none()
    )
    if existing:
        existing.version += 1
        existing.status = "pending"
        document = existing
    else:
        document = Document(tenant_id=tenant.id, source=str(dest_path), version=1, status="pending")
        db.add(document)

    db.commit()
    db.refresh(document)

    event = {
        "event_id": str(uuid.uuid4()),
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": str(dest_path),
        "version": document.version,
    }
    future = producer.send(settings.kafka_ingestion_topic, event)
    future.get(timeout=10)

    return {
        "document_id": document.id,
        "tenant_id": tenant.id,
        "source": document.source,
        "version": document.version,
        "status": document.status,
    }


@app.get("/documents/{document_id}")
def get_document_status(
    document_id: int,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id, Document.tenant_id == tenant.id)
        .one_or_none()
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "document_id": document.id,
        "source": document.source,
        "version": document.version,
        "status": document.status,
        "chunk_count": document.chunk_count,
    }


@app.post("/query")
def query(
    request: QueryRequest,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    pipeline: Pipeline = Depends(get_tenant_pipeline),
):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="'question' must not be empty")

    if request.include_visual and pipeline.visual_indexes:
        # The worker re-ingests in a different process, so check the shared
        # DB version and drop any visual index built from an older upload.
        rows = db.query(Document.source, Document.version).filter(Document.tenant_id == tenant.id).all()
        pipeline.drop_stale_visual_indexes({src: ver for src, ver in rows})

    # Shared-state corpus fingerprint over the tenant's INGESTED documents (id, version).
    # It changes when an upload makes a document pending and again when the worker
    # finishes, so an answer cached in between is discarded (see distriquery/corpus.py).
    corpus_fingerprint = compute_corpus_fingerprint(db, tenant.id)

    payload = pipeline.answer(
        request.question,
        corpus_fingerprint=corpus_fingerprint,
        top_k=request.top_k,
        rerank=request.rerank,
        use_agent=request.use_agent,
        source_filter=request.source,
        include_visual=request.include_visual,
        visual_top_k=request.visual_top_k,
    )
    return payload.to_dict()

@app.post("/documents/{document_id}/visual-index")
def build_visual_index(
    document_id: int,
    db: Session = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    pipeline: Pipeline = Depends(get_tenant_pipeline),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id, Document.tenant_id == tenant.id)
        .one_or_none()
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    output_dir = str(Path(document.source).parent / "frames" / Path(document.source).stem)
    frame_count = pipeline.build_visual_index(
        document.source, output_dir=output_dir, version=document.version
    )

    return {"document_id": document.id, "frames_indexed": frame_count}