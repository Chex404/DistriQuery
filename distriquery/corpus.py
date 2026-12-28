"""Corpus fingerprint used to invalidate the semantic cache.

The fingerprint covers only documents whose status is "ingested", paired with
their version. The version is bumped at UPLOAD time, before the worker has
touched the vector store, so counting every document would change the
fingerprint too early: a question asked during that gap is answered from the
OLD content but cached under the NEW fingerprint, and stays wrong after the
worker finishes (same chunk count, same version, same fingerprint).

Counting only ingested documents makes the fingerprint change twice: when the
upload takes the document out of the set (status "pending"), and again when the
worker puts it back (status "ingested", new version). An answer cached in the
gap is therefore discarded as soon as ingestion completes.
"""

import hashlib

from distriquery.db.models import Document


def compute_corpus_fingerprint(db, tenant_id: int) -> str:
    rows = (
        db.query(Document.id, Document.version)
        .filter(Document.tenant_id == tenant_id, Document.status == "ingested")
        .order_by(Document.id)
        .all()
    )
    return hashlib.sha256(repr([(i, v) for i, v in rows]).encode("utf-8")).hexdigest()
