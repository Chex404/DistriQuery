from distriquery.corpus import compute_corpus_fingerprint
from distriquery.db.models import Document, Tenant
from distriquery.security import hash_api_key


def test_fingerprint_changes_at_upload_and_again_when_ingestion_completes(db_session_factory):
    """Regression for the stale-cache-in-the-gap bug: the fingerprint must differ before
    the re-upload, during the pending gap, and after the worker finishes, even when the
    chunk count and final version are unchanged by ingestion itself."""
    db = db_session_factory()
    try:
        tenant = Tenant(name="acme", api_key=hash_api_key("k"))
        db.add(tenant)
        db.commit()
        doc = Document(tenant_id=tenant.id, source="uploads/1/policy.txt", version=1, status="ingested")
        db.add(doc)
        db.commit()

        before = compute_corpus_fingerprint(db, tenant.id)           # policy v1 (20 days) ingested

        doc.version, doc.status = 2, "pending"                       # re-upload: version bumped first
        db.commit()
        gap = compute_corpus_fingerprint(db, tenant.id)              # worker has not run yet

        doc.status = "ingested"                                      # worker finished
        db.commit()
        after = compute_corpus_fingerprint(db, tenant.id)

        assert before != gap
        assert gap != after      # the old design had gap == after, so the gap answer survived
        assert before != after
    finally:
        db.close()


def test_fingerprint_ignores_failed_documents_and_other_tenants(db_session_factory):
    db = db_session_factory()
    try:
        a = Tenant(name="a", api_key=hash_api_key("ka"))
        b = Tenant(name="b", api_key=hash_api_key("kb"))
        db.add_all([a, b])
        db.commit()
        db.add(Document(tenant_id=a.id, source="x", version=1, status="ingested"))
        db.commit()
        base = compute_corpus_fingerprint(db, a.id)

        db.add(Document(tenant_id=a.id, source="y", version=1, status="failed"))
        db.add(Document(tenant_id=b.id, source="z", version=1, status="ingested"))
        db.commit()

        assert compute_corpus_fingerprint(db, a.id) == base
    finally:
        db.close()
