from distriquery.db.models import Tenant
from distriquery.security import hash_api_key


def test_hash_is_deterministic_64_hex_and_not_the_key():
    h = hash_api_key("abc123")
    assert h == hash_api_key("abc123")
    assert len(h) == 64
    assert h != "abc123"
    assert hash_api_key("abc124") != h


def test_database_stores_hash_not_plaintext_and_hash_is_not_a_usable_key(
    client, create_tenant_helper, db_session_factory
):
    tenant_id, api_key = create_tenant_helper(name="acme")

    db = db_session_factory()
    try:
        stored = db.query(Tenant).filter(Tenant.id == tenant_id).one().api_key
    finally:
        db.close()

    assert stored != api_key
    assert stored == hash_api_key(api_key)

    # The real key authenticates; the stored hash must NOT work as a key.
    ok = client.post("/query", json={"question": "hello"}, headers={"X-API-Key": api_key})
    assert ok.status_code != 401
    leaked = client.post("/query", json={"question": "hello"}, headers={"X-API-Key": stored})
    assert leaked.status_code == 401
