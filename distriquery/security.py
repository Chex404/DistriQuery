"""API-key hashing.

Tenant API keys are long random tokens (128 bits from secrets.token_hex(16)),
so a fast, unsalted SHA-256 is appropriate: there is no low-entropy secret to
brute-force, and it lets the database look a tenant up by an indexed equality
match. Only the hash is stored; the plaintext key is shown to the operator once,
when the tenant is created.
"""

import hashlib


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()
