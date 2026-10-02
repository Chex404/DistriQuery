"""
EXPERIMENT: Cross-Process Cache Staleness

HYPOTHESIS
    A semantic cache that tracks corpus state via an in-memory,
    Pipeline-local counter will NEVER detect changes made by a different
    process - the API server and the ingestion worker are separate
    processes with separate memory (the same architectural fact this
    project's design has been built around since Phase D). A counter
    incremented only inside ingest_document()/ingest_video() - which
    only the WORKER calls - never moves in the API server's own process,
    so a cached answer could be served indefinitely stale. Using the
    REAL, shared vector store's chunk count instead correctly detects
    cross-process changes, the same mechanism that already makes a
    worker's writes visible to the API's reads for retrieval itself.

SETUP
    Two separate scenarios, same SemanticCache class, same underlying
    data - only HOW "corpus version" is computed differs:
    - BROKEN: an in-memory counter local to one process, simulating the
      original design
    - FIXED: len(shared_vector_store), queried fresh each time

    In both scenarios, a question is cached, then a SEPARATE process
    (simulated) ingests new content into the shared vector store, then
    the same question is asked again.

METRICS
    Does the cache correctly detect the staleness (miss) or incorrectly
    serve the stale cached answer (hit)?

Usage:
    python -m distriquery.experiments.cross_process_cache_staleness
"""

from distriquery.embedder import HashingEmbedder
from distriquery.semantic_cache import SemanticCache


class SharedVectorStore:
    """Stands in for the real, shared Qdrant collection both the API
    server and the worker process actually point at in production."""

    def __init__(self):
        self._count = 4

    def __len__(self):
        return self._count

    def worker_ingests_more_content(self, new_count):
        self._count = new_count


def main():
    print(__doc__)
    embedder = HashingEmbedder(dim=64)

    print("RESULTS")

    print("  Scenario 1: BROKEN (in-memory counter, local to one process)")
    shared_store_1 = SharedVectorStore()
    cache_broken = SemanticCache(embedder, similarity_threshold=0.99)
    api_process_local_counter = 0  # only the WORKER process would ever increment this, in the original design
    cache_broken.put("what is kafka", "Kafka is a streaming platform", current_corpus_version=api_process_local_counter)

    shared_store_1.worker_ingests_more_content(87)  # a SEPARATE process ingests new content

    broken_result = cache_broken.get("what is kafka", current_corpus_version=api_process_local_counter)
    broken_is_stale = broken_result is not None
    print(f"    Cache result after cross-process ingestion: {broken_result!r}")
    print(f"    Incorrectly served a stale answer: {broken_is_stale}")

    print()
    print("  Scenario 2: FIXED (queries the REAL shared store directly)")
    shared_store_2 = SharedVectorStore()
    cache_fixed = SemanticCache(embedder, similarity_threshold=0.99)
    cache_fixed.put("what is kafka", "Kafka is a streaming platform", current_corpus_version=len(shared_store_2))

    shared_store_2.worker_ingests_more_content(87)  # the SAME separate-process ingestion

    fixed_result = cache_fixed.get("what is kafka", current_corpus_version=len(shared_store_2))
    fixed_is_stale = fixed_result is None
    print(f"    Cache result after cross-process ingestion: {fixed_result!r}")
    print(f"    Correctly detected as stale: {fixed_is_stale}")

    print(
        "\nINTERPRETATION\n"
        "    Both scenarios use the IDENTICAL SemanticCache class and the\n"
        "    IDENTICAL underlying scenario - a separate process ingesting new\n"
        "    content after a question was cached. The only difference is WHAT\n"
        "    VALUE gets passed as the corpus fingerprint. An in-memory counter\n"
        "    is fundamentally the wrong kind of value for a multi-process\n"
        "    system - it can only ever reflect changes made by the SAME\n"
        "    process that holds it. Reading len(vector_store) instead works\n"
        "    correctly because it queries the real, shared backing store\n"
        "    fresh every time, the same source of truth every other\n"
        "    cross-process guarantee in this project (retrieval itself,\n"
        "    idempotency, delete-by-source) is already built on."
    )


if __name__ == "__main__":
    main()