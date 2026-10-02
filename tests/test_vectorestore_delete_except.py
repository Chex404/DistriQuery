from distriquery.chunker import Chunk
from distriquery.vectorstore import InMemoryVectorStore


def _add_chunks(store, specs):
    chunks = [Chunk(chunk_id=cid, text=text, source=source, position=i) for i, (cid, text, source) in enumerate(specs)]
    import numpy as np

    vectors = np.zeros((len(chunks), 4))
    store.add(chunks, vectors)
    return chunks


def test_keeps_only_specified_ids_for_matching_source():
    store = InMemoryVectorStore()
    _add_chunks(
        store,
        [
            ("keep-me", "a", "doc.txt"),
            ("delete-me-1", "b", "doc.txt"),
            ("delete-me-2", "c", "doc.txt"),
        ],
    )

    store.delete_by_source_except("doc.txt", keep_chunk_ids={"keep-me"})

    remaining_ids = {c.chunk_id for c in store.get_all_chunks()}
    assert remaining_ids == {"keep-me"}


def test_does_not_touch_other_sources():
    store = InMemoryVectorStore()
    _add_chunks(
        store,
        [
            ("a1", "a", "doc1.txt"),
            ("b1", "b", "doc2.txt"),
        ],
    )

    store.delete_by_source_except("doc1.txt", keep_chunk_ids=set())

    remaining_ids = {c.chunk_id for c in store.get_all_chunks()}
    assert remaining_ids == {"b1"}  # doc2.txt's chunk untouched, even though doc1.txt's got deleted


def test_keeping_all_ids_deletes_nothing():
    store = InMemoryVectorStore()
    chunks = _add_chunks(store, [("a1", "a", "doc.txt"), ("a2", "b", "doc.txt")])

    store.delete_by_source_except("doc.txt", keep_chunk_ids={c.chunk_id for c in chunks})

    assert len(store) == 2


def test_keeping_no_ids_deletes_everything_for_that_source():
    store = InMemoryVectorStore()
    _add_chunks(store, [("a1", "a", "doc.txt")])

    store.delete_by_source_except("doc.txt", keep_chunk_ids=set())

    assert len(store) == 0


def test_on_nonexistent_source_is_a_safe_noop():
    store = InMemoryVectorStore()
    _add_chunks(store, [("a1", "a", "doc.txt")])

    store.delete_by_source_except("does_not_exist.txt", keep_chunk_ids=set())

    assert len(store) == 1  # unaffected