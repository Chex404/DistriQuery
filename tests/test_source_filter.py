from distriquery.chunker import Chunk
from distriquery.embedder import HashingEmbedder
from distriquery.retriever import HybridRetriever
from distriquery.vectorstore import InMemoryVectorStore


def _build_retriever():
    embedder = HashingEmbedder(dim=128)
    store = InMemoryVectorStore()

    chunks = [
        Chunk(chunk_id="v0", text="First at 10 a hit and run caught on camera", source=r"uploads\2\videoplayback.mp4", position=0),
        Chunk(chunk_id="n0", text="Clarity matters but so does urgency", source=r"uploads\2\Neso Academy.docx", position=0),
        Chunk(chunk_id="n1", text="Managing yourself through discipline and clear goals", source=r"uploads\2\Neso Academy.docx", position=1),
    ]
    vectors = embedder.embed([c.text for c in chunks])
    store.add(chunks, vectors)

    return HybridRetriever(embedder, store)


def test_no_source_filter_searches_everything():
    retriever = _build_retriever()
    results = retriever.retrieve("hit and run", top_k=10)
    sources = {r.chunk.source for r in results}
    assert len(sources) == 2


def test_source_filter_restricts_to_matching_source_only():
    retriever = _build_retriever()
    results = retriever.retrieve("anything", top_k=10, source_filter="videoplayback")
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "v0"


def test_source_filter_is_case_insensitive():
    retriever = _build_retriever()
    results = retriever.retrieve("anything", top_k=10, source_filter="VIDEOPLAYBACK")
    assert len(results) == 1


def test_source_filter_is_substring_not_exact_match():
    retriever = _build_retriever()
    results = retriever.retrieve("anything", top_k=10, source_filter="Neso Academy")
    assert len(results) == 2
    assert all("Neso Academy" in r.chunk.source for r in results)


def test_source_filter_matching_nothing_returns_empty_not_error():
    retriever = _build_retriever()
    results = retriever.retrieve("anything", top_k=10, source_filter="does_not_exist.pdf")
    assert results == []


def test_source_filter_excludes_other_sources_even_if_more_relevant():
    retriever = _build_retriever()
    results = retriever.retrieve("hit and run", top_k=10, source_filter="Neso Academy")
    assert all(r.chunk.chunk_id != "v0" for r in results)