"""Pipeline.

Ties the whole system together: ingest_document() runs load -> chunk ->
embed -> store, and answer() runs plan -> retrieve -> rerank -> generate.

Phase F adds an opt-in query planner (Theory Primer, Part 3.4) that routes
each query to a strategy before any retrieval happens:
- "tool": skip retrieval and generation entirely — a tool answers directly.
- "multi_hop": chain evidence across multiple retrieval hops.
- "direct": the existing hybrid+rerank pipeline from Phase E, unchanged.

use_agent defaults to False (via settings.agent_enabled), so every
existing call site and test keeps working exactly as before unless this
is explicitly turned on — same toggle pattern as Phase E's `rerank` flag.
"""

import time
from dataclasses import asdict, dataclass, field, replace
from typing import List
import hashlib

from distriquery.agents.multi_hop import MultiHopRetriever
from distriquery.agents.planner import HeuristicQueryPlanner, PlanDecision
from distriquery.agents.tools import get_tool
from distriquery.chunker import chunk_text
from distriquery.config import Settings, settings as default_settings
from distriquery.embedder import Embedder, get_embedder
from distriquery.generator import FakeLLMClient, LLMClient, build_prompt, get_llm_client
from distriquery.loader import load_document
from distriquery.reranker import Reranker, get_reranker
from distriquery.retriever import HybridRetriever
from distriquery.vectorstore import InMemoryVectorStore, SearchResult, VectorStore
from distriquery.video.chunker import chunk_transcript
from distriquery.video.transcriber import get_transcriber
from distriquery.video.enrich import enrich_transcript_with_ocr
from distriquery.video.ocr import get_ocr_extractor
from distriquery.agents.planner import get_query_planner
from distriquery.semantic_cache import SemanticCache
from distriquery.visual_index import build_visual_index_from_video, get_clip_encoder
from distriquery.agents.query_rewriter import get_query_rewriter


@dataclass
class Citation:
    chunk_id: str
    source: str
    position: int
    snippet: str
    start_time: float = None
    end_time: float = None


@dataclass
class RetrievalTrace:
    strategy: str  # "hybrid" | "multi_hop" | "tool"
    reranked: bool
    chunks_considered: int
    chunks_used: int
    cache_hit: bool = False
    rewritten_query: str = None


@dataclass
class AnswerPayload:
    answer: str
    citations: List[Citation]
    retrieval: RetrievalTrace
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    def __init__(
        self,
        settings: Settings = None,
        embedder: Embedder = None,
        llm_client: LLMClient = None,
        vector_store: VectorStore = None,
        reranker: Reranker = None,
        query_planner: HeuristicQueryPlanner = None,
    ):
        self.settings = settings or default_settings
        self.embedder = embedder or get_embedder(
            self.settings.embedding_backend,
            dim=self.settings.embedding_dim,
            model_name=self.settings.sentence_transformer_model,
        )

        self.corpus_version = 0
        self.semantic_cache = (
            SemanticCache(self.embedder, similarity_threshold=self.settings.semantic_cache_threshold)
            if self.settings.semantic_cache_enabled
            else None
        )

        # Each backend's model name lives in its own setting
        # (anthropic_model, ollama_model) — looked up by backend rather
        # than always passing anthropic_model, which would silently send
        # Ollama a request for a model literally named "claude-sonnet-4-6"
        # if LLM_BACKEND=ollama. Same bug class already found and fixed
        # in get_transcriber() — applying that lesson here too.
        llm_model_by_backend = {
            "anthropic": self.settings.anthropic_model,
            "ollama": self.settings.ollama_model,
        }
        self.llm_client = llm_client or get_llm_client(
            self.settings.llm_backend,
            model=llm_model_by_backend.get(self.settings.llm_backend),
        )
        
        self.vector_store = vector_store if vector_store is not None else InMemoryVectorStore()
        self.retriever = HybridRetriever(self.embedder, self.vector_store)
        self.reranker = reranker or get_reranker(
            self.settings.reranker_backend, 
            model_name=self.settings.cross_encoder_model,
            min_score=self.settings.reranker_min_score,
        )

        # Reuses the SAME llm_client already built above for generation —
        # no second LLM client needed if you're using a real backend.
        self.query_planner = query_planner or get_query_planner(
            self.settings.query_planner_backend, llm_client=self.llm_client
        )

        self.multi_hop_retriever = MultiHopRetriever(self.retriever, max_hops=self.settings.max_hops)
        self.visual_indexes = {}  # video_path -> VisualFrameIndex, built on demand
        self.visual_index_versions = {}  # video_path -> document version the index was built from

        self.query_rewriter = (
            get_query_rewriter(self.settings.query_rewriter_backend, llm_client=self.llm_client)
            if self.settings.query_rewriting_enabled
            else None
        )

    def ingest_document(self, path: str) -> int:
        document = load_document(path)
        chunks = chunk_text(
            document.text,
            source=document.source,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        if not chunks:
            self.vector_store.delete_by_source(document.source)

            return 0

        # Add-then-cleanup, not delete-then-add: new content becomes
        # available FIRST (upserting any position that still exists),
        # and only truly stale positions from a shorter new version get
        # removed afterward. A concurrent query during this whole window
        # always sees at least the old content — confirmed via real
        # threading in experiments/concurrent_query_during_ingestion.py,
        # which found delete-then-add genuinely drops to zero results
        # mid-ingestion, even with no failure at all.
        vectors = self.embedder.embed([c.text for c in chunks])
        self.vector_store.add(chunks, vectors)

        new_chunk_ids = {c.chunk_id for c in chunks}
        self.vector_store.delete_by_source_except(document.source, keep_chunk_ids=new_chunk_ids)


        return len(chunks)
    
    def ingest_video(self, path: str, transcriber=None, ocr_extractor=None) -> int:
        transcriber = transcriber or get_transcriber(
            self.settings.transcriber_backend, model_size=self.settings.whisper_model_size
        )
        transcript = transcriber.transcribe(path)

        if self.settings.ocr_enabled:
            ocr_extractor = ocr_extractor or get_ocr_extractor(
                self.settings.ocr_backend, frame_interval_seconds=self.settings.ocr_frame_interval
            )
            ocr_segments = ocr_extractor.extract(path)
            transcript = enrich_transcript_with_ocr(transcript, ocr_segments)

        chunks = chunk_transcript(
            transcript, source=path, max_chunk_duration=self.settings.video_chunk_duration
        )

        if not chunks:
            self.vector_store.delete_by_source(path)

            return 0

        vectors = self.embedder.embed([c.text for c in chunks])
        self.vector_store.add(chunks, vectors)

        new_chunk_ids = {c.chunk_id for c in chunks}
        self.vector_store.delete_by_source_except(path, keep_chunk_ids=new_chunk_ids)

        # Invalidate any existing visual index for this path - it was
        # built from the OLD video's frames and has no way to know the
        # text content (and underlying video file) just changed. Fail
        # safe (no visual citations until build_visual_index() is
        # explicitly called again) rather than fail stale.
        self.visual_indexes.pop(path, None)

        return len(chunks)

    def answer(
        self,
        question: str,
        top_k: int = None,
        rerank: bool = None,
        use_agent: bool = None,
        source_filter: str = None,
        include_visual: bool = False,
        visual_top_k: int = 1,
        visual_min_score: float = None,
        corpus_fingerprint=None,
    ) -> AnswerPayload:
        if self.semantic_cache is not None and source_filter is None:
            cache_options = (top_k, rerank, use_agent)
            # The fingerprint combines (optionally) a caller-supplied value read
            # from shared metadata (the API passes document versions from MySQL,
            # which also catches an edit that keeps the same chunk count) with the
            # chunk count read from the shared vector store.
            fingerprint = (corpus_fingerprint, len(self.vector_store))
            lookup_start = time.perf_counter()
            cached = self.semantic_cache.get(question, fingerprint, cache_options)
            lookup_ms = (time.perf_counter() - lookup_start) * 1000
            if cached is not None:
                payload = replace(
                    cached,
                    retrieval=replace(cached.retrieval, cache_hit=True),
                    # Measured cache lookup time (embedding + scan), not a hard-coded zero.
                    metrics={"latency_ms": {"retrieval": round(lookup_ms, 2), "rerank": 0.0, "generation": 0.0}},
                )
            else:
                payload = self._answer_uncached(
                    question, top_k=top_k, rerank=rerank, use_agent=use_agent, source_filter=source_filter
                )
                self.semantic_cache.put(question, payload, fingerprint, cache_options)
        else:
            payload = self._answer_uncached(
                question, top_k=top_k, rerank=rerank, use_agent=use_agent, source_filter=source_filter
            )

        if include_visual:
            payload = self._append_visual_citations(payload, question, source_filter, visual_top_k, visual_min_score)

        return payload
    
    def _answer_uncached(
        self,
        question: str,
        top_k: int = None,
        rerank: bool = None,
        use_agent: bool = None,
        source_filter: str = None,
    ) -> AnswerPayload:
        top_k = top_k if top_k is not None else self.settings.top_k
        rerank = self.settings.reranking_enabled if rerank is None else rerank
        use_agent = self.settings.agent_enabled if use_agent is None else use_agent

        start = time.perf_counter()

        decision = self.query_planner.plan(question) if use_agent else PlanDecision(strategy="direct")

        if decision.strategy == "tool":
            tool = get_tool(decision.tool_name)
            tool_input = decision.tool_input if decision.tool_input is not None else question
            answer_text = tool.run(tool_input)

            total_ms = (time.perf_counter() - start) * 1000
            return AnswerPayload(
                answer=answer_text,
                citations=[],
                retrieval=RetrievalTrace(
                    strategy="tool", reranked=False, chunks_considered=0, chunks_used=0
                ),
                metrics={"latency_ms": {"retrieval": 0.0, "rerank": 0.0, "generation": round(total_ms, 2)}},
            )

        # Rewriting only affects RETRIEVAL - generation below still uses
        # the original `question`, so the LLM answers what the user
        # actually asked, not a paraphrased version of it. Computed AFTER
        # the tool branch returns, since tool execution never uses this -
        # no point making a real, slow LLM call for a question that's
        # about to be answered by the calculator anyway.
        
        retrieval_query = question
        if self.query_rewriter is not None:
            retrieval_query = self.query_rewriter.rewrite(question)

        if decision.strategy == "tool":
            tool = get_tool(decision.tool_name)
            # Use the planner's extracted/normalized input if it provided
            # one (LLMQueryPlanner does, for calculator); otherwise fall
            # back to the raw question (HeuristicQueryPlanner's behavior,
            # completely unchanged).
            tool_input = decision.tool_input if decision.tool_input is not None else question
            answer_text = tool.run(tool_input)
            
            total_ms = (time.perf_counter() - start) * 1000
            return AnswerPayload(
                answer=answer_text,
                citations=[],
                retrieval=RetrievalTrace(
                    strategy="tool", reranked=False, chunks_considered=0, chunks_used=0
                ),
                metrics={"latency_ms": {"retrieval": 0.0, "rerank": 0.0, "generation": round(total_ms, 2)}},
            )

        if decision.strategy == "multi_hop":
            shortlist_k = max(top_k * self.settings.rerank_shortlist_multiplier, 20) if rerank else top_k
            shortlist = self.multi_hop_retriever.retrieve(retrieval_query, top_k=shortlist_k, source_filter=source_filter)
            strategy_label = "multi_hop"
        else:
            shortlist_k = max(top_k * self.settings.rerank_shortlist_multiplier, 20) if rerank else top_k
            shortlist = self.retriever.retrieve(retrieval_query, top_k=shortlist_k, source_filter=source_filter)
            strategy_label = "hybrid"

        retrieval_ms = (time.perf_counter() - start) * 1000

        if rerank:
            rerank_start = time.perf_counter()
            results: List[SearchResult] = self.reranker.rerank(retrieval_query, shortlist, top_k=top_k, apply_floor=(source_filter is None))
            rerank_ms = (time.perf_counter() - rerank_start) * 1000
        else:
            results = shortlist[:top_k]
            rerank_ms = 0.0

        generation_start = time.perf_counter()

        if isinstance(self.llm_client, FakeLLMClient):
            answer_text = FakeLLMClient.extractive_answer(question, results)
        else:
            prompt = build_prompt(question, results)
            answer_text = self.llm_client.generate(prompt)

        generation_ms = (time.perf_counter() - generation_start) * 1000

        citations = [
            Citation(
                chunk_id=r.chunk.chunk_id,
                source=r.chunk.source,
                position=r.chunk.position,
                snippet=r.chunk.text[:200],
                start_time=r.chunk.metadata.get("start_time"),
                end_time=r.chunk.metadata.get("end_time"),
            )
            for r in results
        ]

        return AnswerPayload(
            answer=answer_text,
            citations=citations,
            retrieval=RetrievalTrace(
                strategy=strategy_label,
                reranked=rerank,
                chunks_considered=len(self.vector_store),
                chunks_used=len(results),
                rewritten_query=retrieval_query if retrieval_query != question else None,
            ),
            metrics={
                "latency_ms": {
                    "retrieval": round(retrieval_ms, 2),
                    "rerank": round(rerank_ms, 2),
                    "generation": round(generation_ms, 2),
                }
            },
        )

    def build_visual_index(
        self, video_path: str, output_dir: str, min_score: float = None, version: int = None
    ) -> int:
        encoder = get_clip_encoder(self.settings.clip_backend, model_name=self.settings.clip_model)
        effective_min_score = min_score if min_score is not None else self.settings.clip_min_score
        index = build_visual_index_from_video(
            video_path,
            encoder,
            output_dir,
            frame_interval_seconds=self.settings.clip_frame_interval,
        )
        index._min_score = effective_min_score  # applied after extraction, so frames don't need re-encoding
        self.visual_indexes[video_path] = index
        self.visual_index_versions[video_path] = version
        return len(index)

    def drop_stale_visual_indexes(self, current_versions: dict) -> list:
        """Drops any visual index built from an older document version than the
        one in the shared metadata DB. ingest_video() runs in the WORKER process
        and cannot clear this API-process memory, so staleness is detected here,
        against shared state, at query time. Returns the dropped video paths."""
        dropped = []
        for path in list(self.visual_indexes):
            built = self.visual_index_versions.get(path)
            current = current_versions.get(path)
            if built is None or current is None or built != current:
                self.visual_indexes.pop(path, None)
                self.visual_index_versions.pop(path, None)
                dropped.append(path)
        return dropped
    
    def search_visual(self, video_path: str, text_query: str, top_k: int = 3, min_score: float = None):
        """Searches a PREVIOUSLY built visual index (via build_visual_index())
        for a specific video. Returns (VisualFrame, score) pairs, not an
        AnswerPayload — this is a direct similarity search, not a
        retrieve-then-generate flow. min_score is passed straight through
        to VisualFrameIndex.search() — see visual_index.py for why a
        universal default isn't set here.
        """
        index = self.visual_indexes.get(video_path)
        if index is None:
            return []
        return index.search(text_query, top_k=top_k, min_score=min_score)

    def _find_visual_index_for_source(self, source_filter: str):
        """Same case-insensitive substring-matching convention as
        HybridRetriever's source_filter, for consistency."""

        needle = source_filter.lower()
        for video_path, index in self.visual_indexes.items():
            if needle in video_path.lower():
                return video_path, index
        return None, None

    def _append_visual_citations(
        self, payload: AnswerPayload, question: str, source_filter, visual_top_k: int, visual_min_score
    ) -> AnswerPayload:
        """Runs CLIP visual search using the SAME question text, appending
        any matches as additional citations — true multi-modal RAG, not a
        separate, disconnected tool. Intentionally kept OUTSIDE the
        semantic cache's scope: this runs fresh on every call regardless
        of whether the text answer was a cache hit, since visual search
        is cheap (no LLM call) and a cached entry's visual relevance
        could differ from what a DIFFERENT call's include_visual/
        visual_top_k arguments actually want.
        """
        matches = []
        if source_filter is not None:
            video_path, index = self._find_visual_index_for_source(source_filter)
            if index is not None:
                matches = [
                    (video_path, f, s)
                    for f, s in index.search(question, top_k=visual_top_k, min_score=visual_min_score)
                ]
        else:
            all_matches = []
            for video_path, index in self.visual_indexes.items():
                for f, s in index.search(question, top_k=visual_top_k, min_score=visual_min_score):
                    all_matches.append((video_path, f, s))
            all_matches.sort(key=lambda triple: -triple[2])
            matches = all_matches[:visual_top_k]

        if not matches:
            return payload

        new_citations = list(payload.citations)
        for video_path, frame, score in matches:
            chunk_id = "visual-" + hashlib.sha256(f"{video_path}:{frame.timestamp}".encode()).hexdigest()[:16]
            new_citations.append(
                Citation(
                    chunk_id=chunk_id,
                    source=video_path,
                    position=-1,
                    snippet=f"[Visual match at {frame.timestamp:.1f}s, similarity={score:.3f}]",
                    start_time=frame.timestamp,
                    end_time=frame.timestamp,
                )
            )
        return replace(payload, citations=new_citations)