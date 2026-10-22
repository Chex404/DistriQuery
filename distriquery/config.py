"""Configuration.

Deliberately tiny for Phase A — a dataclass with defaults, overridable via
environment variables. No config framework, no YAML files: those become
worth it once Phase B adds a real backend with a database URL, Kafka
brokers, etc. Adding complexity here now would be exactly the kind of
premature engineering the project brief warns against.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Loads a .env file from the project root (if one exists) into the process's
# environment variables, BEFORE the Settings fields below read them. Without
# this call, a .env file would just sit there unused.
load_dotenv()


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value is not None else default


@dataclass
class Settings:
    chunk_size: int = _env_int("CHUNK_SIZE", 500)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 50)
    top_k: int = _env_int("TOP_K", 4)

    # "hashing" = dependency-free stand-in used in tests/this demo.
    # "sentence-transformers" = real embedding model (needs internet + torch).
    embedding_backend: str = os.environ.get("EMBEDDING_BACKEND", "hashing")
    embedding_dim: int = _env_int("EMBEDDING_DIM", 256)
    sentence_transformer_model: str = os.environ.get(
        "SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2"
    )

    # "fake" = deterministic, extractive stand-in used in tests/this demo.
    # "anthropic" = real LLM call (needs an API key).
    llm_backend: str = os.environ.get("LLM_BACKEND", "fake")
    anthropic_model: str = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    
    vector_store_backend: str = os.environ.get("VECTOR_STORE_BACKEND", "in-memory")
    qdrant_url: str = os.environ.get("QDRANT_URL", "http://localhost:6333")

    kafka_bootstrap_servers: str = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    kafka_ingestion_topic: str = os.environ.get("KAFKA_INGESTION_TOPIC", "document-uploaded")
    kafka_dlq_topic: str = os.environ.get("KAFKA_DLQ_TOPIC", "document-ingestion-dlq")
    kafka_max_retries: int = _env_int("KAFKA_MAX_RETRIES", 3)

    
    # "overlap" = dependency-free stand-in used in tests/this demo.
    # "cross-encoder" = real reranking model (needs internet + torch).
    reranker_backend: str = os.environ.get("RERANKER_BACKEND", "overlap")
    cross_encoder_model: str = os.environ.get(
        "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    # How much bigger the pre-rerank shortlist is than the final top_k —
    # e.g. top_k=4 with multiplier=5 retrieves 20 candidates, reranks down to 4.
    rerank_shortlist_multiplier: int = _env_int("RERANK_SHORTLIST_MULTIPLIER", 5)
    reranking_enabled: bool = os.environ.get("RERANKING_ENABLED", "true").lower() == "true"

    
    # Phase F: agentic query orchestration. Defaults to False so every
    # existing test and the current API behavior are completely unchanged
    # unless explicitly opted into — same "toggle" pattern as reranking.
    agent_enabled: bool = os.environ.get("AGENT_ENABLED", "false").lower() == "true"
    max_hops: int = _env_int("MAX_HOPS", 2)

    # Phase 7: video-RAG
    transcriber_backend: str = os.environ.get("TRANSCRIBER_BACKEND", "fake")
    whisper_model_size: str = os.environ.get("WHISPER_MODEL_SIZE", "base")
    video_chunk_duration: float = float(os.environ.get("VIDEO_CHUNK_DURATION", "45.0"))

    # Optional override for the reranker's relevance floor. Left as None
    # by default so each reranker backend uses its own sensible default
    # (see reranker.py) — the two scales aren't comparable, so this should
    # only be set if you've actually tuned a value for your specific backend.
    reranker_min_score: float = (
        float(os.environ["RERANKER_MIN_SCORE"]) if "RERANKER_MIN_SCORE" in os.environ else None
    )

    # Phase 6/H completion: RAGAS-style generation-quality judging
    judge_backend: str = os.environ.get("JUDGE_BACKEND", "fake")

    
    # Ollama: free, local LLM runtime (no API key, no per-token cost)
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

    # Phase 7 extension: OCR for on-screen text (slides, code) in video
    ocr_enabled: bool = os.environ.get("OCR_ENABLED", "false").lower() == "true"
    ocr_backend: str = os.environ.get("OCR_BACKEND", "fake")
    ocr_frame_interval: float = float(os.environ.get("OCR_FRAME_INTERVAL", "10.0"))

    # Opt-in LLM-based query planning (real reasoning, not regex) — slower
    # and, with a real LLM backend, costs money/compute. Default stays
    # "heuristic" so every existing call site is completely unaffected.
    query_planner_backend: str = os.environ.get("QUERY_PLANNER_BACKEND", "heuristic")

    # Opt-in semantic caching (literature review Section V) - default off,
    # zero change to existing behavior unless explicitly enabled.
    semantic_cache_enabled: bool = os.environ.get("SEMANTIC_CACHE_ENABLED", "false").lower() == "true"
    semantic_cache_threshold: float = float(os.environ.get("SEMANTIC_CACHE_THRESHOLD", "0.95"))

    
    # Phase 7 extension: CLIP-based visual search (the third piece of the
    # original Video-RAG vision — Whisper and OCR came first)
    clip_backend: str = os.environ.get("CLIP_BACKEND", "fake")
    clip_model: str = os.environ.get("CLIP_MODEL", "clip-ViT-B-32")
    clip_frame_interval: float = float(os.environ.get("CLIP_FRAME_INTERVAL", "10.0"))

    
    clip_min_score: float = float(os.environ["CLIP_MIN_SCORE"]) if "CLIP_MIN_SCORE" in os.environ else None

    # Opt-in query rewriting - improves WHAT gets searched for, not HOW
    # the question gets answered (that's query_planner_backend). Default
    # stays "fake" (passthrough, zero behavior change) unless enabled.
    query_rewriting_enabled: bool = os.environ.get("QUERY_REWRITING_ENABLED", "false").lower() == "true"
    query_rewriter_backend: str = os.environ.get("QUERY_REWRITER_BACKEND", "fake")

settings = Settings()