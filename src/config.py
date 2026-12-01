"""Central config. All secrets come from environment variables (or a local .env)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "index"

NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY", "").strip()
NEBIUS_BASE_URL = os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")
CHAT_MODEL = os.getenv("CHAT_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast")
# Optional reasoning setting for CHAT_MODEL ("none" turns hidden reasoning off; blank = don't send it).
CHAT_REASONING = os.getenv("CHAT_REASONING", "none").strip()
# Takes over if CHAT_MODEL doesn't start replying, errors or returns a blank answer.
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507").strip()
# Use a different model family from CHAT_MODEL: a model must not grade itself.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "zai-org/GLM-5.3")

# Pinecone (dense store). EMBED_DIM must equal the index dimension; Qwen3-Embedding supports
# shortened vectors (native 4096). Changing it needs a new index and a re-ingest.
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "indian-tax-audit").strip()
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "tax-faqs").strip()
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
EMBED_DIM = int(os.getenv("EMBED_DIM", "4096"))

# Offline mode: no key -> local TF-IDF/LSA embeddings + extractive answers.
# Lets the whole pipeline (and the eval) run without network access.
USE_LLM = bool(NEBIUS_API_KEY) and os.getenv("RAG_OFFLINE", "0") != "1"

# Chunking: ~600 tokens (~2,400 chars) with ~75-token overlap.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "2400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))          # final chunks passed to the LLM
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "8"))  # per retriever before fusion
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))

# Reranking: the LLM scores RERANK_POOL fused candidates 0-10 in one call; the best TOP_K
# scoring >= RERANK_MIN_SCORE are kept. RERANK=0 keeps the fused order (for ablation).
RERANK = os.getenv("RERANK", "1") == "1"
RERANK_POOL = int(os.getenv("RERANK_POOL", "10"))
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", "5"))

# Latency (seconds). A stalled request gets a backup request ("hedge") and the first reply wins.
# Retrieval needs both BM25 and dense search, so its deadline only catches a service that is really
# down: Nebius embedding calls often take 3-10 s. Reranking can be skipped safely, so its deadline is
# short. Generation isn't cut off at the target: it is always shown, up to HARD_LIMIT_S.
LATENCY_TARGET_S = float(os.getenv("LATENCY_TARGET_S", "8"))
HARD_LIMIT_S = float(os.getenv("HARD_LIMIT_S", "25"))
EMBED_DEADLINE_S, EMBED_HEDGE_S, EMBED_COPIES = 12.0, 0.5, 3
RETRIEVE_DEADLINE_S = 14.0  # embedding + Pinecone query
RERANK_DEADLINE_S, RERANK_HEDGE_S = 2.5, 1.2
GEN_HEDGE_S = 2.0  # no first token by then: start the fallback model too
ANSWER_MAX_TOKENS = int(os.getenv("ANSWER_MAX_TOKENS", "350"))

# Judges are usually reasoning models: they need far more output room than answers do.
JUDGE_MAX_TOKENS = int(os.getenv("JUDGE_MAX_TOKENS", "16000"))

TIMEOUT_MSG = "Sorry, the model service was too slow to answer in time. Please try again."
REFUSAL = "I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult a tax professional."
