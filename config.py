"""
Shared settings for the API, the ingestion pipeline and the evals.

Every value can be overridden with an environment variable (or .env).
Keep the embedding settings here only: queries and documents must be
embedded with exactly the same model and options.
"""

from pathlib import Path
import os
import sys

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# ============================================================
# PATHS
# ============================================================

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
NEW_STRUCTURED_DIR = DATA_DIR / "new_structured"
# Last accepted copy of the site (compared against every new scrape).
# Was data/structured_final; that folder was created owner-only by the
# old promote.py (tempfile.mkdtemp) and can become unreadable.
BASELINE_DIR = DATA_DIR / "baseline"
COMPARISON_DIR = DATA_DIR / "comparison"
CHANGES_FILE = COMPARISON_DIR / "changes.json"
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", DATA_DIR / "vectorstore"))
PIPELINE_LOG_DIR = DATA_DIR / "pipeline_logs"

# Written by the pipeline after every successful vector update.
# The API watches it and reloads its in-memory index when it changes.
INDEX_VERSION_FILE = VECTORSTORE_DIR / "index_version.json"


# ============================================================
# EMBEDDINGS / VECTOR STORE
# ============================================================

COLLECTION_NAME = "consiva_knowledge"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBED_BATCH_SIZE = _int("EMBED_BATCH_SIZE", 16)


def hf_hub_cache_dir() -> Path:
    """The Hugging Face cache folder, resolved the way huggingface_hub does it."""

    hf_home = os.getenv("HF_HOME") or os.path.join(
        os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
        "huggingface",
    )
    cache = (
        os.getenv("HF_HUB_CACHE")
        or os.getenv("HUGGINGFACE_HUB_CACHE")
        or os.path.join(hf_home, "hub")
    )
    return Path(os.path.expandvars(os.path.expanduser(cache)))


def is_model_cached(model: str = EMBEDDING_MODEL, cache_dir: Path | None = None) -> bool:
    """
    True when the model is already on disk: a local folder, or the
    snapshot that refs/main points to in the Hugging Face cache.

    Reads the files directly instead of importing huggingface_hub, because
    huggingface_hub reads HF_HUB_OFFLINE only once, when it is imported.
    """

    if (Path(model) / "config.json").is_file():
        return True

    repo = (cache_dir or hf_hub_cache_dir()) / f"models--{model.replace('/', '--')}"

    try:
        commit = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return False

    return bool(commit) and (repo / "snapshots" / commit / "config.json").is_file()


def embedding_kwargs() -> dict:
    """Keyword arguments for langchain_huggingface.HuggingFaceEmbeddings."""
    model_kwargs = {"device": EMBEDDING_DEVICE}
    if is_model_cached():
        model_kwargs["local_files_only"] = True

    return {
        "model_name": EMBEDDING_MODEL,
        "model_kwargs": model_kwargs,
        "encode_kwargs": {"normalize_embeddings": True},
    }


def use_offline_model_cache() -> None:
    """
    Skip every Hugging Face network call when the model is already
    downloaded (the file checks on load and transformers' background
    safetensors-conversion lookup). Stays online on first use, so a fresh
    cache can still download the model. HF_HUB_OFFLINE set by the user
    (e.g. HF_HUB_OFFLINE=0) is respected.
    """
    if os.getenv("HF_HUB_OFFLINE") or not is_model_cached():
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # huggingface_hub reads the variable once, at import. If something
    # imported it before this ran, switch its cached value as well.
    hub_constants = sys.modules.get("huggingface_hub.constants")
    if hub_constants is not None:
        hub_constants.HF_HUB_OFFLINE = True


# Run at import, before anything imports huggingface_hub.
use_offline_model_cache()


# ============================================================
# CHUNKING
# ============================================================

# Bump this whenever chunking or cleaning output changes.
# The vector updater re-indexes every page whose vectors were built
# with a different version, even if the page content is unchanged.
CHUNKER_VERSION = "2026-10-10.3"

CHUNK_TARGET_CHARS = _int("CHUNK_TARGET_CHARS", 1200)
CHUNK_MIN_CHARS = _int("CHUNK_MIN_CHARS", 350)
CHUNK_MAX_CHARS = _int("CHUNK_MAX_CHARS", 1800)
CHUNK_OVERLAP_CHARS = _int("CHUNK_OVERLAP_CHARS", 200)


# ============================================================
# RETRIEVAL
# ============================================================

# Candidates taken from each retriever before fusion.
RETRIEVAL_CANDIDATES = _int("RETRIEVAL_CANDIDATES", 20)

# Chunks finally sent to the LLM.
TOP_K = _int("TOP_K", 8)

# At most this many chunks from the same page.
MAX_CHUNKS_PER_PAGE = _int("MAX_CHUNKS_PER_PAGE", 4)

# If the best dense cosine similarity is below this, the question is
# treated as out of scope and the LLM is not called. Measured on bge-m3:
# clearly off-topic questions score 0.33-0.36, real questions 0.50+.
# Questions in between go to the LLM, which says "not found" when the
# sources do not answer them.
MIN_RELEVANCE = _float("MIN_RELEVANCE", 0.38)

# Chunks scoring this far below the best one are dropped.
RELATIVE_RELEVANCE_MARGIN = _float("RELATIVE_RELEVANCE_MARGIN", 0.2)


# ============================================================
# LLM
# ============================================================

# "openai" or "gemini". The primary LLM answers every question; when it
# fails (quota, outage, empty reply) the fallback answers instead.
# LLM_FALLBACK_PROVIDER=none turns the fallback off.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "gemini").lower()

# OpenAI: the primary LLM.
# OPEN_AI_API_KEY is accepted as an alias of the standard name.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_API_KEY")
# gpt-4.1-mini: ~1-2 s answers, low temperature for consistent wording.
# gpt-5.4-mini scored the same on the eval (reasoning model, ~2-3 s).
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# Reasoning models (gpt-5.x, o-series) only: none / low / medium / high.
# Answering from retrieved text needs little reasoning; "low" keeps it fast.
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "low")

# Gemini: the fallback LLM.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.1)
LLM_TIMEOUT_SECONDS = _int("LLM_TIMEOUT_SECONDS", 45)
LLM_MAX_RETRIES = _int("LLM_MAX_RETRIES", 2)

# Safety cap on answer length (output tokens). The prompt lets the facts
# decide the length; this only stops a runaway answer. Normal answers are
# 20-450 tokens and detailed ones up to ~600, so it must stay well above that.
LLM_MAX_TOKENS = _int("LLM_MAX_TOKENS", 1500)

# Thinking tokens for Gemini 2.5+/3.x. 0 = off: answering from retrieved
# text needs no long reasoning, and thinking made answers take ~60 s.
# Use -1 (model decides) for models that require thinking.
LLM_THINKING_BUDGET = _int("LLM_THINKING_BUDGET", 0)

# Conversation turns (user + assistant messages) used for follow-ups.
MAX_HISTORY_MESSAGES = _int("MAX_HISTORY_MESSAGES", 6)

# ============================================================
# NEXT STEP (a link and a follow-up question after the answer)
# ============================================================

# Built nightly from the scraped site by ingestion/link_catalog.py.
LINK_CATALOG_FILE = VECTORSTORE_DIR / "link_catalog.npz"

# "false" turns the next-step card off.
NEXT_STEP_ENABLED = os.getenv("NEXT_STEP_ENABLED", "true").lower() == "true"

# Links shortlisted by meaning; the LLM picks one of them or none.
NEXT_STEP_CANDIDATES = _int("NEXT_STEP_CANDIDATES", 4)

# Links scoring below this (blend of question and answer similarity) are never offered.
NEXT_STEP_MIN_SCORE = _float("NEXT_STEP_MIN_SCORE", 0.45)

# The pick is a short extra call after the answer: fail fast, never retry.
NEXT_STEP_TIMEOUT_SECONDS = _int("NEXT_STEP_TIMEOUT_SECONDS", 8)

# Added to every next-step link so sign-ups from the chatbot can be counted.
NEXT_STEP_UTM = os.getenv("NEXT_STEP_UTM", "utm_source=chatbot")

# Links that are not on the website itself. The site never links to its
# sign-in page, so a "log in" step is offered only when LOGIN_URL is set.
LOGIN_URL = os.getenv("LOGIN_URL", "")


NOT_FOUND_ANSWER = (
    "I couldn't find that information in the Consiva knowledge base. "
    "You can ask about Consiva's plans, features, policies or the DPDP Act, "
    "or contact sales@consiva.ai."
)


# ============================================================
# API
# ============================================================

# Browsers send the origin without a trailing slash, so "https://site/" is
# normalised to "https://site" (CORS compares origins exactly).
ALLOWED_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]
MAX_QUESTION_CHARS = _int("MAX_QUESTION_CHARS", 1000)
RATE_LIMIT_PER_MINUTE = _int("RATE_LIMIT_PER_MINUTE", 20)


# ============================================================
# PIPELINE
# ============================================================

# Scraping continues when at most this share of pages fails;
# failed pages keep their last good raw copy.
SCRAPE_MAX_FAILURE_RATIO = _float("SCRAPE_MAX_FAILURE_RATIO", 0.1)

# Refuse to delete pages if the sitemap suddenly shrinks this much.
SITEMAP_MIN_KEEP_RATIO = _float("SITEMAP_MIN_KEEP_RATIO", 0.7)

STAGE_TIMEOUTS_SECONDS = {
    "scraping": _int("TIMEOUT_SCRAPING", 60 * 60),
    "cleaning": _int("TIMEOUT_CLEANING", 10 * 60),
    "comparison": _int("TIMEOUT_COMPARISON", 10 * 60),
    "vector_update": _int("TIMEOUT_VECTOR_UPDATE", 120 * 60),
    "link_catalog": _int("TIMEOUT_LINK_CATALOG", 20 * 60),
}

# Optional Slack / Teams / generic webhook for failure alerts.
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
