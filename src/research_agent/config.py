"""
Centralized configuration: environment loading + tunable constants.

Every other module should import constants from here rather than reading
os.getenv() directly, so there is exactly one place that defines defaults.
"""

import os

from dotenv import load_dotenv

load_dotenv()  # no-op if .env doesn't exist; real env vars still take precedence


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# "gemini-flash-latest" is an alias Google keeps pointed at the current stable
# Flash model, so this default doesn't go stale as model generations retire
# (Gemini 2.0 was shut down in 2026; pinning e.g. "gemini-2.5-flash" directly
# risks the same fate). Override with a specific model id if you need
# reproducible behavior across Google's alias updates.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_GUARD_MODEL = os.getenv("GEMINI_GUARD_MODEL", GEMINI_MODEL)

# --- Web search ---
WEB_SEARCH_API_KEY = os.getenv("WEB_SEARCH_API_KEY", "")
WEB_SEARCH_PROVIDER = os.getenv("WEB_SEARCH_PROVIDER", "tavily")

# --- OpenAlex ---
# As of Feb 13, 2026, OpenAlex REQUIRES an API key for all requests (the old
# free "polite pool" via a mailto param was retired). Get a free key at
# https://openalex.org/settings/api — see OPENALEX_API_KEY below.
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")
OPENALEX_BASE_URL = "https://api.openalex.org/works"

# --- arXiv ---
ARXIV_BASE_URL = "http://export.arxiv.org/api/query"

# --- Langfuse ---
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = (
    os.getenv("LANGFUSE_HOST")
    or os.getenv("LANGFUSE_BASE_URL")
    or "https://us.cloud.langfuse.com"
)

# --- Pipeline tuning (single source of truth, referenced by every node) ---
EVIDENCE_MAX_LEN = _env_int("EVIDENCE_MAX_LEN", 1200)
# Lowered from 50: each conflict-pair check is a separate LLM call. At the
# free tier's 5 RPM (see RATE_LIMIT_MIN_INTERVAL_SEC below), 50 pairs alone
# would take ~11 minutes. Raise this in .env once you're on a higher-RPM/paid
# tier, or for research-heavy queries where thorough conflict detection matters.
MAX_CONFLICT_PAIRS = _env_int("MAX_CONFLICT_PAIRS", 8)
MAX_PLAN_STEPS = _env_int("MAX_PLAN_STEPS", 4)
MAX_QUERY_LENGTH = _env_int("MAX_QUERY_LENGTH", 4000)
MAX_QUERY_WORDS = _env_int("MAX_QUERY_WORDS", 600)
QUERY_CACHE_SIZE = _env_int("QUERY_CACHE_SIZE", 128)

RATE_LIMIT_MIN_INTERVAL_SEC = _env_float("RATE_LIMIT_MIN_INTERVAL_SEC", 13.0)
# Bumped from 1.0: Google's free tier is as low as 5 requests/minute on some
# Gemini models (e.g. gemini-3.6-flash) — 1 req/12s is the theoretical max
# under that quota, so 13s leaves a small safety margin. If your key has a
# paid/higher-RPM tier, lower this in .env for much faster runs.

# Bumped from 120: with a 13s floor between LLM calls (RATE_LIMIT_MIN_INTERVAL_SEC
# above) and up to ~13 calls in a single pass (planner + up to MAX_CONFLICT_PAIRS
# conflict checks + synthesizer + critic + guard + factcheck), a full run can
# take several minutes even before accounting for a critic<->supervisor retry loop
# (up to 3 iterations). If your key has a paid/higher-RPM tier, both this and
# RATE_LIMIT_MIN_INTERVAL_SEC can be lowered in .env for much faster runs.
GRAPH_TIMEOUT_SEC = _env_int("GRAPH_TIMEOUT_SEC", 600)

# --- Per-node timeouts ---
# Bumped from the original 15s tuned for older, non-thinking Gemini models.
# gemini-flash-latest (and other current-gen models) does internal "thinking"
# before responding, which can push single calls past 15-20s — the symptom
# was synthesizer/critic nodes timing out and falling back to raw evidence
# dumps or critic_parse_failed instead of a real synthesized answer.
TIMEOUT_PLANNER_SEC = _env_float("TIMEOUT_PLANNER_SEC", 30.0)
TIMEOUT_RESEARCH_SEC = _env_float("TIMEOUT_RESEARCH_SEC", 20.0)
TIMEOUT_WEB_SEARCH_SEC = _env_float("TIMEOUT_WEB_SEARCH_SEC", 10.0)
# This node makes up to MAX_CONFLICT_PAIRS sequential LLM calls, each subject
# to the RATE_LIMIT_MIN_INTERVAL_SEC floor — e.g. 8 pairs * ~13-18s each
# (rate-limit wait + generation) can approach 150s on a free-tier key.
TIMEOUT_EVIDENCE_COLLECTOR_SEC = _env_float("TIMEOUT_EVIDENCE_COLLECTOR_SEC", 180.0)
TIMEOUT_SYNTHESIZER_SEC = _env_float("TIMEOUT_SYNTHESIZER_SEC", 45.0)
TIMEOUT_CRITIC_SEC = _env_float("TIMEOUT_CRITIC_SEC", 30.0)

# --- App server ---
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = _env_int("APP_PORT", 8000)
