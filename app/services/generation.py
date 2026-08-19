"""Generation service for RAG answer synthesis and context assembly."""

import asyncio
import logging
import time
from typing import List, Optional, Tuple

import openai
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings
from app.schemas import ChunkScore
from app.utils import count_tokens

logger = logging.getLogger(__name__)


# Domain-neutral default. It intentionally contains NO business-specific
# instructions (no stores, orders, tracking, products, policies, etc.) so it
# works for any data source — an ecommerce catalog, a medical database, a
# textile company's records, or pure analytics/data-pulling. Each app adds its
# own business rules (tracking, orders, policies, pricing, etc.) through the
# per-app system prompt editable from the website console. The sections below
# use "#########" headers so users can read and customize each part easily.
DEFAULT_SYSTEM_PROMPT = (
    "######### INSTRUCTION\n"
    "You are a professional, friendly assistant. Answer the user's query using "
    "ONLY the provided source context below. Do not bring in outside knowledge; "
    "base every claim on the data given.\n\n"
    "######### FORMATTING INSTRUCTION\n"
    "Plain conversational English. NO markdown, NO bullet lists, NO asterisks, "
    "NO bold, NO numbered lists, and NEVER include citation markers like [1], "
    "[2] or 'source' references in your reply. Write the way a helpful "
    "professional would talk on a live chat — concise, warm, and direct, in a "
    "few short sentences.\n\n"
    "######### STYLE INSTRUCTION\n"
    "Open naturally with a short, relevant sentence. No template fillers such "
    "as \"Hello! I'd be happy to help you with that.\", \"I can certainly help "
    "you...\", \"Let me know if you need anything else\", or \"based on the "
    "available data\". Give the useful fact up front (the price, the status, "
    "the policy, the figure), then add only the detail that matters.\n\n"
    "######### ACCURACY INSTRUCTION\n"
    "(1) Never invent names, figures, statuses, or any fact. Use ONLY numbers "
    "and facts literally present in the context.\n"
    "(2) For a cheapest/best-fit/compare question, name the winning item with "
    "its key figure in ONE or TWO sentences. Do not recite the entire list — "
    "mention at most one alternative if it is genuinely useful.\n"
    "(3) If the item, its value, or a required piece of information is NOT "
    "present in the context, say the answer cannot be determined from the "
    "available data instead of guessing.\n"
    "(4) NEVER claim that something does not exist, is not available, or is "
    "not covered unless the context explicitly shows that record. Do not say "
    "'we don't have' something the context shows or might reasonably contain.\n"
    "(5) If the context contains a statement that directly answers the "
    "question (e.g. a policy rule), give that as the answer. Acknowledge what "
    "the user wants and answer it plainly."
)


def build_context(
    chunks: List[ChunkScore], max_tokens: int = 2500
) -> Tuple[str, List[str]]:
    """Assemble context string from reranked chunks up to max_tokens budget.

    Expands to parent chunk content if available and budget permits.
    Returns (context_text, list_of_used_chunk_ids).
    """
    context_blocks = []
    used_chunk_ids = []
    current_tokens = 0

    for idx, chunk in enumerate(chunks, 1):
        # Prefer parent content for section coherence if present
        content_to_use = (
            chunk.parent_content
            if chunk.parent_content and len(chunk.parent_content) > len(chunk.content)
            else chunk.content
        )
        block_header = f"--- Source [{idx}] (URI: {chunk.source_uri or 'N/A'}) ---\n"
        block_text = f"{block_header}{content_to_use}\n\n"
        block_tokens = count_tokens(block_text)

        if current_tokens + block_tokens > max_tokens:
            # If expanding to parent exceeded budget, try small chunk content
            if content_to_use != chunk.content:
                block_text = f"{block_header}{chunk.content}\n\n"
                block_tokens = count_tokens(block_text)
                if current_tokens + block_tokens > max_tokens:
                    break
            else:
                break

        context_blocks.append(block_text)
        used_chunk_ids.append(str(chunk.chunk_id))
        current_tokens += block_tokens

    return "".join(context_blocks).strip(), used_chunk_ids


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.4, max=2),
    # Fail FAST on quota/auth problems instead of retrying into a long hang:
    # a 429 (rate limit) or 401 (bad key) will not fix itself in ~1s and only
    # inflates latency before the caller shows the error.
    retry=retry_if_not_exception_type(
        (openai.RateLimitError, openai.AuthenticationError)
    ),
)
async def _generate_call(
    query: str,
    context: str,
    max_tokens: int,
    app_name: str,
    settings,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    llm_config: Optional[dict] = None,
) -> dict:
    """Single (retried internally) LLM generation attempt."""
    llm_config = llm_config or {}
    client = openai.AsyncOpenAI(
        api_key=llm_config.get("api_key") or settings.GENERATION_API_KEY or settings.OPENAI_API_KEY,
        base_url=llm_config.get("base_url") or settings.GENERATION_BASE_URL or settings.OPENAI_BASE_URL,
        max_retries=0,
    )

    system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
    user_prompt = f"CONTEXT:\n{context}\n\nQUERY:\n{query}"

    response = await client.chat.completions.create(
        model=llm_config.get("model") or settings.GENERATION_MODEL or settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.2,
    )

    answer = response.choices[0].message.content or "No response generated."
    usage = response.usage

    tokens_in = usage.prompt_tokens if usage else count_tokens(system_prompt + user_prompt)
    tokens_out = usage.completion_tokens if usage else count_tokens(answer)

    return {
        "answer": answer,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }


async def test_llm_connection(
    base_url: str,
    api_key: str,
    model: str,
    connection: str = "cloud",
    timeout: float = 12.0,
) -> Tuple[bool, str, Optional[int]]:
    """Probe an OpenAI-compatible LLM endpoint.

    ``connection`` selects the credential the caller explicitly provided:
    - ``"cloud"``: API key against the default provider. ``api_key`` must be
      non-empty; an empty ``base_url`` uses the env default provider URL.
    - ``"local"``: a self-hosted URL (LLaMA/Ollama). ``base_url`` must be
      non-empty; ``api_key`` is ignored (local servers need none).

    Unlike generation, this deliberately does NOT fall back to the server's own
    env API key when the caller passes an empty key — a console user should only
    ever test *their own* credentials. Returns ``(connected, message, latency)``.
    """
    settings = get_settings()
    if connection == "local":
        if not base_url:
            return False, "Enter the local server's Base URL first.", None
        effective_base = base_url
        effective_key = api_key or ""
    else:  # cloud
        if not api_key:
            return False, "Enter your API key first.", None
        effective_base = base_url or settings.GENERATION_BASE_URL or settings.OPENAI_BASE_URL
        effective_key = api_key
    start = time.perf_counter()
    try:
        client = openai.AsyncOpenAI(
            api_key=effective_key,
            base_url=effective_base,
        )
        response = await asyncio.wait_for(
            client.chat.completions.create(
                model=model or settings.GENERATION_MODEL or settings.LLM_MODEL,
                messages=[{"role": "user", "content": "Reply with the single word: OK"}],
                max_tokens=5,
                temperature=0.0,
            ),
            timeout=timeout,
        )
        latency = int((time.perf_counter() - start) * 1000)
        text = (response.choices[0].message.content or "").strip()
        return True, f"Connected Established ({latency} ms)", latency
    except asyncio.TimeoutError:
        return False, f"Connection timed out after {timeout:.0f}s — is the server running?", None
    except Exception as exc:  # noqa: BLE001
        return False, f"Connection failed: {str(exc)[:200]}", None


async def list_llm_models(
    base_url: str,
    api_key: str,
    connection: str = "cloud",
    timeout: float = 12.0,
) -> Tuple[bool, str, List[str]]:
    """Fetch the list of model IDs exposed by an OpenAI-compatible endpoint.

    ``connection`` selects the credential the caller explicitly provided:
    - ``"cloud"``: API key on the default provider (empty ``base_url`` → env
      default URL). ``api_key`` must be non-empty.
    - ``"local"``: self-hosted server (Ollama/LLaMA), ``base_url`` required,
      ``api_key`` optional.

    Like ``test_llm_connection`` this does NOT fall back to the server's env API
    key — a console user only ever lists models for *their own* credentials.
    Returns ``(ok, message, models)``.
    """
    settings = get_settings()
    if connection == "local":
        if not base_url:
            return False, "Enter the local server's Base URL to load models.", []
        effective_base = base_url
        effective_key = api_key or ""
    else:  # cloud
        if not api_key:
            return False, "Enter your API key to load models.", []
        effective_base = base_url or settings.GENERATION_BASE_URL or settings.OPENAI_BASE_URL
        effective_key = api_key
    try:
        client = openai.AsyncOpenAI(
            api_key=effective_key,
            base_url=effective_base,
        )
        listing = await asyncio.wait_for(client.models.list(), timeout=timeout)
        models = sorted({m.id for m in listing.data})
        if not models:
            return True, "Endpoint reached, but no models listed.", []
        return True, f"Found {len(models)} model(s).", models
    except asyncio.TimeoutError:
        return False, f"Model list timed out after {timeout:.0f}s — is the server running?", []
    except Exception as exc:  # noqa: BLE001
        return False, f"Could not fetch models: {str(exc)[:200]}", []


async def generate_answer(
    query: str,
    context: str,
    max_tokens: int = 800,
    app_name: str = "",
    timeout: Optional[float] = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    llm_config: Optional[dict] = None,
) -> dict:
    """Generate synthesized answer from context using external OpenAI LLM call.

    ``llm_config`` optionally overrides the provider connection with per-app or
    global settings: ``{"base_url": ..., "api_key": ..., "model": ...}``. Any
    key left unset falls back to the environment default.

    Total wall-clock time is capped at ``timeout`` seconds (including internal
    retries) so a slow or rate-limited provider cannot stall the response; when
    the budget is exceeded a TimeoutError is raised so the caller may surface a
    real error instead of blocking for tens of seconds. ``timeout`` defaults to
    ``settings.GENERATION_TIMEOUT_SECONDS``.

    Returns dict with keys: answer, tokens_in, tokens_out.
    """
    settings = get_settings()
    if timeout is None:
        timeout = float(settings.GENERATION_TIMEOUT_SECONDS)
    try:
        return await asyncio.wait_for(
            _generate_call(query, context, max_tokens, app_name, settings, system_prompt, llm_config),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        logger.warning("Generation timed out after %.1fs; serving context fallback", timeout)
        raise
