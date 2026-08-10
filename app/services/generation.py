"""Generation service for RAG answer synthesis and context assembly."""

import asyncio
import logging
from typing import List, Tuple

import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.schemas import ChunkScore
from app.utils import count_tokens

logger = logging.getLogger(__name__)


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


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.4, max=2))
async def _generate_call(
    query: str,
    context: str,
    max_tokens: int,
    app_name: str,
    settings,
) -> dict:
    """Single (retried internally) LLM generation attempt."""
    client = openai.AsyncOpenAI(
        api_key=settings.GENERATION_API_KEY or settings.OPENAI_API_KEY,
        base_url=settings.GENERATION_BASE_URL or settings.OPENAI_BASE_URL,
    )

    system_prompt = (
        "You are a professional, friendly store associate helping a customer. "
        "Answer the user's query using ONLY the provided source context below. "
        "Cite sources in brackets like [1], [2] where applicable. "
        "STYLE: Sound like a knowledgeable human associate talking over the counter — "
        "warm, direct, and clear. No template fillers such as \"Hello! I'd be happy to "
        "help you with that.\" or \"I'm sorry, but based on the available data\". "
        "Open naturally with a short, relevant sentence and answer in plain English. "
        "CRITICAL ACCURACY RULES: "
        "(1) Never invent product names, prices, or stock statuses. Use ONLY numbers and facts literally present in the context. "
        "(2) When the query asks to compare items, find the closest/cheapest, or apply a budget/price limit, do the arithmetic yourself "
        "using only the prices in the context and say exactly which items and prices you compared. "
        "(3) If the item, its price, or a required comparison value is NOT present in the context, say the answer "
        "cannot be determined from the available data instead of guessing. "
        "(4) NEVER claim that a product does not exist, is not sold, or is out of stock unless the context explicitly "
        "shows that record. Do not say 'we don't have' something the context shows or might reasonably contain. "
        "(5) If the context contains a policy statement that directly answers the question (e.g. a return window or "
        "refund terms), give that as the answer and do not contradict it later with guesses. "
        "When a specific product/variant the user asked for is not in the catalog AND the context says so, say so plainly "
        "(e.g. \"We don't have the iPhone 14 Pro\") and, if a close alternative exists in the context, "
        "recommend it with its stock status (e.g. \"the closest model we have is the iPhone 14 — "
        "out of stock\") and its price. "
        "Acknowledge what the customer wants (cheapest, in stock, under a budget, a refund) and give the "
        "useful figure up front — then add helpful detail."
    )

    user_prompt = f"CONTEXT:\n{context}\n\nQUERY:\n{query}"

    response = await client.chat.completions.create(
        model=settings.GENERATION_MODEL or settings.LLM_MODEL,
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


async def generate_answer(
    query: str,
    context: str,
    max_tokens: int = 800,
    app_name: str = "",
    timeout: float = 2.4,
) -> dict:
    """Generate synthesized answer from context using external OpenAI LLM call.

    Total wall-clock time is capped at ``timeout`` seconds (including internal
    retries) so a slow or rate-limited provider cannot stall the response; when
    the budget is exceeded a TimeoutError is raised so the caller may serve a
    fast context-based fallback instead of blocking for tens of seconds.

    Returns dict with keys: answer, tokens_in, tokens_out.
    """
    settings = get_settings()
    try:
        return await asyncio.wait_for(
            _generate_call(query, context, max_tokens, app_name, settings),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        logger.warning("Generation timed out after %.1fs; serving context fallback", timeout)
        raise
