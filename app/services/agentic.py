"""Agentic orchestration service for multi-step retrieval and targeted sub-query generation."""

import json
import logging
from typing import Any, List

import openai
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models import App
from app.schemas import ChunkScore
from app.services.embedding import embed_query
from app.services.generation import DEFAULT_SYSTEM_PROMPT, build_context, generate_answer
from app.services.reranking import rerank_chunks
from app.services.retrieval import hybrid_search

logger = logging.getLogger(__name__)


def _with_memory_instruction(system_prompt: str | None, history: str) -> str:
    """Augment the answering system prompt so follow-ups that refer back to the
    current chat are answered from the conversation history, not an unrelated
    retrieved snippet."""
    if not history:
        return system_prompt or ""
    instruction = (
        "\n\n######### CONVERSATION MEMORY\n"
        "A '[Conversation history]' block precedes the source context in the user "
        "message. It is the verbatim record of your previous replies to this customer. "
        "If the current question refers to a product, price, figure, or topic you just "
        "discussed ('it', 'that', 'the one you mentioned', 'what did you just tell me'), "
        "answer from the conversation history and treat it as ground truth — do not let "
        "unrelated retrieved snippets override it."
    )
    return (system_prompt or DEFAULT_SYSTEM_PROMPT) + instruction


def _generation_timeout(llm_config: dict | None) -> float:
    """Generation budget: longer for local/self-hosted LLM servers (LLaMA, Ollama)."""
    if llm_config:
        try:
            host = (llm_config.get("base_url") or "").lower()
            if host.startswith("http://") or "localhost" in host or "127.0.0.1" in host or "0.0.0.0" in host:
                return 90.0
        except Exception:  # noqa: BLE001
            pass
    return float(get_settings().GENERATION_TIMEOUT_SECONDS)


async def agentic_query(
    db: AsyncSession,
    redis: Redis,
    app: App,
    query: str,
    query_embedding: List[float],
    llm_config: dict | None = None,
    embedding_config: dict | None = None,
    history: str = "",
) -> dict[str, Any]:
    """Execute Agentic RAG workflow.

    1. Run initial hybrid search + reranking.
    2. Check if LLM requires additional sub-queries to answer query thoroughly.
    3. Issue up to app.max_agent_tool_calls targeted sub-queries.
    4. Retrieve, deduplicate, and rerank all gathered candidate chunks.
    5. Build final context and generate answer.
    6. Return answer, usage stats, and list of sub-query tool calls made.
    """
    settings = get_settings()
    llm_config = llm_config or {}
    planner_key = (
        llm_config.get("api_key") or settings.OPENAI_API_KEY or settings.GENERATION_API_KEY
    )
    planner_base = (
        llm_config.get("base_url") or settings.OPENAI_BASE_URL or settings.GENERATION_BASE_URL
    )
    planner_model = llm_config.get("model") or settings.LLM_MODEL or settings.GENERATION_MODEL
    client = openai.AsyncOpenAI(
        api_key=planner_key,
        base_url=planner_base,
    )

    tool_calls_log: list[str] = []
    chunk_dict: dict[str, ChunkScore] = {}
    total_tokens_in = 0
    total_tokens_out = 0

    # 1. Initial retrieval
    initial_candidates, _ = await hybrid_search(
        db=db,
        app_id=app.id,
        query=query,
        query_embedding=query_embedding,
        top_k=app.top_k or 15,
        regex_patterns=app.regex_boost_patterns,
    )

    reranked_initial = await rerank_chunks(query, initial_candidates, top_k=app.rerank_top_k or 5)
    for chunk in reranked_initial:
        chunk_dict[str(chunk.chunk_id)] = chunk

    # Check if agentic sub-queries are enabled and allowed
    max_tool_calls = app.max_agent_tool_calls if app.max_agent_tool_calls is not None else 2

    if max_tool_calls > 0:
        initial_context, _ = build_context(list(chunk_dict.values()), max_tokens=1500)

        prompt = (
            f"USER QUERY: {query}\n\n"
            f"INITIAL RETRIEVED CONTEXT:\n{initial_context}\n\n"
            + (f"CONVERSATION HISTORY:\n{history}\n\n" if history else "")
            + "Based on the initial context above, evaluate if additional specific sub-queries are needed to answer the user query completely.\n"
            f"If more information is needed, generate up to {max_tool_calls} targeted sub-queries.\n"
            "Return a JSON object with a 'sub_queries' array of strings. If no further queries are needed, return an empty array."
        )

        try:
            sub_q_res = await client.chat.completions.create(
                model=planner_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an agentic RAG query planner. Return ONLY valid JSON with key 'sub_queries'.",
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=250,
            )

            if sub_q_res.usage:
                total_tokens_in += sub_q_res.usage.prompt_tokens
                total_tokens_out += sub_q_res.usage.completion_tokens

            parsed = json.loads(sub_q_res.choices[0].message.content or "{}")
            sub_queries = parsed.get("sub_queries", [])
            if isinstance(sub_queries, list):
                sub_queries = sub_queries[:max_tool_calls]
            else:
                sub_queries = []

            # 3. Execute target sub-queries
            for sq in sub_queries:
                if not sq or not isinstance(sq, str):
                    continue
                tool_calls_log.append(sq)
                logger.info("Agentic tool call sub-query: %s", sq)

                sq_embedding = await embed_query(sq, embedding_config)
                sq_candidates, _ = await hybrid_search(
                    db=db,
                    app_id=app.id,
                    query=sq,
                    query_embedding=sq_embedding,
                    top_k=app.top_k or 15,
                    regex_patterns=app.regex_boost_patterns,
                )

                sq_reranked = await rerank_chunks(sq, sq_candidates, top_k=app.rerank_top_k or 5)
                for chunk in sq_reranked:
                    chunk_dict[str(chunk.chunk_id)] = chunk

        except Exception as e:
            logger.warning("Agentic sub-query planning failed: %s", e)

    # 4. Final context assembly & generation
    final_chunks = list(chunk_dict.values())
    final_chunks.sort(key=lambda c: c.score, reverse=True)

    context_str, used_chunk_ids = build_context(
        final_chunks, max_tokens=app.max_context_tokens or 2500
    )
    if history:
        context_str = f"{history}\n\n{context_str}".strip()

    gen_res = await generate_answer(
        query=query,
        context=context_str,
        max_tokens=app.max_output_tokens or 800,
        app_name=app.name,
        system_prompt=_with_memory_instruction(app.system_prompt or None, history),
        llm_config=llm_config,
        timeout=_generation_timeout(llm_config),
    )

    total_tokens_in += gen_res["tokens_in"]
    total_tokens_out += gen_res["tokens_out"]

    # Filter source chunks used
    used_id_set = set(used_chunk_ids)
    sources = [chunk for chunk in final_chunks if str(chunk.chunk_id) in used_id_set]

    return {
        "answer": gen_res["answer"],
        "sources": sources,
        "used_chunk_ids": used_chunk_ids,
        "tokens_in": total_tokens_in,
        "tokens_out": total_tokens_out,
        "tool_calls": tool_calls_log,
    }
