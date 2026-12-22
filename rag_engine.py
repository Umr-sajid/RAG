"""
rag_engine.py  -  Simplified OOP version of our RAG engine (for presentation)

WHAT IS THIS FILE?
------------------
This is a small, easy-to-understand version of the real RAG pipeline,
rewritten using basic OOP (classes) and MOCKED data. It needs no database,
no Redis, no API key and no internet - pure Python standard library only.

    Run it:   python3 rag_engine.py

HOW DOES THIS MAP TO THE REAL (PRODUCTION) APPLICATION?
-------------------------------------------------------
Real app (yourbot.dedyn.io) is split into many service files. This one
teaching file puts the same ideas into simple classes:

    Real production file                     This file (OOP demo)
    ---------------------------------------  --------------------------------
    app/routers/query.py  (_run_query_impl)  RAGEngine.query()      <- wrapper
    app/services/caching.py  (Redis)         SimpleCache            (dict)
    app/services/embedding.py (fastembed)    SimpleEmbedder         (mock)
    app/services/chunking.py                 TextChunker
    app/services/retrieval.py (BM25+vector)  KeywordRetriever + VectorRetriever
                                             + RankFusion (RRF)
    app/services/reranking.py (cross-enc.)   SimpleReranker
    app/services/generation.py build_context ContextBuilder
    app/services/generation.py generate_answer MockGenerator         (no LLM)

The STEP ORDER is the same as production:
    question -> cache check -> retrieve (top ~10) -> rerank (top 3)
             -> build context -> generate answer -> cache + return

BASIC OOP CONCEPTS USED IN THIS FILE (sir may ask these!)
----------------------------------------------------------
1. Class & Object      : RAGEngine, SimpleCache, ...  engine = RAGEngine()
2. __init__ / self     : every class sets up its own data in __init__
3. Encapsulation       : private data shown with _  e.g. self._chunks,
                         self._store  - outside code uses safe methods only
4. Inheritance         : BaseRetriever -> KeywordRetriever, VectorRetriever
                         BaseReranker  -> SimpleReranker
5. Abstraction (ABC)   : BaseRetriever / BaseReranker define the "job"
                         every child MUST do, without doing the work itself
6. Polymorphism        : RAGEngine only calls retriever.search(...) and
                         reranker.rerank(...) - it does not care which
                         subclass is inside. Swap the object = swap behaviour.
7. Composition         : RAGEngine HAS-A embedder, retrievers, reranker,
                         cache, generator (it is not one of them; it owns them)
8. Wrapper / Facade    : RAGEngine.query() is ONE wrapper method hiding the
                         whole 6-step pipeline. embed_query() wraps embed_text().
9. @property           : engine.chunks  (read-only view of private _chunks)
10. Class vs instance  : RAGEngine.total_queries is shared by ALL objects;
                         self._chunks belongs to ONE object only.
"""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Small helper functions (plain functions - not every helper needs a class)
# ---------------------------------------------------------------------------

def _words(text: str) -> List[str]:
    """Break text into lowercase words. Example: 'Refund Policy!' -> ['refund','policy']"""
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalize_query(query: str) -> str:
    """Make two questions that MEAN the same look the same for the cache.

    'What is the refund policy?' and '  what is the refund policy  '
    must hit the same cache key, so we trim, lowercase and remove '?'.
    (Real app does the same job in services/caching.py: normalize_query.)
    """
    cleaned = re.sub(r"\s+", " ", query.strip().lower())
    return cleaned.strip("?.! ")


# ---------------------------------------------------------------------------
# CLASS 1: RAGConfig - settings object (encapsulation of configuration)
# ---------------------------------------------------------------------------

class RAGConfig:
    """Settings for one RAG engine. One object = one app's settings.

    In production each tenant app has its own config row in the database
    (top_k, rerank_top_k, max tokens...). Here it is just a Python object.
    """

    def __init__(self, top_k_retrieval: int = 10, top_k_rerank: int = 3,
                 max_context_chars: int = 1000):
        self.top_k_retrieval = top_k_retrieval    # how many chunks to fetch first
        self.top_k_rerank = top_k_rerank          # how many to keep after reranking
        self.max_context_chars = max_context_chars  # budget for the final context

    def __repr__(self) -> str:
        return (f"RAGConfig(top_k_retrieval={self.top_k_retrieval}, "
                f"top_k_rerank={self.top_k_rerank}, "
                f"max_context_chars={self.max_context_chars})")


# ---------------------------------------------------------------------------
# CLASS 2: DocumentChunk - one small piece of text (a "chunk")
# ---------------------------------------------------------------------------

class DocumentChunk:
    """One chunk of text with its id and source file name.

    Production equivalent: a row in the `chunks` table / ChunkScore object.
    """

    def __init__(self, chunk_id: int, content: str, source: str = "manual"):
        self.chunk_id = chunk_id          # instance variable (belongs to this object)
        self.content = content
        self.source = source

    @property
    def word_count(self) -> int:
        """@property lets us write chunk.word_count like an attribute,
        while Python still runs this method behind the scenes."""
        return len(_words(self.content))

    def __repr__(self) -> str:
        return f"DocumentChunk(id={self.chunk_id}, source={self.source!r}, words={self.word_count})"


# ---------------------------------------------------------------------------
# CLASS 3: TextChunker - splits a long document into small chunks
# ---------------------------------------------------------------------------

class TextChunker:
    """Wrapper around chunking logic: text in -> list[DocumentChunk] out.

    Why chunk at all? An LLM/database works better with small pieces.
    We SPLIT first by paragraphs, then by a sliding window of words
    (with a little overlap, so a sentence cut in half still appears whole
    in the next chunk). Real app: services/chunking.py (tiktoken based).
    """

    def __init__(self, max_words: int = 40, overlap_words: int = 5):
        self.max_words = max_words
        self.overlap_words = overlap_words
        self._next_id = 1                 # private: only this class changes it

    def chunk(self, text: str, source: str = "manual") -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]

        for para in paragraphs:
            words = para.split()
            if len(words) <= self.max_words:
                chunks.append(self._make_chunk(para, source))
            else:
                # Sliding window: take max_words, step forward (max-overlap)
                step = self.max_words - self.overlap_words
                for start in range(0, len(words), step):
                    piece = " ".join(words[start:start + self.max_words])
                    if piece.strip():
                        chunks.append(self._make_chunk(piece, source))
        return chunks

    def _make_chunk(self, content: str, source: str) -> DocumentChunk:
        """Private helper (single leading _ = 'for internal use').
        Creates one chunk and moves the id counter forward by 1."""
        chunk = DocumentChunk(self._next_id, content, source)
        self._next_id += 1
        return chunk


# ---------------------------------------------------------------------------
# CLASS 4: SimpleEmbedder (MOCK embedding) - text -> list of numbers
# ---------------------------------------------------------------------------

class SimpleEmbedder:
    """Mock replacement for a real embedding model (fastembed / OpenAI).

    Real idea: an embedding model turns text into a vector (list of floats)
    so that similar meanings get similar vectors, and we can compare a
    question with a chunk using cosine similarity.

    Mock idea (easy version): each word votes for ONE slot in a small
    32-number vector (chosen by a hash). Words shared by question and
    chunk land in the same slots, so similar texts still score higher.
    Production: app/services/embedding.py - embed_texts() / embed_query().
    """

    DIMENSION = 32                        # CLASS variable: shared by all embedders

    def embed_text(self, text: str) -> List[float]:
        vector = [0.0] * self.DIMENSION
        for word in _words(text):
            slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.DIMENSION
            vector[slot] += 1.0
        return vector

    def embed_query(self, query: str) -> List[float]:
        """WRAPPER function: embed_query wraps embed_text for a single
        question, so callers don't need to build a list themselves.
        (Same pattern as production: embed_query() wraps embed_texts([text]).)"""
        return self.embed_text(query)

    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        """@staticmethod = helper that belongs to the class but needs no
        object data. Cosine similarity: 1.0 = same direction, 0 = unrelated."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# CLASS 5 + 6: Retrievers - the "top rankers" (INHERITANCE + ABSTRACTION)
# ---------------------------------------------------------------------------

# A scored result is simply: (chunk, score) tuple. Easy to print/explain.
ScoredChunk = Tuple[DocumentChunk, float]


class BaseRetriever(ABC):
    """Abstract base class: defines the CONTRACT every retriever must follow.

    It does NOT do any searching itself (that is abstraction). Any child
    class MUST provide search() - Python will refuse to create an object
    of a child that forgets it. This guarantees RAGEngine can safely call
    .search(...) on any retriever (polymorphism)."""

    @abstractmethod
    def search(self, query: str, chunks: List[DocumentChunk]) -> List[ScoredChunk]:
        """Return matching chunks as (chunk, score), best first."""
        raise NotImplementedError


class KeywordRetriever(BaseRetriever):
    """Ranker #1: KEYWORD search (simplified BM25).

    Score = how many of the question's words appear in the chunk.
    Production: PostgreSQL BM25 (ts_rank_cd) in services/retrieval.py.
    Real BM25 also rewards rare words and punishes very long chunks;
    here we keep only the core idea so it is easy to explain."""

    def search(self, query: str, chunks: List[DocumentChunk]) -> List[ScoredChunk]:
        query_words = set(_words(query))
        if not query_words:
            return []
        results: List[ScoredChunk] = []
        for chunk in chunks:
            overlap = len(query_words & set(_words(chunk.content)))
            score = overlap / len(query_words)     # 0.0 .. 1.0
            if score > 0:
                results.append((chunk, score))
        results.sort(key=lambda item: item[1], reverse=True)
        return results


class VectorRetriever(BaseRetriever):
    """Ranker #2: VECTOR (semantic) search using cosine similarity.

    Production: pgvector cosine distance in services/retrieval.py.
    This retriever proves the composition idea clearly: it HAS-AN embedder
    (passed in __init__), it does not create one itself."""

    def __init__(self, embedder: SimpleEmbedder):
        self.embedder = embedder

    def search(self, query: str, chunks: List[DocumentChunk]) -> List[ScoredChunk]:
        query_vector = self.embedder.embed_query(query)
        results: List[ScoredChunk] = []
        for chunk in chunks:
            score = SimpleEmbedder.cosine_similarity(
                query_vector, self.embedder.embed_text(chunk.content))
            if score > 0:
                results.append((chunk, score))
        results.sort(key=lambda item: item[1], reverse=True)
        return results


# ---------------------------------------------------------------------------
# CLASS 7: RankFusion - merge both rankers fairly (RRF)
# ---------------------------------------------------------------------------

class RankFusion:
    """Reciprocal Rank Fusion (RRF): merge two ranked lists into ONE ranking.

    Problem: keyword scores (0..1) and vector scores (0..1) are not directly
    comparable. RRF ignores the raw scores and uses POSITIONS instead:
        fused_score = 1/(60 + rank_in_list_1) + 1/(60 + rank_in_list_2)
    A chunk ranked #1 by both retrievers wins. Simple, fair, no tuning.
    Production: same RRF (k=60) inside hybrid_search() in retrieval.py.
    """

    @staticmethod
    def fuse(ranked_lists: List[List[ScoredChunk]], top_k: int) -> List[ScoredChunk]:
        fused_scores: Dict[int, float] = {}
        chunk_by_id: Dict[int, DocumentChunk] = {}
        for ranked in ranked_lists:                       # each retriever's list
            for rank, (chunk, _score) in enumerate(ranked):  # rank = 0, 1, 2...
                fused_scores[chunk.chunk_id] = (
                    fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (60 + rank + 1))
                chunk_by_id[chunk.chunk_id] = chunk
        fused = [(chunk_by_id[cid], score) for cid, score in fused_scores.items()]
        fused.sort(key=lambda item: item[1], reverse=True)
        return fused[:top_k]


# ---------------------------------------------------------------------------
# CLASS 8 + 9: Reranker - re-score the top candidates (INHERITANCE again)
# ---------------------------------------------------------------------------

class BaseReranker(ABC):
    """Abstract contract for rerankers: take (chunk, score) list, return
    the best top_k in a better order."""

    @abstractmethod
    def rerank(self, query: str, candidates: List[ScoredChunk],
               top_k: int) -> List[ScoredChunk]:
        raise NotImplementedError


class SimpleReranker(BaseReranker):
    """Mock reranker (production: local cross-encoder ms-marco-MiniLM,
    fallback = one batched LLM scoring call - services/reranking.py).

    Why rerank AFTER retrieval? Retrieval casts a wide net (top 10).
    The reranker looks closely at each candidate vs the question and
    keeps only the best few (top 3) for the final answer - precision first.
    Mock scoring: word overlap + bonus if the full question phrase appears."""

    def rerank(self, query: str, candidates: List[ScoredChunk],
               top_k: int) -> List[ScoredChunk]:
        query_words = set(_words(query))
        phrase = query.strip().lower()
        rescored: List[ScoredChunk] = []
        for chunk, old_score in candidates:
            chunk_words = set(_words(chunk.content))
            overlap_ratio = (len(query_words & chunk_words) / len(query_words)
                             if query_words else 0.0)
            phrase_bonus = 0.5 if phrase and phrase in chunk.content.lower() else 0.0
            new_score = overlap_ratio * 2.0 + phrase_bonus + old_score * 0.1
            rescored.append((chunk, new_score))
        rescored.sort(key=lambda item: item[1], reverse=True)
        return rescored[:top_k]


# ---------------------------------------------------------------------------
# CLASS 10: SimpleCache - private dict cache (ENCAPSULATION demo)
# ---------------------------------------------------------------------------

class SimpleCache:
    """Cache wrapper: same question asked twice = answer once, reuse twice.

    Production: Redis with TTL in services/caching.py.
    Here: a plain dict, but the OOP point is identical - the storage
    (self._store) is PRIVATE. Nobody outside touches the dict directly;
    they must use get()/put(). That is encapsulation.
    """

    def __init__(self):
        self._store: Dict[str, dict] = {}
        self._hits = 0
        self._misses = 0

    def get(self, query: str) -> Optional[dict]:
        key = _normalize_query(query)
        if key in self._store:
            self._hits += 1
            return self._store[key]
        self._misses += 1
        return None

    def put(self, query: str, result: dict) -> None:
        self._store[_normalize_query(query)] = result

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    def __len__(self) -> int:
        return len(self._store)


# ---------------------------------------------------------------------------
# CLASS 11: ContextBuilder - pack chunks into one text under a budget
# ---------------------------------------------------------------------------

class ContextBuilder:
    """Builds the context block that is handed to the generator.

    Production: build_context() in services/generation.py, capped by
    max_context_tokens (~2500). Here the budget is characters, same idea."""

    def __init__(self, max_chars: int = 1000):
        self.max_chars = max_chars

    def build(self, scored_chunks: List[ScoredChunk]) -> str:
        blocks: List[str] = []
        used = 0
        for index, (chunk, _score) in enumerate(scored_chunks, start=1):
            block = f"--- Source [{index}] ({chunk.source}) ---\n{chunk.content}\n\n"
            if used + len(block) > self.max_chars:
                break                      # budget full: stop, don't exceed it
            blocks.append(block)
            used += len(block)
        return "".join(blocks).strip()


# ---------------------------------------------------------------------------
# CLASS 12: MockGenerator - makes the final answer WITHOUT any LLM API
# ---------------------------------------------------------------------------

class MockGenerator:
    """Mock replacement for the real LLM call (generate_answer()).

    Real app sends context+question to Gemini/OpenAI and gets a written
    answer. For a classroom demo with no API key, this mock does the
    honest equivalent: it picks the sentence(s) from the retrieved chunks
    that overlap most with the question and returns them as the answer.
    """

    # Stop-words carry no topic meaning, so they must not count as a
    # "match". Without this, 'What is the capital of France?' would falsely
    # match any chunk containing the word 'is'.
    _STOPWORDS = {"what", "is", "the", "a", "an", "of", "how", "much", "does",
                  "do", "can", "i", "you", "me", "in", "on", "for", "and", "to"}

    def generate(self, query: str, chunks: List[DocumentChunk]) -> str:
        query_words = set(_words(query)) - self._STOPWORDS
        best_sentences: List[Tuple[int, str]] = []
        for chunk in chunks:
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.content):
                sentence = sentence.strip()
                if len(_words(sentence)) < 4:     # skip tiny fragments/headers
                    continue
                overlap = len(query_words & set(_words(sentence)))
                best_sentences.append((overlap, sentence))
        # Honest failure case: no meaningful word matched -> say so instead
        # of inventing an answer (real app does the same: no context, no answer).
        if not best_sentences or max(score for score, _s in best_sentences) == 0:
            return "I could not find anything relevant in the documents."
        best_sentences.sort(key=lambda item: item[0], reverse=True)
        top = [s for _score, s in best_sentences[:2] if s]
        return " ".join(top) if top else "I could not find anything relevant in the documents."


# ---------------------------------------------------------------------------
# CLASS 13: RAGEngine - the WRAPPER / FACADE (composition of everything)
# ---------------------------------------------------------------------------

class RAGEngine:
    """The main class. This is the object the rest of an application uses.

    COMPOSITION: RAGEngine HAS-A config, embedder, two retrievers, reranker,
    cache, chunker, context builder and generator. It does not inherit
    their jobs - it COORDINATES them. That is why the same engine code works
    unchanged if we swap SimpleReranker for a better one (polymorphism).

    WRAPPER IDEA: outside code only learns TWO methods - ingest & query.
    All pipeline steps (cache -> retrieve -> fuse -> boost -> rerank ->
    context -> generate) are hidden inside query(). In production, the
    FastAPI route POST /query/{app_id} (routers/query.py) plays exactly
    this wrapper role and calls the service functions in the same order.
    """

    total_queries = 0        # CLASS variable: ONE counter shared by ALL engines

    def __init__(self, config: Optional[RAGConfig] = None,
                 embedder: Optional[SimpleEmbedder] = None,
                 reranker: Optional[BaseReranker] = None,
                 cache: Optional[SimpleCache] = None):
        # Dependency injection: objects are passed IN (or sensible defaults
        # are created). This is what makes swapping parts easy to explain.
        self.config = config or RAGConfig()
        self.embedder = embedder or SimpleEmbedder()
        self.keyword_retriever = KeywordRetriever()
        self.vector_retriever = VectorRetriever(self.embedder)
        self.reranker = reranker or SimpleReranker()
        self.cache = cache or SimpleCache()
        self.chunker = TextChunker()
        self.context_builder = ContextBuilder(self.config.max_context_chars)
        self.generator = MockGenerator()
        self._chunks: List[DocumentChunk] = []     # private knowledge base

    # -- encapsulation: read-only view of the private list ------------------
    @property
    def chunks(self) -> List[DocumentChunk]:
        """Returns a COPY, so outside code cannot corrupt self._chunks."""
        return list(self._chunks)

    # -- ingestion (production: POST /ingest -> chunking -> embed -> store) -
    def ingest_text(self, text: str, source: str = "manual") -> int:
        """Chunk one text and add the chunks to this engine's knowledge base.
        Returns how many chunks were added."""
        new_chunks = self.chunker.chunk(text, source=source)
        self._chunks.extend(new_chunks)
        return len(new_chunks)

    def ingest_documents(self, documents: List[Tuple[str, str]]) -> int:
        """Wrapper: ingest many (source, text) pairs in one call."""
        total = 0
        for source, text in documents:
            total += self.ingest_text(text, source=source)
        return total

    # -- retrieval wrapper (production: hybrid_search in retrieval.py) ------
    def _retrieve(self, query: str) -> List[ScoredChunk]:
        """Private wrapper: run BOTH rankers, fuse with RRF, apply a small
        exact-number boost, and return the top_k_retrieval candidates."""
        by_keyword = self.keyword_retriever.search(query, self._chunks)
        by_vector = self.vector_retriever.search(query, self._chunks)
        fused = RankFusion.fuse([by_keyword, by_vector], self.config.top_k_retrieval)

        # Regex/exact boost (simplified): if the question contains a number
        # like '999' and a chunk contains that exact number, boost it x2.
        # Production does this with regex_boost_patterns + exact-match lookup.
        numbers = re.findall(r"\d+", query)
        if numbers:
            boosted: List[ScoredChunk] = []
            for chunk, score in fused:
                if any(re.search(rf"\b{re.escape(n)}\b", chunk.content) for n in numbers):
                    score = score * 2.0
                boosted.append((chunk, score))
            boosted.sort(key=lambda item: item[1], reverse=True)
            fused = boosted
        return fused

    # -- THE main wrapper method (production: _run_query_impl) --------------
    def query(self, question: str) -> dict:
        """Ask a question. Returns {'answer', 'sources', 'cached', ...}.

        Steps (same order as production POST /query/{app_id}):
          1. cache check          4. rerank to top_k_rerank
          2. retrieve + fuse      5. build context (budget-capped)
          3. (number boost)       6. generate answer, store in cache
        """
        RAGEngine.total_queries += 1
        start = _normalize_query(question)

        # STEP 1: cache wrapper
        cached = self.cache.get(question)
        if cached is not None:
            return {**cached, "cached": True}

        # STEP 2+3: retrieval (top rankers + RRF + boost)
        candidates = self._retrieve(question)

        # STEP 4: reranking (polymorphism: any BaseReranker subclass works)
        reranked = self.reranker.rerank(question, candidates, self.config.top_k_rerank)

        # STEP 5: context building under budget
        context = self.context_builder.build(reranked)
        top_chunks = [chunk for chunk, _score in reranked]

        # STEP 6: generation (mock LLM) + cache the result
        if not context.strip():
            answer = "I could not find anything relevant in the documents."
        else:
            answer = self.generator.generate(question, top_chunks)

        not_found = answer.startswith("I could not find")
        result = {
            "answer": answer,
            # If nothing relevant matched, claim no sources (don't show noise).
            "sources": [] if not_found else [chunk.source for chunk in top_chunks],
            "chunks_used": 0 if not_found else len(top_chunks),
            "cached": False,
            "normalized_query": start,
        }
        # Production also refuses to cache low-quality / not-found answers,
        # so a corrected document can answer the same question later.
        if not not_found:
            self.cache.put(question, result)
        return result

    def __repr__(self) -> str:
        return (f"RAGEngine(chunks={len(self._chunks)}, "
                f"config={self.config!r}, cache_entries={len(self.cache)})")


# ---------------------------------------------------------------------------
# Mock data + demo (runs only when WE run this file directly)
# ---------------------------------------------------------------------------

SAMPLE_DOCUMENTS: List[Tuple[str, str]] = [
    ("refund-policy.txt",
     "Refund policy. You can return any unused product within 14 days of "
     "purchase for a full refund. Refunds are paid to the original payment "
     "method within 5 working days. Opened electronics carry a 10 percent "
     "restocking deduction."),
    ("store-hours.txt",
     "Store hours. Our store is open Monday to Saturday from 9 AM to 9 PM "
     "and on Sunday from 10 AM to 6 PM. Online ordering is available 24 hours "
     "every day including public holidays."),
    ("phone-nova-999.txt",
     "The Nova 999 smartphone costs 499 dollars and comes with 128 GB "
     "storage and a 2 year warranty. It is available in black and silver "
     "colours in stock at our main store."),
    ("warranty.txt",
     "Warranty. Every product above 100 dollars includes a free 2 year "
     "warranty covering manufacturing defects. Warranty does not cover "
     "accidental damage, water damage or cracked screens."),
    ("delivery.txt",
     "Delivery. Standard delivery takes 3 to 5 working days and is free "
     "for orders above 75 dollars. Express delivery takes 1 working day "
     "and costs 8 dollars at checkout."),
    ("membership.txt",
     "Membership. Gym membership costs 30 dollars per month with no joining "
     "fee in January. Members get free access to all classes and a 14 day "
     "money back trial period if you are not satisfied."),
]


def _demo() -> None:
    print("=" * 70)
    print("OOP RAG ENGINE DEMO  (mocked data, no server / DB / API key)")
    print("=" * 70)

    # This is exactly how a main application would use this file:
    #   from rag_engine import RAGEngine
    #   engine = RAGEngine()
    engine = RAGEngine()
    added = engine.ingest_documents(SAMPLE_DOCUMENTS)
    print(f"\nIngested {added} chunks from {len(SAMPLE_DOCUMENTS)} documents.")
    print(f"Engine object: {engine!r}\n")

    questions = [
        "What is the refund policy and within how many days can I return a product?",
        "How much does the Nova 999 phone cost?",
        "How long does delivery take?",
        "What is the capital of France?",          # not in docs -> honest "not found"
        "How much does the Nova 999 phone cost?",  # repeated -> cache HIT demo
    ]
    for question in questions:
        result = engine.query(question)
        print("-" * 70)
        print(f"Q: {question}")
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']} | cached={result['cached']} "
              f"| chunks_used={result['chunks_used']}")

    print("-" * 70)
    print(f"total_queries (class variable, shared): {RAGEngine.total_queries}")
    print(f"cache hits={engine.cache.hits} misses={engine.cache.misses} "
          f"entries={len(engine.cache)}")
    print("Demo finished OK.")


if __name__ == "__main__":
    _demo()
