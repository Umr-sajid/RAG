"""
rag_engine.py - hamara RAG engine, bilkul aasan version (sirf 5 classes!)

SOCHNA BILKUL AASAAN HAI:
    User sawal puchta hai
        -> engine sahi chunks (chhote tukray) dhoondta hai
        -> un me se best 3 chun kar jawab deta hai.

WRAPPER matlab kya hai?
    Wrapper = ek dabba (box). Bahar se sirf EK button dikhta hai,
    andar saara kaam chhupa hota hai.
    Example:  engine.ask("Refund policy kya hai?")
    Button dabao -> andar cache check, search, rerank, jawab -
    sab kuch ho jata hai. Bahar wale ko ye sab nahi pata.

RUN KARNA:  python3 rag_engine.py

======================================================================
4 PILLARS KAHAN HAIN? (sir yehi puchega - file me dhundna aasan hai)
======================================================================
1) ENCAPSULATION (dabba band rakhna)
   Chunk._text , RAGEngine._chunks , RAGEngine._cache
   -> naam se pehle "_" matlab "private". Bahar wala inhe seedha
      change nahi kar sakta. Sirf method (add_document / ask) se kaam hoga.
2) INHERITANCE (bachcha class, parent class se rule leta hai)
   KeywordRetriever(BaseRetriever)
   -> BaseRetriever kehta hai "har retriever ke paas search() hona chahiye".
3) ABSTRACTION (sirf rule, kaam nahi)
   BaseRetriever khud search NAHI karta. Wo sirf rule banata hai
   (@abstractmethod). Asli kaam bachcha class (KeywordRetriever) karta hai.
4) POLYMORPHISM (ek naam, alag kaam chal sakta hai)
   RAGEngine sirf ye kehta hai:  retriever.search(...)
   Aaj andar KeywordRetriever hai. Kal koi aur retriever de do,
   engine ka code same rahega, sirf andar ka kaam badal jayega.

Extra point (composition): RAGEngine ke ANDAR retriever aur reranker
objects hain. Matlab engine "has-a" (rakhta hai) retriever. Ye OOP ki
achi practice hai - sir ko ye bhi bata sakte ho.

======================================================================
MAIN.PY SE ISKO CALL KAISE KARTE HAIN? (connection samajhna sab se zaroori)
======================================================================
Asli app me `main.py` (FastAPI route) user ka sawal leta hai.
Phir wo is engine ko bulata hai - bilkul aise:

    from rag_engine import RAGEngine

    engine = RAGEngine()                                    # engine banao
    engine.add_document("Refund 14 din me milega...", "refund.txt")
                                                            # input 1: document ka text
    result = engine.ask("Refund policy kya hai?")           # input 2: user ka sawal
    print(result["answer"])                                 # output: jawab

Neeche file ke akhir me DEMO me bilkul yehi 3 lines chala kar dikhayi hain.
Real production me engine ki jagah asal services hain (chunking, embedding,
retrieval, reranking, generation - app/services/ wali files), lekin steps
bilkul yehi hain:  add document -> sawal -> search -> rerank -> jawab.
"""

import hashlib
import math
import re
from abc import ABC, abstractmethod


# ======================================================================
# CLASS 1: Chunk - text ka ek chhota tukra
# ======================================================================
class Chunk:
    """Ek chhota tukra (piece) of text. Jaise ek page ka ek hissa."""

    def __init__(self, text, source):
        self._text = text        # _ = private (ENCAPSULATION)
        self.source = source     # ye file konsi hai? (refund.txt waghera)

    @property
    def text(self):
        # Bahar wala chunk.text padh sakta hai, lekin badal nahi sakta.
        return self._text

    def __repr__(self):
        return "Chunk(" + self.source + ")"


# ======================================================================
# WRAPPER FUNCTIONS (ye classes nahi hain, sirf chhote aasan dabbe hain)
# ======================================================================
def words(text):
    """Wrapper: text do, words ki list milegi.
    'Refund Policy!' -> ['refund', 'policy']"""
    return re.findall(r"[a-z0-9]+", text.lower())


def make_chunks(text, source):
    """Wrapper: bara text do -> Chunk ki list milegi.
    Pehle paragraphs (ₙₙ) par kato, bara paragraph ho to
    40 words ke tukron me kaato (5 words overlap rakho taake
    adha sentence agle tukray me pura mil jaye)."""
    chunks = []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    for para in paragraphs:
        all_words = para.split()
        if len(all_words) <= 40:
            chunks.append(Chunk(para, source))
        else:
            for start in range(0, len(all_words), 35):   # 40 - 5 overlap
                piece = " ".join(all_words[start:start + 40])
                chunks.append(Chunk(piece, source))
    return chunks


def embed(text):
    """Wrapper: text do -> numbers ki list milegi.
    Ye text ka 'fingerprint' hai. Milta julta text = milte jultay numbers.
    (Real app me ye kaam ek asal AI model karta hai, yahan mock hai.)"""
    vector = [0.0] * 32
    for word in words(text):
        slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % 32
        vector[slot] += 1.0
    return vector


def cosine(a, b):
    """Wrapper: do number-lists do, jawab milega 0 se 1 tak.
    1 = bilkul same matlib, 0 = bilkul alag."""
    dot = sum(x * y for x, y in zip(a, b))
    size_a = math.sqrt(sum(x * x for x in a))
    size_b = math.sqrt(sum(y * y for y in b))
    if size_a == 0 or size_b == 0:
        return 0.0
    return dot / (size_a * size_b)


def build_context(chunks):
    """Wrapper: best chunks do -> ek bara text milega (LIMIT ke andar).
    Limit is liye hai taake engine ko bohot zyada text na mile."""
    text = ""
    for chunk in chunks:
        piece = "--- " + chunk.source + " ---\n" + chunk.text + "\n\n"
        if len(text) + len(piece) > 800:     # limit full? ruk jao
            break
        text += piece
    return text


def make_answer(question, chunks):
    """Wrapper: sawal + best chunks do -> jawab (string) milega.
    Mock LLM: chunks me se wo sentence uthata hai jo sawal se
    sab se zyada milta hai. Kuch na milay to seedha 'Sorry' kehta hai -
    jawab invent nahi karta."""
    # Chhote words (kya, hai, ki...) ka koi khaas matlab nahi hota,
    # is liye inhe ginna nahi - warna har sentence match ho jayega.
    small_words = {"what", "is", "the", "a", "of", "how", "much", "do", "i", "you",
                   "kya", "hai", "hain", "ki", "ka", "ke", "me", "mein", "se",
                   "aur", "kitna", "kitni", "kitne", "lagta", "hota", "hoti", "to"}
    q_words = set(words(question)) - small_words
    best_sentence, best_score = "", 0
    for chunk in chunks:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
            if len(words(sentence)) < 4:
                continue
            score = len(q_words & set(words(sentence)))
            if score > best_score:
                best_score, best_sentence = score, sentence.strip()
    if best_score == 0:
        return "Sorry, I could not find this in my documents."
    return best_sentence


# ======================================================================
# CLASS 2: BaseRetriever - sirf RULE (ABSTRACTION)
# ======================================================================
class BaseRetriever(ABC):
    """Ye khud search NAHI karta. Ye sirf rule banata hai:
    'har retriever ke paas search() hona chahiye.'
    Jo class is rule ko follow na kare, Python uska object banayega hi nahi."""

    @abstractmethod
    def search(self, question, chunks):
        """Har bachcha class ye function zaroor banayega:
        sawal + saaray chunks do -> best chunks ki list wapis do."""
        pass


# ======================================================================
# CLASS 3: KeywordRetriever - asal search karne wala (INHERITANCE)
# ======================================================================
class KeywordRetriever(BaseRetriever):   # <-- INHERITANCE: BaseRetriever ka bachcha
    """Do tareeqon se score deta hai, phir top 10 deta hai:
    1) kitnay words sawal se milay (keyword match)
    2) numbers (embed) kitnay milay (meaning match)
    Dono mila kar bari score wala chunk upar."""

    def search(self, question, chunks):
        q_words = set(words(question))
        q_numbers = embed(question)
        scored = []
        for chunk in chunks:
            word_score = len(q_words & set(words(chunk.text)))
            number_score = cosine(q_numbers, embed(chunk.text))
            total = word_score + number_score
            if total > 0:
                scored.append((total, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)   # bari score pehle
        return [chunk for score, chunk in scored[:10]]         # TOP 10


# ======================================================================
# CLASS 4: Reranker - top 10 me se best 3 chunne wala
# ======================================================================
class Reranker:
    """Double-check karne wala. Search ne 10 diye, ab ye har chunk ko
    sawal se dobara mila kar sirf best 3 rakhta hai.
    Kyun? Kyunke ghalat chunk andar gaya to jawab ghalat hoga."""

    def rerank(self, question, chunks, top_k=3):
        q_words = set(words(question))
        phrase = question.strip().lower()

        def score(chunk):
            points = len(q_words & set(words(chunk.text)))
            if phrase in chunk.text.lower():
                points += 2        # pura sawal bilkul mil gaya to bonus
            return points

        best = sorted(chunks, key=score, reverse=True)
        return best[:top_k]        # TOP 3


# ======================================================================
# CLASS 5: RAGEngine - MAIN CLASS (wrapper dabba, sab iske andar hai)
# ======================================================================
class RAGEngine:
    """Bahar wala sirf 2 kaam dekhta hai:
        engine.add_document(text, source)   # document andar daalo
        engine.ask("sawal?")                # sawal puchho, jawab lo
    Baaki saara kaam (cache, search, rerank, jawab) andar chhupa hai.
    COMPOSITION: iske andar retriever + reranker objects rehte hain."""

    total_asked = 0    # class variable: SAB engines ke liye ek hi counter

    def __init__(self, retriever=None, reranker=None):
        # POLYMORPHISM: retriever koi bhi ho sakta hai jo BaseRetriever ka
        # bachcha ho. Engine sirf .search() bulayega, andar ka nahi dekhega.
        self.retriever = retriever or KeywordRetriever()
        self.reranker = reranker or Reranker()
        self._chunks = []      # private: hamari knowledge (documents)
        self._cache = {}       # private: pehle wale jawab (phir se kaam na ho)

    @property
    def chunks(self):
        # ENCAPSULATION: bahar ko COPY milti hai, asli list nahi.
        # Is liye bahar wala hamaray chunks kharab nahi kar sakta.
        return list(self._chunks)

    @property
    def cache_size(self):
        return len(self._cache)

    def add_document(self, text, source="doc.txt"):
        """Wrapper: document ka text do -> andar chunks ban kar
        hamari knowledge me add ho jayein ge. Kitnay chunks banay, wo return."""
        self._chunks.extend(make_chunks(text, source))
        return len(self._chunks)

    def ask(self, question):
        """Wrapper (MAIN DABBA): sawal do -> jawab milega.
        Andar 5 steps hain, bahar wale ko ek bhi nahi pata:
          1. Cache dekho (pehle pucha hai? to purana jawab hi do)
          2. Search karo   -> top 10 chunks
          3. Rerank karo   -> top 3 chunks
          4. Context banao -> 1 bara text (limit ke andar)
          5. Jawab banao   -> aur cache me save kar do"""
        RAGEngine.total_asked += 1

        # Step 1: cache check
        key = question.strip().lower()
        if key in self._cache:
            return {**self._cache[key], "cached": True}

        # Step 2 + 3: search (top 10) phir rerank (top 3)
        found = self.retriever.search(question, self._chunks)
        best = self.reranker.rerank(question, found, top_k=3)

        # Step 4: context banao (real app me ye text LLM ko jata hai)
        context = build_context(best)

        # Step 5: jawab banao
        if context.strip():
            answer = make_answer(question, best)
        else:
            answer = "Sorry, I could not find this in my documents."

        result = {
            "answer": answer,
            "sources": [] if answer.startswith("Sorry") else [c.source for c in best],
            "cached": False,
        }
        if not answer.startswith("Sorry"):
            self._cache[key] = result      # ag metrics: dobara aaye to cache se
        return result


# ======================================================================
# DEMO - ye hissa "main.py jaisa" hai.
# main.py user ka sawal leta hai, phir neeche wali 3 lines chalata hai.
# Tum sir ko yehi dikha kar bolo: "sir, main.py se input ye aata hai..."
# ======================================================================
if __name__ == "__main__":
    # ---- main.py ka kaam shuru (example) -------------------------------
    engine = RAGEngine()                                    # 1) engine banao

    # 2) input 1: document ka text andar daalo
    engine.add_document(
        "Refund policy. Kunsi bhi unused cheez 14 din ke andar wapis "
        "kar sakte ho, full refund milega. Refund 5 working days me "
        "original payment method par aata hai.", "refund.txt")
    engine.add_document(
        "Nova 999 phone ki price 499 dollars hai. Is me 128 GB storage "
        "aur 2 saal ki warranty hai.", "nova999.txt")
    engine.add_document(
        "Delivery 3 se 5 working days me hoti hai. 75 dollars se zyada "
        "ke order par delivery free hai.", "delivery.txt")
    engine.add_document(
        "Store subah 9 se raat 9 tak khula hai, Monday se Saturday.", "hours.txt")

    # 3) input 2: user ka sawal puchho, jawab lo
    questions = [
        "Refund policy kya hai? Kitne din me return kar sakte hain?",
        "Nova 999 phone ki price kitni hai?",
        "Delivery me kitna time lagta hai?",
        "France ki capital kya hai?",        # documents me nahi hai -> Sorry
        "Nova 999 phone ki price kitni hai?", # dobara pucha -> cache se jawab
    ]
    for question in questions:
        result = engine.ask(question)
        print("Sawal :", question)
        print("Jawab :", result["answer"])
        print("Source:", result["sources"], "| cache se mila:", result["cached"])
        print("-" * 60)

    print("Total sawal (sab engines ka ek counter):", RAGEngine.total_asked)
    print("Cache me kitne jawab save hain:", engine.cache_size)
