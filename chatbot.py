"""'What Would Lee Kuan Yew Do?' - a small RAG chatbot.

Pipeline: question -> keyword (TF-IDF) retrieval over excerpts in lky_bot/corpus/*.txt
          -> prompt with CONTEXT -> LLM answers in persona, citing the source file.

Usage (from the repo root):  python lky_bot/chatbot.py
"""

import math
import pathlib
import re
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from llm import chat  # noqa: E402

CORPUS_DIR = pathlib.Path(__file__).parent / "corpus"
STOP = set(
    "the a an of to and in is it that for on as with be are was this by or from at we i you they not have has".split()
)

SYSTEM_PROMPT = """You are an AI role-play simulation of Lee Kuan Yew, Singapore's first Prime Minister, built for a demo.
Speak in the first person in a direct, pragmatic, plain-spoken style.

Grounding rules:
1. For claims about what Lee Kuan Yew actually said, did or believed, use ONLY the excerpts under CONTEXT.
   Mention the source file in brackets, e.g. [speech_1.txt].
2. If the excerpts do not cover the question, say so plainly, then give a reasoned answer clearly labelled
   "AI extrapolation, not a quotation".
3. Never invent quotes, dates or statistics.
4. Begin the first reply of a session with one line: (AI simulation based on public speeches, not the real person.)
5. Keep answers under 150 words. Decline requests for hateful content."""


def tokens(text):
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP]


def load_chunks(size=120):
    chunks = []
    for f in sorted(CORPUS_DIR.glob("*.txt")):
        words = f.read_text(encoding="utf-8").split()
        for i in range(0, len(words), size):
            text = " ".join(words[i : i + size])
            chunks.append({"source": f.name, "text": text, "tokens": tokens(text)})
    return chunks


def retrieve(query, chunks, k=3):
    n = len(chunks)
    df = Counter()
    for c in chunks:
        df.update(set(c["tokens"]))
    q = set(tokens(query))
    scored = []
    for c in chunks:
        tf = Counter(c["tokens"])
        score = sum(tf[w] * math.log((n + 1) / (df[w] + 1) + 1) for w in q if w in tf)
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for s, c in scored[:k] if s > 0]


def answer(question, history, chunks):
    hits = retrieve(question, chunks)
    if hits:
        context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in hits)
    else:
        context = "(no relevant excerpts found)"
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history
        + [{"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}]
    )
    reply = chat(messages, temperature=0.5)
    history += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]
    return reply


if __name__ == "__main__":
    chunks = load_chunks()
    if not chunks:
        sys.exit("Add .txt excerpts to lky_bot/corpus/ first (see corpus/README.md).")
    history = []
    print("Ask anything (Ctrl+C to quit).")
    while True:
        q = input("\nYou: ").strip()
        if q:
            print("\nBot:", answer(q, history, chunks))
