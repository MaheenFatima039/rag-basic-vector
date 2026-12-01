"""Step 5 – Generation.

Builds a grounded prompt from the retrieved chunks and asks a language model
to answer *only* from that context. Three back-ends are supported:

* ``hf``     – local Hugging Face model (default ``google/flan-t5-base``), free, no API key, CPU-friendly
* ``groq``   – Groq cloud API (needs a free GROQ_API_KEY), default llama-3.3-70b-versatile
* ``openai`` – any OpenAI-compatible API (OpenAI, Together, or a local Ollama server)
* ``none``   – no LLM; returns the best-matching passage (useful for testing retrieval)
"""
from __future__ import annotations

import os

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"

from .chunker import Chunk

PROMPT_TEMPLATE = """You are a helpful HR assistant for Northwind Analytics.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the handbook."

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{c.metadata.get('title', c.metadata.get('source'))}]\n{c.text.replace('**', '')}" for c in chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


class Generator:
    def __init__(self, backend: str = "hf", model: str | None = None, api_key: str | None = None, base_url: str | None = None):
        self.backend = backend
        if backend == "hf":
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.model_name = model or "google/flan-t5-base"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        elif backend in ("openai", "groq"):
            from openai import OpenAI

            if backend == "groq":
                self.model_name = model or os.getenv("GROQ_MODEL", GROQ_DEFAULT_MODEL)
                base_url = base_url or GROQ_BASE_URL
                api_key = api_key or os.getenv("GROQ_API_KEY")
                if not api_key:
                    raise ValueError("Groq needs an API key: set GROQ_API_KEY or paste it in the app sidebar")
            else:
                self.model_name = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
                base_url = base_url or os.getenv("LLM_BASE_URL")
                api_key = api_key or os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "ollama"))
            self.client = OpenAI(base_url=base_url, api_key=api_key)
        elif backend == "none":
            self.model_name = "extractive"
        else:
            raise ValueError("backend must be one of: hf, groq, openai, none")

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return "I don't know based on the handbook."
        if self.backend == "none":
            return chunks[0].text
        prompt = build_prompt(question, chunks)
        if self.backend == "hf":
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            output = self.model.generate(**inputs, max_new_tokens=128, num_beams=1)
            return self.tokenizer.decode(output[0], skip_special_tokens=True).replace("**", "").strip()
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content.strip()
