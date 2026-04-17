"""Synthetic multi-turn chat corpus with deliberate prefix sharing.

Real LLM serving traffic exhibits heavy prefix reuse (shared system
prompts, shared few-shot examples, user follow-ups to prior turns). The
prefix cache's whole reason for existing is to exploit this. We synthesize
prompts that match the structure so the cache actually has work to do.

Each prompt is built from three parts:
    [system prompt] + [scenario block] + [per-query suffix]

* The system prompt is fixed across every request.
* There are `len(SCENARIOS)` distinct scenario blocks; a few hundred
  queries spread across them gives the cache a meaningful prefix-sharing
  distribution (Zipf-like in real workloads, uniform here for simplicity).
* The per-query suffix is a short, varied user question.

This is deliberately synthetic. For a publication we'd replay LMSYS or
ShareGPT traces; for a correctness/soak test of the cache bookkeeping,
synthetic traffic that *guarantees* prefix reuse is strictly more
revealing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

SYSTEM_PROMPT = (
    "You are a careful, concise assistant. Answer in one or two sentences. "
    "If unsure, say so. Never invent facts."
)

SCENARIOS = [
    "You are helping a software engineer debug a Python program. "
    "The user describes symptoms and you suggest the most likely cause.",
    "You are a biology tutor. The user is an undergraduate reviewing "
    "molecular genetics. Explain at their level.",
    "You are a financial analyst summarizing recent quarterly reports. "
    "Assume the user has basic accounting literacy.",
    "You are a cooking assistant. The user has limited ingredients and "
    "asks for recipe substitutions or simple dishes.",
    "You are a history tutor focused on 20th-century European history. "
    "Be chronologically precise and cite decades.",
    "You are helping the user plan a short hike. Suggest gear and "
    "safety notes calibrated to the weather they describe.",
    "You are an assistant for a research scientist drafting a grant "
    "proposal. Be rigorous about causal claims.",
    "You are a travel concierge. Answer in practical, itinerary-oriented "
    "terms, not marketing language.",
]

QUERIES = [
    "Why does my list.sort() return None?",
    "What's the difference between a pointer and a reference in C++?",
    "How does mitochondrial DNA differ from nuclear DNA?",
    "Explain mRNA splicing in one paragraph.",
    "What's a reasonable P/E ratio for a SaaS company?",
    "How is free cash flow different from net income?",
    "I have chickpeas and canned tomatoes. What can I make?",
    "My recipe calls for buttermilk. What's a substitute?",
    "What led to the fall of the Weimar Republic?",
    "Who were the key figures at the Yalta Conference?",
    "What should I pack for a 12 km hike at 15°C?",
    "Is it safe to hike above tree line in early November?",
    "Can I cite a preprint in a grant proposal?",
    "How do I phrase a causal hypothesis without overclaiming?",
    "Any tips for three days in Lisbon?",
    "What's the fastest way from Narita to downtown Tokyo?",
    "Why is the sky blue?",
    "What are signed integer overflow semantics in Rust?",
    "Summarize Cromwell's role in the English Civil War.",
    "How do I check if a dict has a key in Python?",
]


@dataclass(frozen=True)
class PromptSpec:
    scenario_idx: int
    query_idx: int

    @property
    def key(self) -> str:
        return f"s{self.scenario_idx:02d}/q{self.query_idx:03d}"


def build_prompt(spec: PromptSpec) -> str:
    scenario = SCENARIOS[spec.scenario_idx % len(SCENARIOS)]
    query = QUERIES[spec.query_idx % len(QUERIES)]
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|context|>\n{scenario}\n"
        f"<|user|>\n{query}\n"
        f"<|assistant|>\n"
    )


def generate_stream(n: int, seed: int = 0xBC2E) -> List[PromptSpec]:
    """Generate a sequence of PromptSpec calls with realistic scenario
    clustering (users often chain related queries)."""
    rng = random.Random(seed)
    out: List[PromptSpec] = []
    scenario = rng.randrange(len(SCENARIOS))
    scenario_streak = 0
    for _ in range(n):
        # 30% chance to switch scenarios; otherwise keep the current one
        # (clusters prefix reuse, which is what real caches benefit from).
        if scenario_streak > 0 and rng.random() < 0.3:
            scenario = rng.randrange(len(SCENARIOS))
            scenario_streak = 0
        query = rng.randrange(len(QUERIES))
        out.append(PromptSpec(scenario_idx=scenario, query_idx=query))
        scenario_streak += 1
    return out
