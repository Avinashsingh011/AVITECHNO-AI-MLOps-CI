"""Bounded, client-carried conversation context. No server session storage."""
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

MAX_TURNS = 4

class ChatTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=1000)
    answer: str = Field(max_length=1200)

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_TURNS)
    context_mode: Literal["auto", "new", "follow_up"] = "auto"

def looks_like_followup(question):
    q = question.strip().lower()
    return bool(re.search(r"^(?:what (?:next|about|else)|and\b|then\b|also\b|why\b|how (?:do|can|should) i (?:check|fix|verify|test|do) (?:it|that|this)\b|can you (?:explain|elaborate|show|give more)\b|please (?:explain|elaborate)\b|give (?:me )?(?:more|the next)\b|next step\b)",q) or
                re.search(r"\b(?:it|this|that) (?:again|still|mean|means|not work|doesn't work|fails)\b",q))

def chat(kb, request):
    history = request.history
    use_context = bool(history) and (
        request.context_mode=="follow_up" or
        (request.context_mode=="auto" and looks_like_followup(request.question)))
    if use_context:
        anchor = next((t.question for t in reversed(history) if not looks_like_followup(t.question)),history[-1].question)
        query = anchor + "\nFollow-up: " + request.question
        sources = kb.retrieve(query)
        result = kb.answer_from_sources(request.question, sources, history=[t.model_dump() for t in history])
    else:
        result = kb.ask(request.question)
    return {**result, "context_used":use_context, "history_turns_used":len(history) if use_context else 0}
