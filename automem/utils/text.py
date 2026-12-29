from __future__ import annotations

import logging
import re
from typing import Any, List, Optional

from automem.utils.llm import output_budget

logger = logging.getLogger(__name__)

# Common stopwords to exclude from search tokens
SEARCH_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "using",
    "have",
    "will",
    "your",
    "about",
    "after",
    "before",
    "when",
    "then",
    "than",
    "also",
    "just",
    "very",
    "more",
    "less",
    "over",
    "under",
}

# Entity-level stopwords and blocklist for extraction filtering
ENTITY_STOPWORDS = {
    "you",
    "your",
    "yours",
    "whatever",
    "today",
    "tomorrow",
    "project",
    "projects",
    "office",
    "session",
    "meeting",
}

# Common error codes and technical strings to exclude from entity extraction
ENTITY_BLOCKLIST = {
    # HTTP errors
    "bad request",
    "not found",
    "unauthorized",
    "forbidden",
    "internal server error",
    "service unavailable",
    "gateway timeout",
    # Network errors
    "econnreset",
    "econnrefused",
    "etimedout",
    "enotfound",
    "enetunreach",
    "ehostunreach",
    "epipe",
    "eaddrinuse",
    # Common error patterns
    "error",
    "warning",
    "exception",
    "failed",
    "failure",
}


def _extract_keywords(text: str) -> List[str]:
    """Convert a raw query string into normalized keyword tokens."""
    if not text:
        return []

    words = re.findall(r"[\w\-]+", text.lower())
    keywords: List[str] = []
    seen: set[str] = set()

    for word in words:
        cleaned = word.strip("-_")
        # Two characters is already a word in scripts such as Chinese.
        if len(cleaned) < (3 if cleaned.isascii() else 2):
            continue
        if cleaned in SEARCH_STOPWORDS:
            continue
        if cleaned in seen:
            continue
        seen.add(cleaned)
        keywords.append(cleaned)

    return keywords


# Summarization system prompt for auto-condensing oversized memories
SUMMARIZE_SYSTEM_PROMPT = """You are a memory summarization assistant. Your task is to condense a memory into a brief, information-dense summary.

Rules:
1. Preserve the key decision, insight, pattern, or context
2. Keep critical details: what happened, why it matters, the outcome
3. Remove filler words, redundant phrasing, and unnecessary detail
4. Maintain any specific names, files, or technical terms mentioned
5. Output ONLY the summary text, no JSON or formatting

Target length: Under {target_length} characters.

Format: "Brief title. Key context. Impact/outcome."
"""


def summarize_content(
    content: str,
    openai_client: Any,
    model: str,
    target_length: int = 300,
    circuit: Any = None,
) -> Optional[str]:
    """Summarize content using an LLM to fit within target length.

    Args:
        content: The original content to summarize
        openai_client: An initialized OpenAI client instance
        model: The model to use for summarization (e.g., gpt-4o-mini)
        target_length: Target character length for the summary (default 300)

    Returns:
        Summarized content string, or None if summarization fails
    """
    if openai_client is None:
        logger.warning("Cannot summarize: OpenAI client not available")
        return None
    if not content or len(content) <= target_length:
        return content
    was_probe = False
    if circuit is not None:
        allowed, was_probe = circuit.begin_request()
        if not allowed:
            logger.info("Skipping summarization while enrichment circuit is open")
            return None

    try:
        system_prompt = SUMMARIZE_SYSTEM_PROMPT.format(target_length=target_length)

        # Names, numbers and punctuation average fewer than 4 chars/token, so allow for 3.
        # A tighter limit cuts summaries off mid-sentence. Cap at 150 unless overridden.
        token_limit = output_budget(
            "MEMORY_SUMMARY_MAX_TOKENS", min(150, max(1, target_length // 3))
        )

        # Build model-specific params:
        # gpt-6-luna defaults to medium reasoning effort, which can consume small token budgets;
        # setting reasoning_effort="none" disables reasoning tokens and allows temperature.
        # Other reasoning models (o-series, gpt-5, other gpt-6) omit temperature.
        extra_params: dict = {}
        if model.startswith("gpt-6-luna"):
            extra_params["max_completion_tokens"] = token_limit
            extra_params["extra_body"] = {"reasoning_effort": "none"}
            extra_params["temperature"] = 0.3
        elif model.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")):
            extra_params["max_completion_tokens"] = token_limit
        else:
            extra_params["max_tokens"] = token_limit
            extra_params["temperature"] = 0.3

        response = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            **extra_params,
        )
        if circuit is not None:
            circuit.record_success(was_probe)

        choice = response.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            logger.warning(
                "Summary truncated at MEMORY_SUMMARY_MAX_TOKENS=%d, keeping original content",
                token_limit,
            )
            return None
        summary = (choice.message.content or "").strip()

        # Validate we actually got a shorter result
        if summary and len(summary) < len(content):
            logger.info(
                "Summarized memory content: %d -> %d chars (%.0f%% reduction)",
                len(content),
                len(summary),
                (1 - len(summary) / len(content)) * 100,
            )
            return summary

        logger.warning(
            "Summarization did not reduce content length (%d -> %d), returning original",
            len(content),
            len(summary) if summary else 0,
        )
        return None

    except Exception as exc:
        logger.exception("Memory summarization failed")
        if circuit is not None:
            circuit.record_failure(str(exc), was_probe)
        return None


def should_summarize_content(content: str, soft_limit: int, hard_limit: int) -> str:
    """Check if content should be summarized or rejected.

    Args:
        content: The content to check
        soft_limit: Character count above which summarization is triggered
        hard_limit: Character count above which content is rejected

    Returns:
        "ok" if content is fine as-is
        "summarize" if content should be summarized
        "reject" if content exceeds hard limit
    """
    if not content:
        return "ok"

    length = len(content)

    if length > hard_limit:
        return "reject"
    if length > soft_limit:
        return "summarize"
    return "ok"
