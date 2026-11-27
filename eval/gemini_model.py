"""Google AI Studio model factory used by the benchmark CLI."""

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI


def _create_model(model_name: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        max_retries=2,
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=10 / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )


def create_chat_model() -> ChatGoogleGenerativeAI:
    """Create Gemini 3.8 Flash without overriding its temperature."""
    return _create_model("gemini-3.8-flash")


def create_flash_lite_model() -> ChatGoogleGenerativeAI:
    """Create Gemini 3.5 Flash-Lite without overriding its temperature."""
    return _create_model("gemini-3.5-flash-lite")
