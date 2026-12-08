"""Clean LLM wrapper supporting Google Gemini (default) and Groq fallback.

Loads API keys and provider settings from `.env` using `python-dotenv`, and
exposes a single `generate_text(prompt, temperature=0.1)` helper for all modules.
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

from backend.src.config import BASE_DIR, GEMINI_MODEL, GROQ_MODEL

GEMINI_FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")


def _call_gemini(prompt: str, temperature: float, api_key: str) -> str:
    """Call Google Gemini using the official `google-genai` SDK with transient fallback."""
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Please set it in your .env file."
        )

    candidate_models = [GEMINI_MODEL] + [
        m for m in GEMINI_FALLBACK_MODELS if m != GEMINI_MODEL
    ]
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=20000,
            retry_options=types.HttpRetryOptions(attempts=2),
        ),
    )
    last_error: Exception | None = None

    try:
        for model_name in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=temperature),
                )
                text = (response.text or "").strip()
                if not text:
                    raise RuntimeError("Gemini API returned an empty response.")
                return text
            except Exception as exc:
                last_error = exc
                msg = str(exc)
                is_transient = (
                    "503" in msg
                    or "504" in msg
                    or "UNAVAILABLE" in msg
                    or "DEADLINE_EXCEEDED" in msg
                    or "429" in msg
                    or "disconnected" in msg.lower()
                )
                if is_transient:
                    continue
                raise RuntimeError(f"Gemini API call failed: {exc}") from exc

        raise RuntimeError(f"Gemini API call failed: {last_error}") from last_error
    finally:
        client.close()


def _call_groq(prompt: str, temperature: float, api_key: str) -> str:
    """Call Groq chat completions API when LLM_PROVIDER='groq' is enabled."""
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Please set it in your .env file to use Groq."
        )

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Groq API returned an empty response.")
        return text
    except Exception as exc:
        raise RuntimeError(f"Groq API call failed: {exc}") from exc


def generate_text(prompt: str, temperature: float = 0.1) -> str:
    """Generate text from Gemini by default, or Groq if LLM_PROVIDER='groq' in .env.

    Args:
        prompt: The full instruction/question prompt sent to the LLM.
        temperature: Sampling temperature (low values keep regulatory answers factual).

    Returns:
        The model's generated text response.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt must not be empty.")

    # Reload .env so changes to API keys or LLM_PROVIDER take effect cleanly.
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if provider == "groq":
        return _call_groq(prompt, temperature, groq_key)
    if provider == "gemini":
        return _call_gemini(prompt, temperature, gemini_key)

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{provider}'. Set LLM_PROVIDER to 'gemini' or 'groq'."
    )
