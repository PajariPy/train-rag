"""The Gemini client every command uses: with a timeout and retries.

Without a timeout, one request that never returns blocks a whole evaluation run (25 Nov:
the field agent hung for minutes on question 9 of 125). The client gives up on a request
after `TIMEOUT_SECONDS` and retries timeouts, connection errors and the API's transient
status codes (429, 5xx), backing off between attempts.
"""

from google import genai
from google.genai import types

# Longest a single request may take; an agent turn with thinking takes well under a minute.
TIMEOUT_SECONDS = 120
# Attempts per request, the first included.
ATTEMPTS = 5


def gemini_client() -> genai.Client:
    """Build a Gemini client that times out and retries transient failures.

    Returns:
        The client; the API key comes from the environment, as with `gemini_client()`.
    """
    return genai.Client(
        http_options=types.HttpOptions(
            timeout=TIMEOUT_SECONDS * 1000,  # milliseconds
            retry_options=types.HttpRetryOptions(attempts=ATTEMPTS),
        )
    )
