import json
import numpy as np
import logging
import os
import time
import requests
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from ariadne.utils.utils import get_environment_variable
from openai import OpenAI
from typing import List, Optional, Dict, Any, Tuple
from dotenv import load_dotenv

load_dotenv()

_PRICING_TABLE = {
    # OpenAI / Azure Standard Global
    "gpt-6.1-sol": {"input": 2.00, "output": 10.00},
    "global.anthropic.claude-sonnet-5": {"input": 2.00, "output": 10.00},
    "us.anthropic.claude-sonnet-5": {"input": 2.20, "output": 11.00},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "o3": {"input": 2.00, "output": 8.00},
    "o3-mini": {"input": 1.10, "output": 4.40},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "text-embedding-3-small": {"input": 0.02, "output": 0.00},
    "text-embedding-3-large": {"input": 0.13, "output": 0.00},
    # Local models (Free)
    "local": {"input": 0.00, "output": 0.00},
}

_TEMPERATURE_OK_MODELS = {"gpt-4o", "gpt-4", "gpt-35-turbo", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"}
_MAX_LLM_API_ATTEMPTS = 10

logger = logging.getLogger(__name__)
_DEFAULT_LLM_TIMEOUT_SECONDS = 600


def _llm_timeout_seconds() -> float:
    raw = os.getenv("LLM_TIMEOUT_SECONDS")
    if not raw:
        return _DEFAULT_LLM_TIMEOUT_SECONDS
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise ValueError("LLM_TIMEOUT_SECONDS must be a number.") from exc
    if timeout <= 0:
        raise ValueError("LLM_TIMEOUT_SECONDS must be greater than 0.")
    return timeout

logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpcore.connection").setLevel(logging.WARNING)
logging.getLogger("httpcore.http11").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


class _BedrockClient:
    """Minimal client for the J&J API-key-authenticated Bedrock gateway."""

    def __init__(self, model: str, api_key: str, base_url: str, anthropic_version: str):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("BEDROCK_BASE_URL must be a valid HTTP(S) URL.")
        if not model.strip():
            raise ValueError("LLM_MODEL must not be empty.")
        if not api_key.strip():
            raise ValueError("BEDROCK_API_KEY must not be empty.")
        if not anthropic_version.strip():
            raise ValueError("BEDROCK_ANTHROPIC_VERSION must not be empty.")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.anthropic_version = anthropic_version

    def create(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 32000,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        system_parts = [message["content"] for message in messages if message["role"] == "system"]
        turns = [message for message in messages if message["role"] != "system"]
        body: Dict[str, Any] = {
            "anthropic_version": self.anthropic_version,
            "max_tokens": max_tokens,
            "messages": turns,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if stop_sequences:
            body["stop_sequences"] = stop_sequences

        request = Request(
            f"{self.base_url}/model/{quote(self.model, safe='')}/invoke",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "content-type": "application/json",
                "accept": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=_llm_timeout_seconds()) as response:  # noqa: S310 - configured endpoint
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"J&J Bedrock gateway returned HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach J&J Bedrock gateway: {exc.reason}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("J&J Bedrock gateway returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("J&J Bedrock gateway returned a non-object JSON response.")
        return payload


class _GeminiClient:
    """Minimal client for Gemini on Vertex AI (generateContent) using a bearer token."""

    def __init__(self, model: str, api_key: str, base_url: str, project: str, location: str):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("GEMINI_BASE_URL must be a valid HTTP(S) URL.")
        if not model.strip():
            raise ValueError("LLM_MODEL must not be empty.")
        if not api_key.strip():
            raise ValueError("GEMINI_KEY must not be empty.")
        self.model = model
        self.api_key = api_key
        self.url = (
            f"{base_url.rstrip('/')}/projects/{quote(project, safe='')}/locations/{quote(location, safe='')}"
            f"/publishers/google/models/{quote(model, safe='')}:generateContent"
        )

    def create(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        force_json_object: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if json_schema is not None or force_json_object:
            body["generationConfig"] = {"responseMimeType": "application/json"}
            if json_schema is not None:
                body["generationConfig"]["responseJsonSchema"] = json_schema

        request = Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "content-type": "application/json",
                "accept": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=_llm_timeout_seconds()) as response:  # noqa: S310 - configured endpoint
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini Vertex returned HTTP {exc.code}: {detail or exc.reason}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach Gemini Vertex: {exc.reason}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Gemini Vertex returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Gemini Vertex returned a non-object JSON response.")
        return payload


class _AIClientFactory:

    @staticmethod
    def get_client(task_type: str = "llm") -> Tuple[Any, str, str]:
        """
        Args:
        task_type: 'llm' or 'embedding'

        Returns:
            client: Configured AI client
            model_name: Name of model
            provider_type: 'openai', 'azure', 'bedrock', 'gemini', or 'local'
        """
        provider = get_environment_variable("GENAI_PROVIDER").lower()
        api_key: Optional[str] = None

        if task_type == "embedding":
            model_name = get_environment_variable("EMBEDDING_MODEL")
            if provider not in {"lm-studio", "bedrock", "gemini"}:
                api_key = get_environment_variable("EMBEDDING_API_KEY")
        else:
            model_name = get_environment_variable("LLM_MODEL")
            if provider == "bedrock":
                api_key = get_environment_variable("BEDROCK_API_KEY")
            elif provider == "gemini":
                api_key = get_environment_variable("GEMINI_KEY")
            elif provider != "lm-studio":
                api_key = get_environment_variable("LLM_API_KEY")

        if provider == "gemini":
            if task_type == "embedding":
                raise ValueError("The Gemini provider supports LLM requests only, not embeddings.")
            client = _GeminiClient(
                model_name,
                api_key or "",
                get_environment_variable("GEMINI_BASE_URL"),
                get_environment_variable("GEMINI_PROJECT"),
                os.getenv("GEMINI_LOCATION", "us-east1"),
            )
            return client, model_name, "gemini"
        elif provider == "bedrock":
            if task_type == "embedding":
                raise ValueError("The Bedrock provider supports LLM requests only, not embeddings.")
            client = _BedrockClient(
                model_name,
                api_key or "",
                get_environment_variable("BEDROCK_BASE_URL"),
                os.getenv("BEDROCK_ANTHROPIC_VERSION", "bedrock-2023-05-31"),
            )
            return client, model_name, "bedrock"
        elif provider == "azure":
            if task_type == "embedding":
                endpoint = get_environment_variable("AZURE_EMBEDDING_ENDPOINT")
            else:
                endpoint = get_environment_variable("AZURE_LLM_ENDPOINT")

            # Suppress HTTPX debug logs
            logging.getLogger("httpx").setLevel(logging.WARNING)

            # Suppress urllib3 debug logs (if used internally)
            logging.getLogger("urllib3").setLevel(logging.WARNING)

            # Optional: suppress OpenAI client debug logs
            logging.getLogger("openai").setLevel(logging.WARNING)

            # Seems a bug, but must provide api key in both headers and api-key argument or we get an error:
            client = OpenAI(
                api_key=api_key,
                base_url=endpoint,
                default_query={"api-version": get_environment_variable("AZURE_OPENAI_API_VERSION")},
                default_headers={"api-key": api_key},
            )
            return client, model_name, "azure"

        elif provider == "lm-studio":
            endpoint = get_environment_variable("LM_STUDIO_ENDPOINT")
            client = OpenAI(base_url=endpoint, api_key="lm-studio")
            return client, model_name, "local"

        else:  # OpenAI Direct
            client = OpenAI(api_key=api_key)
            return client, model_name, "openai"


def _calculate_cost(model_name: str, input_tok: int, output_tok: int, provider_type: str) -> float:
    if provider_type == "local":
        return 0.0
    # Match longest keys first so specific models (e.g. o3-mini) win over generic prefixes (e.g. o3).
    keys = sorted(_PRICING_TABLE.keys(), key=len, reverse=True)
    price_key = next((k for k in keys if k in model_name), None)
    if not price_key:
        return 0.0
    prices = _PRICING_TABLE[price_key]
    return round(
        ((input_tok / 1e6) * prices["input"]) + ((output_tok / 1e6) * prices["output"]),
        6,
    )


def get_embedding_vectors(texts: List[str], verbose=False) -> Dict[str, Any]:
    """
    Generates embedding vectors for a list of texts using the embedding-specific config.

    Args:
        texts: List of texts to generate embeddings for.

    Returns:
        A dictionary containing:
            - "embeddings": A numpy array of embedding vectors.
            - "usage": A dictionary with token usage and cost details.
    """

    client, model, provider = _AIClientFactory.get_client(task_type="embedding")

    batch_size = 100
    batch_results = []
    total_tokens = 0
    for i in range(0, len(texts), batch_size):
        # if i != 9400:
        #     continue
        batch = texts[i : i + batch_size]
        if verbose:
            print(f"Getting embedding vectors for batch {i + 1} - {i + len(batch)} ({len(texts)} total)")
        response = client.embeddings.create(input=batch, model=model)
        data = sorted(response.data, key=lambda x: x.index)
        np_vectors = np.array([item.embedding for item in data])
        batch_results.append(np_vectors)
        usage = response.usage
        total_tokens = total_tokens + usage.prompt_tokens
    total_cost = _calculate_cost(model, total_tokens, 0, provider)

    return {
        "embeddings": np.concatenate(batch_results, axis=0),
        "usage": {
            "input_tokens": total_tokens,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_cost_usd": total_cost,
            "model_used": model,
        },
    }


def get_llm_response(
    prompt: str,
    system_prompt: Optional[str] = None,
    show_reasoning: bool = False,
    json_schema: Optional[Dict[str, Any]] = None,
    json_schema_name: str = "ariadne_response",
    force_json_object: bool = False,
) -> Dict[str, Any]:
    """
    Generates text response using the LLM-specific config.

    Args:
        prompt: The user prompt to send to the LLM.
        system_prompt: Optional system prompt to guide the LLM's behavior.
        show_reasoning: If False, strips any text before '</think>' from local reasoning models.
        json_schema: Optional JSON schema to request strict structured output.
        json_schema_name: Name attached to the schema for providers that require one.
        force_json_object: If True, requests a JSON object without strict schema.
    Returns:
        A dictionary containing:
            - "content": The generated text response from the LLM.
            - "parsed_json": Parsed JSON response when structured output was requested and valid.
            - "usage": A dictionary with token usage and cost details.
    """

    client, model, provider = _AIClientFactory.get_client(task_type="llm")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    structured_requested = json_schema is not None or force_json_object

    if provider == "gemini":
        attempts = 0
        while attempts < _MAX_LLM_API_ATTEMPTS:
            attempts += 1
            try:
                response = client.create(prompt, system_prompt, json_schema, force_json_object)
                break
            except Exception as exc:
                if attempts >= _MAX_LLM_API_ATTEMPTS:
                    raise
                logger.warning("LLM call failed (attempt %d/%d), retrying: %s", attempts, _MAX_LLM_API_ATTEMPTS, exc)
        candidates = response.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        content = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
        usage = response.get("usageMetadata", {})
        input_tokens = int(usage.get("promptTokenCount", 0) or 0)
        reasoning_tokens = int(usage.get("thoughtsTokenCount", 0) or 0)
        output_tokens = int(usage.get("candidatesTokenCount", 0) or 0) + reasoning_tokens
        parsed_json = None
        if structured_requested and content:
            try:
                parsed_json = json.loads(content)
            except json.JSONDecodeError:
                pass
        return {
            "content": content,
            "parsed_json": parsed_json,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
                "total_cost_usd": _calculate_cost(model, input_tokens, output_tokens, provider),
                "model_used": model,
            },
        }

    if provider == "bedrock":
        if json_schema is not None or force_json_object:
            prompt = (
                f"{prompt}\n\nRespond with only a valid JSON object, no markdown fences or other text, "
                f"matching this schema:\n"
                f"{json.dumps(json_schema or {'type': 'object'})}"
            )
        messages.append({"role": "user", "content": prompt})
        attempts = 0
        while attempts < _MAX_LLM_API_ATTEMPTS:
            attempts += 1
            try:
                response = client.create(messages=messages, max_tokens=32000)
                break
            except Exception as exc:
                if attempts >= _MAX_LLM_API_ATTEMPTS:
                    raise
                logger.warning("LLM call failed (attempt %d/%d), retrying: %s", attempts, _MAX_LLM_API_ATTEMPTS, exc)
        usage = response.get("usage", {})
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        response_content = response.get("content", [])
        if isinstance(response_content, str):
            content = response_content
        else:
            content = "\n".join(
                block.get("text", "")
                for block in response_content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        parsed_json = None
        if structured_requested and content:
            # Claude often wraps JSON in markdown fences or prose; extract the JSON object itself.
            start, end = content.find("{"), content.rfind("}")
            if start != -1 and end > start:
                candidate = content[start : end + 1]
                try:
                    parsed_json = json.loads(candidate)
                    content = candidate
                except json.JSONDecodeError:
                    pass
        return {
            "content": content,
            "parsed_json": parsed_json,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": 0,
                "total_cost_usd": _calculate_cost(model, input_tokens, output_tokens, provider),
                "model_used": model,
            },
        }

    messages.append({"role": "user", "content": prompt})
    create_kwargs: Dict[str, Any] = {"model": model, "messages": messages}
    if model in _TEMPERATURE_OK_MODELS:
        create_kwargs["temperature"] = 0.0
    if model == "gpt-6.1-sol":
        create_kwargs["reasoning_effort"] = "medium" # low, medium (default), high, xhigh, or max.
    if json_schema is not None:
        create_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": json_schema_name,
                "strict": True,
                "schema": json_schema,
            },
        }
    elif force_json_object:
        create_kwargs["response_format"] = {"type": "json_object"}

    attempts = 0
    while attempts < _MAX_LLM_API_ATTEMPTS:
        attempts += 1
        try:
            response = client.chat.completions.create(**create_kwargs)
        except Exception as e:
            msg = str(e).lower()
            if structured_requested and (
                "response_format" in msg
                or "json_schema" in msg
                or "unsupported" in msg
                or "not supported" in msg
                or "invalid_request" in msg
            ):
                fallback_kwargs = dict(create_kwargs)
                fallback_kwargs.pop("response_format", None)
                if attempts >= _MAX_LLM_API_ATTEMPTS:
                    raise
                attempts += 1
                try:
                    response = client.chat.completions.create(**fallback_kwargs)
                except Exception as fallback_exc:
                    if attempts >= _MAX_LLM_API_ATTEMPTS:
                        raise
                    logger.warning(
                        "LLM call failed (attempt %d/%d), retrying: %s", attempts, _MAX_LLM_API_ATTEMPTS, fallback_exc
                    )
                    continue
            elif any(k in msg for k in ("content filter", "content_filter", "filtered", "policy", "moderation")):
                import warnings

                warnings.warn("Content filter triggered; returning None as response content.")
                return {
                    "content": None,
                    "parsed_json": None,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "reasoning_tokens": 0,
                        "total_cost_usd": 0.0,
                        "model_used": model,
                    },
                }
            elif attempts >= _MAX_LLM_API_ATTEMPTS:
                raise
            else:
                logger.warning("LLM call failed (attempt %d/%d), retrying: %s", attempts, _MAX_LLM_API_ATTEMPTS, e)
                continue
        break

    usage = response.usage
    reasoning_tokens = 0
    if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
        reasoning_tokens = getattr(usage.completion_tokens_details, "reasoning_tokens", 0)

    total_cost = _calculate_cost(model, usage.prompt_tokens, usage.completion_tokens, provider)

    content = response.choices[0].message.content or ""
    if not show_reasoning and isinstance(content, str):
        content = content.split("</think>", 1)[-1]

    parsed_json = None
    if structured_requested and content:
        try:
            parsed_json = json.loads(content)
        except json.JSONDecodeError:
            parsed_json = None

    return {
        "content": content,
        "parsed_json": parsed_json,
        "usage": {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_cost_usd": total_cost,
            "model_used": model,
        },
    }


class DecisionModelApiError(RuntimeError):
    """Raised when a decision model call fails."""


_DECISION_MODEL_RETRY_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def get_decision_model_response(
    state: Dict[str, Any],
    questions: Dict[str, Any],
    timeout_seconds: float = 30,
    max_retries: int = 3,
    long_context: bool = False,
) -> Dict[str, Any]:
    """
    Sends a System One request to the decision model configured by DECISION_MODEL, DECISION_MODEL_ENDPOINT and
    DECISION_MODEL_API_KEY. Transient failures are retried with exponential backoff.

    Returns:
        The parsed JSON response.

    Raises:
        DecisionModelApiError: If the call fails or the response is not valid JSON.
    """
    endpoint = get_environment_variable("DECISION_MODEL_ENDPOINT")
    api_key = get_environment_variable("DECISION_MODEL_API_KEY")
    request_body = {"model": get_environment_variable("DECISION_MODEL"), "state": state, "questions": questions}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if long_context:
        headers["TypeSafe-Danger-Zone-Long-Context"] = "true"

    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        if attempt > 0:
            time.sleep(2 ** (attempt - 1))
        try:
            response = requests.post(endpoint, headers=headers, json=request_body, timeout=timeout_seconds)
        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = e
            continue
        if response.status_code in _DECISION_MODEL_RETRY_STATUS_CODES:
            last_error = DecisionModelApiError(f"HTTP {response.status_code}: {response.text[:500]}")
            continue
        if response.status_code != 200:
            raise DecisionModelApiError(f"HTTP {response.status_code}: {response.text[:500]}")
        try:
            return response.json()
        except ValueError as e:
            raise DecisionModelApiError(f"Response is not valid JSON: {e}") from e
    raise DecisionModelApiError(f"Decision model call failed after {max_retries + 1} attempts: {last_error}")


if __name__ == "__main__":
    texts = ["Acute Myocardial Infarction", "Liver Failure"]
    embeddings_result = get_embedding_vectors(texts)
    print("Embeddings Result:", embeddings_result)

    llm_result = get_llm_response("What is the capital of the Netherlands?", "You are a helpful assistant.")
    print("LLM Response:", llm_result)