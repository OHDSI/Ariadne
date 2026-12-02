import json
import numpy as np
import logging
from ariadne.utils.utils import get_environment_variable
from openai import OpenAI
from typing import List, Optional, Dict, Any, Tuple
from dotenv import load_dotenv

load_dotenv()

_PRICING_TABLE = {
    # OpenAI / Azure Standard Global
    "gpt-6.1-sol": {"input": 2.00, "output": 10.00},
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
_MAX_LLM_API_ATTEMPTS = 3

logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpcore.connection").setLevel(logging.WARNING)
logging.getLogger("httpcore.http11").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

class _AIClientFactory:

    @staticmethod
    def get_client(task_type: str = "llm") -> Tuple[Any, str, str]:
        """
        Args:
        task_type: 'llm' or 'embedding'

        Returns:
            client: Configured AI client
            model_name: Name of model
            provider_type: 'openai', 'azure', or 'local'
        """
        provider = get_environment_variable("GENAI_PROVIDER").lower()
        api_key: Optional[str] = None

        if task_type == "embedding":
            model_name = get_environment_variable("EMBEDDING_MODEL")
            if provider != "lm-studio":
                api_key = get_environment_variable("EMBEDDING_API_KEY")
        else:
            model_name = get_environment_variable("LLM_MODEL")
            if provider != "lm-studio":
                api_key = get_environment_variable("LLM_API_KEY")

        if provider == "azure":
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
    messages.append({"role": "user", "content": prompt})

    create_kwargs: Dict[str, Any] = {"model": model, "messages": messages}
    if model in _TEMPERATURE_OK_MODELS:
        create_kwargs["temperature"] = 0.0
    if model == "gpt-6.1-sol":
        create_kwargs["reasoning_effort"] = "medium" # low, medium (default), high, xhigh, or max.
    structured_requested = json_schema is not None or force_json_object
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
                except Exception:
                    if attempts >= _MAX_LLM_API_ATTEMPTS:
                        raise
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


if __name__ == "__main__":
    texts = ["Acute Myocardial Infarction", "Liver Failure"]
    embeddings_result = get_embedding_vectors(texts)
    print("Embeddings Result:", embeddings_result)

    llm_result = get_llm_response("What is the capital of the Netherlands?", "You are a helpful assistant.")
    print("LLM Response:", llm_result)