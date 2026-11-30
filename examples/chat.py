"""Chat with an LLM through deAPI's OpenAI-compatible API.

Same API key as the rest of the SDK. Every call below is small: a cheap model, reasoning
off and a low max_tokens.

Usage:
    export DEAPI_API_KEY="sk-dp-<id>-<secret>"
    python examples/chat.py
"""

from deapi_sdk import DeapiClient

MODEL = "seed-2.0-mini"

with DeapiClient() as client:
    # --- Chat models and their prices (USD per 1M tokens) ---
    for m in client.chat.models():
        print(
            f"{m.id:<28} in ${m.pricing.prompt_per_1m}/1M  out ${m.pricing.completion_per_1m}/1M  "
            f"context {m.context_length}  max output {m.max_completion_tokens}"
        )

    # --- One completion ---
    messages = [{"role": "user", "content": "Say hello in five words."}]
    completion = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        reasoning_effort="none",   # reasoning off (max_tokens also counts reasoning tokens)
        max_tokens=32,
    )
    print("\n" + (completion.text or ""))
    print(f"tokens: {completion.usage.total_tokens if completion.usage else '?'}, cost: ${completion.cost}")

    # Continue the conversation: append the assistant message as is (keeps reasoning_details).
    messages += [completion.choices[0].message, {"role": "user", "content": "Now in French."}]

    # --- Streaming, with the cost in the final usage chunk ---
    with client.chat.completions.create(
        model=MODEL,
        messages=messages,
        reasoning_effort="none",
        max_tokens=32,
        stream=True,   # the SDK asks for the final usage chunk (with the cost) by default
    ) as stream:
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
    print(f"\ncost: ${stream.cost}")
