from types import SimpleNamespace
from openai import OpenAI
from evaluation.apollo import run_apollo as runner

client = OpenAI()


def _completion_once(
    messages,
    model,
    tools=None,
    temperature=0.0,
    max_tokens=512
):
    inputs = []

    for msg in messages:
        role = msg["role"]

        if role == "tool":
            inputs.append({
                "type": "function_call_output",
                "call_id": msg["tool_call_id"],
                "output": msg["content"]
            })
        else:
            if msg.get("content"):
                inputs.append({
                    "role": role,
                    "content": msg["content"]
                })

            for call in msg.get("tool_calls") or []:
                inputs.append({
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"]
                })

    functions = [
        {
            "type": "function",
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "parameters": t["function"]["parameters"],
            "strict": False
        }
        for t in tools or []
    ]

    response = client.responses.create(
        model=model,
        input=inputs,
        tools=functions,
        reasoning={"effort": "medium"},
        parallel_tool_calls=False,
        max_output_tokens=4096,
        store=False
    )

    if response.status != "completed":
        raise RuntimeError(
            f"Incomplete response: {response.incomplete_details}"
        )

    calls = [
        {
            "id": item.call_id,
            "type": "function",
            "function": {
                "name": item.name,
                "arguments": item.arguments
            }
        }
        for item in response.output
        if item.type == "function_call"
    ]

    message = {
        "role": "assistant",
        "content": response.output_text or None,
        "tool_calls": calls or None
    }

    if not calls and not message["content"]:
        raise RuntimeError("Empty reader response")

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    model_dump=lambda: message
                )
            )
        ],
        usage=SimpleNamespace(
            completion_tokens=response.usage.output_tokens
        )
    )


def completion_func(*args, **kwargs):
    import time

    for attempt in range(1, 6):
        try:
            return _completion_once(*args, **kwargs)

        except RuntimeError as exc:
            if str(exc) != "Empty reader response":
                raise

            if attempt == 5:
                raise

            delay = attempt * 5

            print(
                f"Empty reader response. "
                f"Retry {attempt}/4 in {delay}s",
                flush=True
            )

            time.sleep(delay)


if __name__ == "__main__":
    runner.tc.completion_func = completion_func
    runner.main()

