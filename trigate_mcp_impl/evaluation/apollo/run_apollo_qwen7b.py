import os

from openai import OpenAI
from evaluation.apollo import run_apollo as runner

base_url = os.environ.get(
    "QWEN_BASE_URL",
    "http://localhost:11434/v1"
)

api_key = os.environ.get(
    "QWEN_API_KEY",
    "ollama"
)

client = OpenAI(
    base_url=base_url,
    api_key=api_key,
    timeout=300.0,
    max_retries=2
)

# Configure both APOLLO API clients.
runner.llm.local_client = client
runner.llm.api_client = client

# Prevent runner.main() from replacing our client.
def qwen_client(*args, **kwargs):
    return client

runner.OpenAI = qwen_client

print("[Qwen] Endpoint:", client.base_url, flush=True)
print("[Qwen] Model:", os.environ.get("QWEN_MODEL"), flush=True)
print("[Qwen] Both APOLLO clients configured.", flush=True)

if __name__ == "__main__":
    runner.main()
