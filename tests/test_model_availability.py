import sys
from pathlib import Path
import traceback

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import HUGGINGFACE_API_KEY
from src.utils.llm_client import get_llm_client

MODELS = [
    "zai-org/GLM-5.1-FP8",
    "meta-llama/Llama-3.1-8B-Instruct",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "deepseek-ai/DeepSeek-R1",
    "arcee-ai/Trinity-Large-Thinking",
]

def test_model(model_name: str):
    print("\n" + "=" * 60)
    print(f"Testing model: {model_name}")
    print("=" * 60)

    try:
        print("[1] Creating client...")
        client = get_llm_client(
            provider="huggingface",
            model_name=model_name,
            temperature=0.3,
            max_tokens=100
        )
        print("[OK] Client created")

        print("[2] Sending request...")
        response = client.generate("Hi, respond with one short sentence.")
        
        print("[SUCCESS] Response:")
        print(response)
        return True

    except Exception as e:
        print("[ERROR] Request failed!")
        print(str(e))
        return False


def main():
    results = {}

    for model in MODELS:
        results[model] = test_model(model)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    for k, v in results.items():
        status = "WORKS" if v else "FAILS"
        print(f"{k:40} -> {status}")


if __name__ == "__main__":
    main()
