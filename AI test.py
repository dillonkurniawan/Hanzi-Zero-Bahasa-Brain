import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from google import genai

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

def create_interaction(client, api_key, model, prompt):
    interactions = getattr(client, "interactions", None)
    create = getattr(interactions, "create", None)
    if callable(create):
        return create(model=model, input=prompt)

    request = Request(
        INTERACTIONS_URL,
        data=json.dumps({"model": model, "input": prompt}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Gemini Interactions API returned HTTP {error.code}: {details}"
        ) from error


def response_text(response):
    if isinstance(response, dict):
        steps = response.get("steps", [])
        return "\n".join(
            item.get("text", "")
            for step in steps
            if step.get("type") == "model_output"
            for item in step.get("content", [])
            if item.get("type") == "text" and item.get("text")
        ).strip()
    return str(getattr(response, "output_text", "") or "").strip()


def main():
    load_dotenv(dotenv_path=ENV_FILE, override=True)
    print("Checking Gemini...")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY NOT FOUND")
        raise SystemExit(1)

    print("✅ API key found")

    try:
        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

        print(f"Testing model: {model}")

        prompt = "Reply exactly: Confucius Gemini connected"
        try:
            response = create_interaction(
                client,
                api_key,
                model=model,
                prompt=prompt,
            )
            answer = response_text(response)
        except RuntimeError as error:
            if "HTTP 401" not in str(error):
                raise
            print(
                "Interactions API rejected API-key authentication; "
                "retrying with the Gemini generateContent API."
            )
            response = client.models.generate_content(
                model=model,
                contents=prompt,
            )
            answer = str(getattr(response, "text", None) or "").strip()

        if not answer:
            raise RuntimeError("Gemini returned no text output.")

        print("\n✅ GEMINI ONLINE")
        print("Model:", model)
        print("Response:")
        print(answer)

    except Exception as error:
        print("\n❌ GEMINI CONNECTION FAILED")
        print(type(error).__name__)
        print(error)


if __name__ == "__main__":
    main()