"""
Quick standalone check: is the Gemini API actually reachable and within
quota right now? Makes exactly ONE minimal request so you don't burn
through your daily quota just to find out it's still exhausted.

Usage:
    python check_gemini.py
    python check_gemini.py --model gemini-2.0-flash
"""
import os
import sys
import argparse
from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Smoke-test the Gemini API before running the full pipeline.")
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Model to test (default: gemini-2.5-flash). Try gemini-2.0-flash or "
             "gemini-2.5-flash-lite if the default is out of quota.",
    )
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("FAIL: GEMINI_API_KEY not found in environment / .env file.")
        sys.exit(1)

    print(f"Testing model '{args.model}' with a single minimal request...")

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError:
        print("FAIL: langchain-google-genai is not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    try:
        llm = ChatGoogleGenerativeAI(model=args.model, temperature=0, google_api_key=api_key)
        response = llm.invoke("Reply with exactly one word: OK")
    except Exception as e:
        error_str = str(e) or repr(e)
        print("FAIL: API call raised an exception.\n")
        print(error_str[:1500])
        print()
        if "RESOURCE_EXHAUSTED" in error_str or "429" in error_str:
            print("-> This is a quota/rate-limit error, not a code or auth problem.")
            print("   - Check usage at https://aistudio.google.com/apikey")
            print("   - RPD (daily) quotas reset at midnight Pacific Time")
            print("   - Try again with a different model, e.g.:")
            print(f"       python {os.path.basename(__file__)} --model gemini-2.0-flash")
        elif "401" in error_str or "UNAUTHENTICATED" in error_str or "API_KEY_INVALID" in error_str:
            print("-> This looks like an invalid or missing API key. Double-check GEMINI_API_KEY in your .env file.")
        sys.exit(1)

    print("SUCCESS: Gemini responded normally.")
    print(f"Response: {response.content!r}")
    print("\nYou're clear to run the full pipeline: python main.py")


if __name__ == "__main__":
    main()