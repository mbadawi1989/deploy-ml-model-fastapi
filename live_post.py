"""Send one POST request to the deployed API and print the result.

Usage:
    python live_post.py [BASE_URL]

BASE_URL defaults to the API_URL environment variable, then to the
Render URL below.
"""
import os
import sys

import requests

DEFAULT_URL = "https://census-income-api-nl73.onrender.com"

SAMPLE = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 60,
    "native-country": "United-States",
}


def main() -> None:
    base_url = (
        sys.argv[1] if len(sys.argv) > 1
        else os.environ.get("API_URL", DEFAULT_URL)
    )
    url = base_url.rstrip("/") + "/model"
    response = requests.post(url, json=SAMPLE, timeout=120)
    print(f"POST {url}")
    print(f"Status code: {response.status_code}")
    print(f"Inference result: {response.json()}")


if __name__ == "__main__":
    main()
