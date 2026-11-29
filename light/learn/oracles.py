"""Local answer keys used to check captured responses against independent evidence."""

import json
import re

from store import digest, encode


def request_key(request):
    """Match full request semantics while permitting buffered and streamed runs."""
    return digest({key: value for key, value in request.items()
                   if key not in ("model", "stream", "stream_options")})


def answer_matches(answer, case):
    if not isinstance(answer, str):
        return False
    if "expected_text" in case:
        return answer.strip() == case["expected_text"].strip()
    try:
        def unique_keys(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("Duplicate key in answer")
            return result

        return digest(json.loads(answer, object_pairs_hook=unique_keys)) == digest(case["expected_json"])
    except ValueError:
        return False


def validates(item, oracle):
    message = item["answer"]
    return (not message.get("tool_calls") and request_key(item["request"]) == oracle["request_sha256"]
            and answer_matches(message.get("content"), oracle))


def index_oracles(records):
    if not isinstance(records, list):
        raise ValueError("An oracle file must contain a JSON array")
    index = {}
    for row in records:
        if not isinstance(row, dict) or not all(isinstance(row.get(key), str) and row[key].strip()
                                                for key in ("request_sha256", "domain", "group", "evidence")):
            raise ValueError("Each oracle needs a request digest, domain, group, and evidence")
        if not re.fullmatch(r"[0-9a-f]{64}", row["request_sha256"]):
            raise ValueError("Expected a SHA-256 request digest")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", row["domain"]):
            raise ValueError("Invalid oracle domain")
        if ("expected_text" in row) == ("expected_json" in row):
            raise ValueError("Supply exactly one expected answer per oracle")
        if "expected_text" in row and (not isinstance(row["expected_text"], str) or not row["expected_text"].strip()):
            raise ValueError("The expected text must be nonempty")
        encode(row)
        key = row["request_sha256"]
        if key in index:
            raise ValueError(f"Duplicate oracle for request {key}")
        index[key] = dict(row, group=row["group"].strip().casefold(), evidence=row["evidence"].strip())
    return index


def load_oracles(path):
    with path.open(encoding="utf-8") as source:
        return index_oracles(json.load(source))
