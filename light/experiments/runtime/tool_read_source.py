"""Recover JSON-string source spans from Pocket Mai file tool responses."""

import json
import re


RANGE_HEADER = re.compile(r"File: .+, lines ([0-9]{1,9})-([0-9]{1,9}) of ([0-9]{1,9})")
MAX_READ_CHARS = 32768


def unnumbered(text):
    header, _, body = text.partition("\n")
    match = RANGE_HEADER.fullmatch(header)
    if not match:
        return None
    first, last, total = map(int, match.groups())
    lines = body.removesuffix("\n").split("\n")
    if not 1 <= first <= last <= total or len(lines) != last - first + 1:
        return None
    for index, line in enumerate(lines):
        number, space, value = line.partition(": ")
        if not space or number != str(first + index):
            return None
        lines[index] = value
    return "\n".join(lines)


def complete_file_header(function):
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (TypeError, ValueError):
        return None
    if not isinstance(arguments, dict) or set(arguments) != {"path"} or not isinstance(arguments["path"], str):
        return None
    name = arguments["path"].rsplit("/", 1)[-1]
    return f'<file name="{name}">\n' if name else None


def recent_ranges(messages, include_files=False):
    """Use complete range results and optionally whole text files returned by direct reads."""
    pending = {}
    results = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            pending.clear()
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    continue
                function = call.get("function")
                if isinstance(function, dict):
                    if function.get("name") == "files_read_range":
                        pending[call["id"]] = ""
                    elif include_files and function.get("name") == "files_read":
                        header = complete_file_header(function)
                        if header:
                            pending[call["id"]] = header
        elif role == "tool":
            identifier = message.get("tool_call_id")
            if isinstance(identifier, str) and identifier in pending:
                header = pending.pop(identifier)
                content = message.get("content")
                if isinstance(content, str) and len(content) <= MAX_READ_CHARS:
                    results.append((content, header))
        else:
            pending.clear()
    remaining = MAX_READ_CHARS
    selected = []
    for content, header in reversed(results):
        if len(content) <= remaining:
            if header:
                if not content.startswith(header) or not content.endswith("\n</file>"):
                    continue
                source = content[len(header):-len("\n</file>")]
            else:
                source = unnumbered(content)
            if source:
                selected.append(source)
                remaining -= len(content)
    return list(reversed(selected))


def encoded_ranges(messages, encode_text, boundary, include_files=False):
    ranges = recent_ranges(messages, include_files)
    ids = []
    for source in ranges:
        escaped = json.dumps(source, ensure_ascii=False)[1:-1]
        ids.extend(encode_text(escaped))
        # Separate reads even when they refer to adjacent regions of one file.
        ids.append(boundary)
    return ids, len(ranges)
