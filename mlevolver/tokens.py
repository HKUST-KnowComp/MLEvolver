import hashlib
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import tiktoken

_CACHE_SIZE = 2048
SHRINK_MAX_STEPS = 256

_encoding_name = "o200k_base"
_overhead = 0
_encoding: Any = None
_cache: "OrderedDict[bytes, int]" = OrderedDict()


def configure(encoding: str, overhead: int) -> None:
    global _encoding_name, _overhead, _encoding
    loaded = tiktoken.get_encoding(encoding)
    _encoding_name = encoding
    _overhead = int(overhead)
    _encoding = loaded
    _cache.clear()


def _get_encoding() -> Any:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding(_encoding_name)
    return _encoding


def count_tokens(text: str | None) -> int:
    if not text:
        return 0
    key = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
    hit = _cache.get(key)
    if hit is not None:
        _cache.move_to_end(key)
        return hit
    n = len(_get_encoding().encode(text, disallowed_special=()))
    _cache[key] = n
    if len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return n


def cap_reasoning(text: str, max_tokens: int | None) -> str:
    """Keep both ends of long reasoning and count the omission marker in the cap."""
    if max_tokens is None or count_tokens(text) <= max_tokens:
        return text
    if max_tokens <= 0:
        return ""
    encoding = _get_encoding()
    ids = encoding.encode(text, disallowed_special=())
    marker = "\n[... reasoning omitted ...]\n"
    if count_tokens(marker) + 2 > max_tokens:
        marker = ""
    keep = max_tokens - count_tokens(marker)
    # A token boundary may split a UTF-8 character. Recheck after joining the pieces.
    while keep > 0:
        tail = keep // 2
        head_text = encoding.decode(ids[:keep - tail], errors="ignore")
        tail_text = encoding.decode(ids[len(ids) - tail:], errors="ignore")
        result = head_text + marker + tail_text
        excess = count_tokens(result) - max_tokens
        if excess <= 0:
            return result
        keep -= excess
    return marker


def prompt_overhead_tokens() -> int:
    return _overhead


def count_prompt_tokens(messages: list[Any]) -> int:
    total = 0
    for item in messages or ():
        content = item.get("content") if isinstance(item, dict) else item
        total += count_tokens(content if isinstance(content, str) else None)
    return total + _overhead


def prompt_token_cap(window: int) -> int:
    return int(int(window or 0) * 1.0)


def budget_from_assembled(context_budget: int, build: Callable[[str], str], also: tuple[str, ...] = ()) -> int:
    fixed = count_tokens(build("")) + sum(count_tokens(x) for x in also) + prompt_overhead_tokens()
    return max(0, prompt_token_cap(context_budget) - fixed)


def shrink_block_to_cap(
    context_budget: int,
    block: str,
    messages_for: Callable[[str], list[dict[str, str]]],
    rebuild: Callable[[int], str],
) -> tuple[str, list[dict[str, str]]]:
    cap = prompt_token_cap(context_budget)
    messages = messages_for(block)
    counted = count_prompt_tokens(messages)
    last_budget: int | None = None
    steps = 0
    while counted > cap:
        steps += 1
        if steps > SHRINK_MAX_STEPS:
            break
        step = max(1, counted - cap)
        base = count_tokens(block)
        if last_budget is not None:
            base = min(base, last_budget)
        target = max(0, base - step)
        rebuilt = rebuild(target)
        while rebuilt == block and target > 0:
            step *= 2
            target = max(0, base - step)
            rebuilt = rebuild(target)
        last_budget = target
        if rebuilt == block:
            break
        block = rebuilt
        messages = messages_for(block)
        counted = count_prompt_tokens(messages)
    return block, messages
