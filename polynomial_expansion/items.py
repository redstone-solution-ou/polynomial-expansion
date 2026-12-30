"""The item format.

An item is a dict with 5 keys:
- source: the name of the source, "polynomial_expansion".
- id: the id of the item in its source, "<set>/<level>/<seed>".
- prompt: the chat messages of the prompt, a list of {"role", "content"}.
- reference: the expanded polynomial, the value that the score compares the reply with.
- metadata: the other fields of the item. A held-out item has "held_out": True.
"""
ITEM_KEYS = ("source", "id", "prompt", "reference", "metadata")
HELD_OUT_SIZE = 50


def make_item(source: str, item_id: str, prompt: list[dict], reference, metadata: dict) -> dict:
    return {"source": source, "id": item_id, "prompt": prompt, "reference": reference, "metadata": metadata}


def user_prompt(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def mark_held_out(item: dict) -> dict:
    return {**item, "metadata": {**item["metadata"], "held_out": True}}


def is_held_out(item: dict) -> bool:
    return bool(item.get("metadata", {}).get("held_out"))
