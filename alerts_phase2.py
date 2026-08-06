import time
from typing import Any, Dict, List


def make_notification(title: str, message: str, kind: str = "info") -> Dict[str, Any]:
    return {"title": title, "message": message, "time": time.time(), "kind": kind}


def newest_first(items: List[Dict[str, Any]]):
    return sorted(items, key=lambda x: x.get("time", 0), reverse=True)

