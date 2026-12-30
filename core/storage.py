"""Replace a JSON file only after its complete contents have reached disk."""
import json
import os
import tempfile
from pathlib import Path


def save_json(path, data):
    target = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=target.parent, encoding="utf-8", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(data, tmp, indent=2, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(temporary, target)
        finally:
            tmp.close()
            temporary.unlink(missing_ok=True)
