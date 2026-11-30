"""Read-only ownership and database access for registered input releases."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from .io import read_json
from .models import ValidationError

@contextmanager
def readonly(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        yield db
    finally:
        db.close()

def metadata(root, kind):
    result = read_json(Path(root) / "manifest.json")
    if result.get("format_version") != 1 or result.get("kind") != kind or result.get("status") != "ready":
        raise ValidationError("Incomplete or incompatible CCH artifact")
    return result
