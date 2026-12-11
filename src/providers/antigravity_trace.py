"""Read the model and function declarations in a completed agy 1.5.x local trace."""

import json
from pathlib import Path
import sqlite3
import time
from contextlib import closing
from uuid import UUID


class TraceError(Exception):
    pass


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            break
        byte = data[offset]
        value |= (byte & 127) << shift
        offset += 1
        if byte < 128:
            return value, offset
    raise TraceError("Invalid varint in Antigravity generation metadata.")


def _fields(data, number):
    """Extract length-delimited protobuf fields, skipping unrelated payloads."""
    values = []
    offset = 0
    while offset < len(data):
        tag, offset = _varint(data, offset)
        field, wire = divmod(tag, 8)
        if not field or wire not in (0, 1, 2, 5):
            raise TraceError("Unsupported Antigravity generation metadata format.")
        if field == number and wire != 2:
            raise TraceError("Unexpected field type in Antigravity generation metadata.")
        if wire == 0:
            _, offset = _varint(data, offset)
            continue
        if wire == 2:
            size, offset = _varint(data, offset)
        else:
            size = 8 if wire == 1 else 4
        end = offset + size
        if end > len(data):
            raise TraceError("Incomplete Antigravity generation metadata.")
        if field == number:
            values.append(data[offset:end])
        offset = end
    return values


def _one(data, number):
    values = _fields(data, number)
    if len(values) != 1:
        raise TraceError("Missing or ambiguous field in Antigravity generation metadata.")
    return values[0]


def declared_tools(metadata, model, display_model):
    # In agy 1.5.18 the request is field 1. Its repeated field 8 holds the
    # actual function declarations, each with a name, description and schema.
    # Verify the independent model settings and schema shapes before trusting it.
    data = memoryview(metadata)
    request = _one(data, 1)
    if (_one(_one(data, 3), 28) != model.encode()
            or _one(request, 21) not in (model.encode(), display_model.encode())):
        raise TraceError("Antigravity's saved generation does not match the requested model and effort.")
    names = []
    for declaration in _fields(request, 8):
        try:
            name = bytes(_one(declaration, 1)).decode("utf-8")
            schema = json.loads(bytes(_one(declaration, 3)))
        except (UnicodeError, ValueError) as exc:
            raise TraceError("Unreadable function declaration in the Antigravity request.") from exc
        if (not name or not _one(declaration, 2) or not isinstance(schema, dict)
                or schema.get("type") != "object" or not isinstance(schema.get("properties"), dict)):
            raise TraceError("Unrecognized function declaration in the Antigravity request.")
        names.append(name)
    if not names or len(set(names)) != len(names):
        raise TraceError("Could not verify the function declarations in the Antigravity request.")
    unexpected = sorted(set(names) - {"send_message", "manage_task"})
    if unexpected:
        raise TraceError("Antigravity exposed unexpected tools to the model: " + ", ".join(unexpected))
    return names


def verified_tools(conversation_id, model, display_model):
    try:
        if str(UUID(conversation_id)) != conversation_id:
            raise ValueError()
    except (AttributeError, TypeError, ValueError) as exc:
        raise TraceError("Antigravity did not return a valid conversation ID.") from exc
    path = Path.home() / ".gemini" / "antigravity-cli" / "conversations" / (conversation_id + ".db")
    # The CLI may still be flushing its last record. Never create a missing DB
    # or read an immutable snapshot while a journal could contain newer data.
    for attempt in range(10):
        journals = [path.with_name(path.name + suffix) for suffix in ("-wal", "-journal")]
        pending = any(p.is_file() for p in journals)
        uri = path.as_uri() + ("?mode=ro" if pending else "?mode=ro&immutable=1")
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=0.2)) as db:
                db.execute("BEGIN")
                sessions = db.execute("SELECT cascade_id FROM trajectory_meta").fetchall()
                records = db.execute("SELECT idx, data FROM gen_metadata ORDER BY idx LIMIT 2").fetchall()
            if sessions and sessions != [(conversation_id,)]:
                raise TraceError("Antigravity's saved trajectory belongs to another session.")
            if len(records) > 1:
                raise TraceError("Antigravity made multiple model invocations during one benchmark turn.")
            if sessions and records and records[0][0] == 0 and records[0][1]:
                return declared_tools(records[0][1], model, display_model)
        except sqlite3.Error as exc:
            if attempt == 9:
                raise TraceError(f"Could not read Antigravity's local generation trace: {exc}") from exc
        if attempt != 9:
            time.sleep(0.1)
    raise TraceError("Antigravity did not save a verifiable model request for this turn.")
