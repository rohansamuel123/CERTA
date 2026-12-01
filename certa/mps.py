"""Continuous whitespace-delimited MPS, including ranged rows and bounds."""

from collections import defaultdict
from math import isfinite


def parse_mps(content):
    section = name = objective = None
    direction = "min"
    rows, columns, rhs, ranges, bounds = {}, {}, {}, {}, {}
    vectors = {}
    ended = False
    for number, raw in enumerate(content.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        fields = line.split()
        tag = fields[0].upper()
        try:
            if tag == "NAME" and section is None:
                name, section = " ".join(fields[1:]), tag
                continue
            if len(fields) == 1 and tag in {"ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA", "OBJSENSE", "OBJNAME"}:
                section = tag
                if tag == "ENDATA":
                    ended = True
                    break
                continue
            if tag in {"OBJSENSE", "OBJNAME"} and len(fields) == 2:
                section, fields = tag, fields[1:]
            if section == "OBJSENSE":
                direction = {"MAX": "max", "MIN": "min"}[fields[0].upper()]
            elif section == "OBJNAME":
                objective = fields[0]
            elif section == "ROWS":
                kind, row = fields
                if row in rows or kind not in {"N", "E", "L", "G"}:
                    raise ValueError("Invalid or duplicate row")
                rows[row] = kind
            elif section in {"COLUMNS", "RHS", "RANGES"}:
                if any(field.strip("'").upper() == "MARKER" for field in fields):
                    raise ValueError("Integer marker is unsupported")
                key, *pairs = fields
                if not pairs or len(pairs) % 2:
                    raise ValueError("Expected row/value pairs")
                if section == "COLUMNS":
                    target = columns.setdefault(key, defaultdict(float))
                else:
                    if vectors.setdefault(section, key) != key:
                        raise ValueError("Multiple vectors in one section are unsupported")
                    target = rhs if section == "RHS" else ranges
                for row, value in zip(pairs[::2], pairs[1::2]):
                    if row not in rows:
                        raise ValueError("Unknown row " + row)
                    value = float(value.upper().replace("D", "E"))
                    if not isfinite(value):
                        raise ValueError("Non-finite coefficient")
                    target[row] = target.get(row, 0) + value
            elif section == "BOUNDS":
                kind, vector, col, *rest = fields
                if vectors.setdefault(section, vector) != vector or col not in columns:
                    raise ValueError("Multiple bound vectors or unknown column")
                lo, hi = bounds.get(col, (0.0, None))
                if len(rest) != int(kind in {"LO", "UP", "FX"}):
                    raise ValueError("Invalid bound value count")
                value = float(rest[0].upper().replace("D", "E")) if rest else None
                bounds[col] = {
                    "LO": (value, hi), "UP": (None if lo == 0 and col not in bounds and value is not None and value < 0 else lo, value),
                    "FX": (value, value), "FR": (None, None), "MI": (None, hi), "PL": (lo, None),
                }[kind]
            else:
                raise ValueError("Unexpected MPS record")
        except (ValueError, KeyError, IndexError) as exc:
            raise ValueError(f"MPS line {number}: {exc}") from exc
    if not ended or not columns:
        raise ValueError("MPS requires columns and ENDATA")
    objective = objective or next((row for row, kind in rows.items() if kind == "N"), None)
    if objective is not None and rows.get(objective) != "N":
        raise ValueError("Objective row must have type N")
    row_map, b, senses = {}, [], []
    for row, kind in rows.items():
        if kind == "N":
            continue
        value = rhs.get(row, 0)
        row_map[row] = [len(b)]
        if row not in ranges:
            b.append(value)
            senses.append({"E": "=", "L": "<=", "G": ">="}[kind])
            continue
        span = ranges[row]
        lo, hi = ((value - abs(span), value) if kind == "L" else
                  (value, value + abs(span)) if kind == "G" else sorted((value, value + span)))
        row_map[row].append(len(b) + 1)
        b.extend([lo, hi])
        senses.extend([">=", "<="])
    entries = [[i, j, value] for j, column in enumerate(columns.values())
               for row, value in column.items() for i in row_map.get(row, ())]
    return {"name": name or "MPS problem", "entries": entries, "b": b, "senses": senses,
            "c": [column.get(objective, 0) for column in columns.values()],
            "bounds": [bounds.get(col, (0, None)) for col in columns],
            "direction": direction, "offset": -rhs.get(objective, 0)}

