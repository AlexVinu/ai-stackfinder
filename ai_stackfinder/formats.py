"""Small strict JSON reader shared by the pure-Python CLI and optional importers."""

import json


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError("Expected unique string field names")
        result[key] = value
    return result


def read_json(raw):
    def invalid(_):
        raise ValueError("Non-finite number")

    return json.loads(raw, object_pairs_hook=unique_fields, parse_constant=invalid)
