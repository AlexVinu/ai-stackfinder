"""Checksum uncompressed companion rows before using them in a benchmark."""

import gzip
import hashlib
import json


def rows(path, digest):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Companion dataset checksum mismatch")
    return [json.loads(row) for row in data.splitlines()]
