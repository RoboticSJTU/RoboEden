"""Data-only local IPC codec: bounded JSON metadata plus lossless binary blocks.

No simulator imports, object deserialization, compression, or image conversion.
The private wire protocol requires matching host/client versions.
"""

from dataclasses import dataclass
import hashlib
import json
import struct

MAX_MESSAGE = 64 * 1024 * 1024
MAX_HEADER = 1024 * 1024
_MARKER = "__bridge_bytes__"


@dataclass(frozen=True)
class EncodedMessage:
    chunks: tuple

    def digest(self):
        digest = hashlib.sha256()
        for chunk in self.chunks:
            digest.update(chunk)
        return digest.hexdigest()


def encode_message(value):
    blocks = []

    def project(item):
        if isinstance(item, (bytes, memoryview)):
            index = len(blocks)
            blocks.append(item)
            return {_MARKER: index}
        if isinstance(item, dict):
            if _MARKER in item:
                raise ValueError("Reserved binary marker")
            return {key: project(item[key]) for key in sorted(item)}
        if isinstance(item, (list, tuple)):
            return [project(child) for child in item]
        return item

    projected = project(value)
    header = json.dumps(
        dict(version=1, value=projected, sizes=[len(b) for b in blocks]),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    size = 4 + len(header) + sum(map(len, blocks))
    if len(header) > MAX_HEADER or size > MAX_MESSAGE:
        raise ValueError("Bridge message exceeds size limit")
    return EncodedMessage((struct.pack("!I", len(header)), header, *blocks))


def send_message(connection, value):
    encoded = value if isinstance(value, EncodedMessage) else encode_message(value)
    size = sum(map(len, encoded.chunks))
    if size > MAX_MESSAGE:
        raise ValueError("Bridge message exceeds size limit")
    connection.sendall(struct.pack("!I", size))
    for chunk in encoded.chunks:
        connection.sendall(chunk)


def _read(connection, count):
    data = bytearray(count)
    view = memoryview(data)
    offset = 0
    while offset < count:
        received = connection.recv_into(view[offset:])
        if not received:
            raise ConnectionError("Bridge connection closed")
        offset += received
    return view.toreadonly()


def receive_message(connection):
    size = struct.unpack("!I", _read(connection, 4))[0]
    if size < 4 or size > MAX_MESSAGE:
        raise ValueError("Invalid bridge message size")
    data = _read(connection, size)
    header_size = struct.unpack("!I", data[:4])[0]
    if header_size > MAX_HEADER or header_size > size - 4:
        raise ValueError("Invalid bridge header size")

    def reject_constant(value):
        raise ValueError("Non-finite JSON number")

    header = json.loads(bytes(data[4 : 4 + header_size]), parse_constant=reject_constant)
    if (
        not isinstance(header, dict)
        or set(header) != {"version", "value", "sizes"}
        or type(header["version"]) is not int
        or header["version"] != 1
        or not isinstance(header["sizes"], list)
    ):
        raise ValueError("Invalid bridge header")
    sizes = header["sizes"]
    if any(type(n) is not int or n < 0 for n in sizes) or sum(sizes) != size - 4 - header_size:
        raise ValueError("Invalid binary block sizes")
    blocks = []
    offset = 4 + header_size
    for count in sizes:
        blocks.append(data[offset : offset + count])
        offset += count
    used = set()

    def restore(item):
        if isinstance(item, dict):
            if _MARKER in item:
                index = item[_MARKER]
                if (
                    set(item) != {_MARKER}
                    or type(index) is not int
                    or not 0 <= index < len(blocks)
                    or index in used
                ):
                    raise ValueError("Invalid binary block reference")
                used.add(index)
                return blocks[index]
            return {key: restore(child) for key, child in item.items()}
        if isinstance(item, list):
            return [restore(child) for child in item]
        return item

    value = restore(header["value"])
    if len(used) != len(blocks):
        raise ValueError("Unreferenced binary block")
    return value
