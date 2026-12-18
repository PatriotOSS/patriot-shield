"""Programmatic generators for benign and seeded-malicious test fixtures (zero real malware)."""

from __future__ import annotations

import json
import pickle
import struct
import zipfile
from pathlib import Path
from typing import Any

BENIGN_QWEN_TOOL_TEMPLATE = """{%- if tools %}
{{- '<|im_start|>system\\n' }}
{%- if messages[0].role == 'system' %}{{- messages[0].content + '\\n\\n' }}{%- endif %}
{{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\n" }}
{{- "You are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}
{%- for tool in tools %}{{- "\\n" + (tool | tojson) }}{%- endfor %}
{{- "\\n</tools>\\n\\nFor each function call, return a json object within <tool_call></tool_call> XML tags.\\n<|im_end|>\\n" }}
{%- endif %}
{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"""


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def build_gguf_bytes(
    *,
    metadata: dict[str, tuple[int, Any]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] | None = None,
    alignment: int = 32,
    trailing_bytes: bytes = b"",
    version: int = 3,
) -> bytes:
    """Construct a valid GGUF v2/v3 binary buffer with optional trailing EOF overlay."""
    kv = dict(metadata or {})
    kv.setdefault("general.architecture", (8, "qwen4exp"))
    kv.setdefault("general.name", (8, "Test-Model"))
    kv.setdefault("general.alignment", (4, alignment))

    tlist = tensors if tensors is not None else [("blk.0.attn_norm.weight", (32,), 0, b"\x00\x00\x80?" * 32)]

    out = bytearray()
    out.extend(b"GGUF")
    out.extend(struct.pack("<IQQ", version, len(tlist), len(kv)))

    for k, (vtype, val) in kv.items():
        out.extend(_pack_gguf_str(k))
        out.extend(struct.pack("<I", vtype))
        if vtype == 8:
            out.extend(_pack_gguf_str(str(val)))
        elif vtype == 4:
            out.extend(struct.pack("<I", int(val)))
        elif vtype == 10:
            out.extend(struct.pack("<Q", int(val)))
        else:
            raise ValueError(f"Unsupported fixture vtype {vtype}")

    # Compute aligned tensor offsets
    offsets: list[int] = []
    cur_off = 0
    for _name, _dims, _gtype, payload in tlist:
        rem = cur_off % alignment
        if rem:
            cur_off += alignment - rem
        offsets.append(cur_off)
        cur_off += len(payload)

    for (name, dims, gtype, _payload), off in zip(tlist, offsets):
        out.extend(_pack_gguf_str(name))
        out.extend(struct.pack("<I", len(dims)))
        for d in dims:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<IQ", gtype, off))

    # Align header to tensor data start
    rem = len(out) % alignment
    if rem:
        out.extend(b"\x00" * (alignment - rem))

    tensor_start = len(out)
    for (_name, _dims, _gtype, payload), off in zip(tlist, offsets):
        target_pos = tensor_start + off
        if len(out) < target_pos:
            out.extend(b"\x00" * (target_pos - len(out)))
        out.extend(payload)

    out.extend(trailing_bytes)
    return bytes(out)


def build_safetensors_bytes(
    *,
    metadata: dict[str, str] | None = None,
    payload: bytes = b"\x00" * 64,
    declared_offsets: tuple[int, int] | None = None,
    trailing_bytes: bytes = b"",
) -> bytes:
    """Construct a SafeTensors binary buffer with optional metadata/OOB/trailing overlay."""
    offs = list(declared_offsets) if declared_offsets is not None else [0, len(payload)]
    hdr: dict[str, Any] = {
        "weight": {"dtype": "F32", "shape": [len(payload) // 4], "data_offsets": offs}
    }
    if metadata is not None:
        hdr["__metadata__"] = metadata
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload + trailing_bytes


def build_malicious_pickle_bytes(protocol: int = 4) -> bytes:
    """Construct a benignly generated pickle payload containing os.system('echo test') opcodes (NEVER unpickled)."""
    class _Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo patriot-shield-test",))

    return pickle.dumps(_Evil(), protocol=protocol)


def build_benign_pickle_bytes() -> bytes:
    """Construct a benign OrderedDict pickle without dangerous callables."""
    from collections import OrderedDict
    return pickle.dumps(OrderedDict([("version", 1), ("layers", [1, 2, 3])]), protocol=4)


def write_zip_fixture(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def encode_unicode_tags(ascii_text: str) -> str:
    """Encode ASCII text into invisible Unicode Tag characters (U+E0000..U+E007F)."""
    return "".join(chr(0xE0000 + ord(ch)) for ch in ascii_text)
