"""Deterministic, zero-dependency adversarial fuzz suite for Patriot Shield's untrusted-input parsers.

Mutates valid GGUF, SafeTensors, Pickle, ZIP, TAR, Jinja2, and Python AST seeds with bit-flips,
truncations, spliced extreme integers, and random blobs. Every parser must fail closed (or return
clean findings) with zero uncaught exceptions and strict per-input wall-clock bounds.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import random
import struct
import tarfile
import tempfile
import time
import unittest
import zipfile

from patriot_shield.artifact_parsers import (
    scan_keras_file,
    scan_onnx_file,
    scan_pickle_bytes,
    scan_safetensors_file,
    scan_tar_archive,
    scan_zip_archive,
)
from patriot_shield.ast_analyzer import scan_python_ast
from patriot_shield.gguf_parser import GGUFParseError, parse_gguf_stream, scan_local_gguf
from patriot_shield.jinja_analyzer import scan_jinja_template_structural
from tests.fixtures import BENIGN_QWEN_TOOL_TEMPLATE, build_gguf_bytes

SEED = 20260602


def _mutate_bytes(rng: random.Random, seed_data: bytes) -> bytes:
    mode = rng.randrange(5)
    if mode == 0:
        return rng.randbytes(rng.randint(0, 512))
    buf = bytearray(seed_data)
    if not buf:
        return bytes(buf)
    if mode == 1:
        # Random bit flips
        for _ in range(rng.randint(1, 16)):
            idx = rng.randrange(len(buf))
            buf[idx] ^= 1 << rng.randrange(8)
    elif mode == 2:
        # Truncation
        buf = buf[: rng.randrange(len(buf))]
    elif mode == 3:
        # Splice extreme uint64/uint32 boundary values
        extreme = rng.choice([
            b"\xff" * 8,
            b"\x00" * 8,
            struct.pack("<Q", (1 << 63) - 1),
            struct.pack("<I", 0xFFFFFFFF),
            b"../" * 10,
            b"\x80\x04",
        ])
        pos = rng.randrange(len(buf))
        buf[pos : pos + len(extreme)] = extreme
    else:
        # Insert/delete chunk
        pos = rng.randrange(len(buf))
        if rng.random() < 0.5:
            buf[pos:pos] = rng.randbytes(rng.randint(1, 64))
        else:
            del buf[pos : pos + rng.randint(1, min(64, len(buf) - pos))]
    return bytes(buf)


def _valid_safetensors() -> bytes:
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    return struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8


def _valid_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("data.pkl", b"\x80\x04}q\x00.")
        zf.writestr("config.json", '{"class_name": "Dense"}')
    return buf.getvalue()


def _valid_tar() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = b"print('ok')\n"
        info = tarfile.TarInfo("helper.py")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class TestDeterministicParserFuzz(unittest.TestCase):
    def test_fuzz_gguf_parser(self) -> None:
        rng = random.Random(SEED)
        seed = build_gguf_bytes(metadata={"tokenizer.chat_template": (8, "{{ messages }}")})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fuzz.gguf"
            for i in range(80):
                blob = _mutate_bytes(rng, seed)
                t0 = time.monotonic()
                try:
                    parse_gguf_stream(io.BytesIO(blob), actual_size=len(blob))
                except GGUFParseError:
                    pass
                p.write_bytes(blob)
                scan_local_gguf(p)
                self.assertLess(time.monotonic() - t0, 3.0, f"GGUF fuzz iteration {i} too slow")

    def test_fuzz_safetensors_and_pickle_parsers(self) -> None:
        rng = random.Random(SEED + 1)
        st_seed = _valid_safetensors()
        pkl_seed = b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00}\x94\x8c\x01a\x94K\x01s."
        for i in range(80):
            st_blob = _mutate_bytes(rng, st_seed)
            t0 = time.monotonic()
            scan_safetensors_file(Path("fuzz.safetensors"), fileobj=io.BytesIO(st_blob), size=len(st_blob), name="fuzz.safetensors")
            self.assertLess(time.monotonic() - t0, 3.0, f"SafeTensors fuzz iteration {i} too slow")

            pkl_blob = _mutate_bytes(rng, pkl_seed)
            t1 = time.monotonic()
            scan_pickle_bytes(pkl_blob, "fuzz.pkl", total_size=len(pkl_blob))
            self.assertLess(time.monotonic() - t1, 3.0, f"Pickle fuzz iteration {i} too slow")

    def test_fuzz_zip_tar_keras_onnx_parsers(self) -> None:
        rng = random.Random(SEED + 2)
        z_seed = _valid_zip()
        t_seed = _valid_tar()
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "fuzz.zip"
            kp = Path(td) / "fuzz.keras"
            tp = Path(td) / "fuzz.tar.gz"
            op = Path(td) / "fuzz.onnx"
            for i in range(50):
                t0 = time.monotonic()
                z_blob = _mutate_bytes(rng, z_seed)
                zp.write_bytes(z_blob)
                scan_zip_archive(zp)
                kp.write_bytes(z_blob)
                scan_keras_file(kp)

                t_blob = _mutate_bytes(rng, t_seed)
                tp.write_bytes(t_blob)
                scan_tar_archive(tp)

                op.write_bytes(_mutate_bytes(rng, b"\x08\x07location../../etc/passwd"))
                scan_onnx_file(op)
                self.assertLess(time.monotonic() - t0, 3.0, f"Archive/Keras/ONNX fuzz iteration {i} too slow")

    def test_fuzz_jinja_and_python_ast_analyzers(self) -> None:
        rng = random.Random(SEED + 3)
        j_seed = BENIGN_QWEN_TOOL_TEMPLATE.encode("utf-8")
        py_seed = b"import os\ndef f(x):\n    return getattr(x, 'a' + 'b')\n"
        for i in range(80):
            t0 = time.monotonic()
            j_txt = _mutate_bytes(rng, j_seed).decode("utf-8", errors="replace")
            scan_jinja_template_structural(j_txt, "fuzz.jinja")

            py_txt = _mutate_bytes(rng, py_seed).decode("utf-8", errors="replace")
            scan_python_ast(py_txt, "fuzz.py")
            self.assertLess(time.monotonic() - t0, 3.0, f"Jinja/AST fuzz iteration {i} too slow")

    def test_malformed_inputs_fail_closed_with_expected_findings(self) -> None:
        """Verify malformed inputs do not silently return clean [] across binary parsers."""
        with tempfile.TemporaryDirectory() as td:
            bad_gguf = Path(td) / "corrupt.gguf"
            bad_gguf.write_bytes(b"GGUF\x03\x00\x00\x00\xff\xff")
            _, gfindings = scan_local_gguf(bad_gguf)
            self.assertIn("PS-GGUF-000", {f.rule_id for f in gfindings})

            _, st_findings = scan_safetensors_file(
                Path("corrupt.safetensors"), fileobj=io.BytesIO(b"\x99\x00\x00\x00\x00\x00\x00\x00{bad"), size=12, name="corrupt.safetensors"
            )
            self.assertTrue({f.rule_id for f in st_findings} & {"PS-ST-000", "PS-ST-001"})

            bad_zip = Path(td) / "corrupt.zip"
            bad_zip.write_bytes(b"PK\x03\x04corrupt_zip_payload")
            _, zfindings = scan_zip_archive(bad_zip)
            self.assertIn("PS-ZIP-000", {f.rule_id for f in zfindings})

            bad_tar = Path(td) / "corrupt.tar.gz"
            bad_tar.write_bytes(b"\x1f\x8b\x08\x00corrupt_tar_payload")
            _, tfindings = scan_tar_archive(bad_tar)
            self.assertIn("PS-TAR-000", {f.rule_id for f in tfindings})

            _, pfindings = scan_pickle_bytes(b"\x80\x04\xff\xff\xff", "corrupt.pkl", total_size=5)
            self.assertIn("PS-PKL-000", {f.rule_id for f in pfindings})


if __name__ == "__main__":
    unittest.main()
