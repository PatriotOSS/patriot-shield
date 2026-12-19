"""Subprocess-isolated, hard-timeout, memory-capped adversarial fuzz runner for Patriot Shield.

Zero third-party dependencies. Runs mutated binary/text inputs inside isolated child Python
processes with hard wall-clock timeouts (and Linux RLIMIT_AS / RLIMIT_CPU caps where enforced
by the OS) so any hung or memory-exploding parser is forcibly terminated and reported with the
exact target, seed, and iteration index needed to reproduce it.

Usage:
    python scripts/fuzz_isolated.py --iterations 500 --timeout 60
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _apply_linux_limits(mem_mb: int, cpu_seconds: int) -> None:
    if not sys.platform.startswith("linux"):
        return
    try:
        import resource

        mem_bytes = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    except Exception:
        pass


def _mutate(rng: random.Random, seed: bytes) -> bytes:
    mode = rng.randrange(6)
    if mode == 0:
        return rng.randbytes(rng.randint(0, 2048))
    buf = bytearray(seed)
    if not buf:
        return bytes(buf)
    if mode == 1:
        for _ in range(rng.randint(1, 24)):
            idx = rng.randrange(len(buf))
            buf[idx] ^= 1 << rng.randrange(8)
    elif mode == 2:
        buf = buf[: rng.randrange(len(buf))]
    elif mode == 3:
        extreme = rng.choice([
            b"\xff" * 8,
            b"\x00" * 8,
            struct.pack("<Q", (1 << 63) - 1),
            struct.pack("<I", 0xFFFFFFFF),
            b"../" * 16,
            b"..\\" * 16,
            b"{{" * 256,
            b"{%" * 256,
            b"\x80\x04",
            b"PK\x03\x04",
        ])
        pos = rng.randrange(len(buf))
        buf[pos : pos + len(extreme)] = extreme
    elif mode == 4:
        pos = rng.randrange(len(buf))
        buf[pos:pos] = rng.randbytes(rng.randint(1, 128))
    else:
        lo = rng.randrange(len(buf))
        hi = min(len(buf), lo + rng.randint(1, 32))
        chunk = bytes(buf[lo:hi]) * rng.randint(2, 64)
        buf[lo:lo] = chunk[:4096]
    return bytes(buf)


def _check_input_time(target: str, seed_num: int, idx: int, started: float, per_input_limit: float) -> None:
    elapsed = time.monotonic() - started
    if elapsed > per_input_limit:
        raise TimeoutError(
            f"target={target} seed={seed_num} iter={idx} exceeded per-input cap ({elapsed:.2f}s > {per_input_limit:.2f}s)"
        )


def _run_worker(target: str, seed_num: int, iterations: int, mem_mb: int, cpu_seconds: int, per_input_limit: float) -> int:
    _apply_linux_limits(mem_mb, cpu_seconds)

    from patriot_shield.archive_parsers import scan_keras_file, scan_onnx_file, scan_tar_archive, scan_zip_archive
    from patriot_shield.ast_analyzer import scan_python_ast
    from patriot_shield.config_parsers import (
        scan_adapter_config_json,
        scan_hf_config_json,
        scan_index_json,
        scan_modelfile_text,
        scan_requirements_txt,
    )
    from patriot_shield.gguf_parser import GGUFParseError, parse_gguf_stream, scan_local_gguf
    from patriot_shield.jinja_analyzer import scan_jinja_template_structural
    from patriot_shield.pickle_vm import _scan_npy_stream, scan_pickle_bytes
    from patriot_shield.safetensors_parser import scan_safetensors_file
    from tests.fixtures import BENIGN_QWEN_TOOL_TEMPLATE, build_gguf_bytes

    rng = random.Random(seed_num)

    def _run_loop(fn):
        for i in range(iterations):
            t0 = time.monotonic()
            try:
                fn(i)
                _check_input_time(target, seed_num, i, t0, per_input_limit)
            except Exception as exc:
                print(
                    f"[CRASH] target={target} seed={seed_num} iter={i}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                return 1
        return 0

    if target == "gguf":
        seed = build_gguf_bytes(metadata={"tokenizer.chat_template": (8, "{{ messages }}")})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.gguf"

            def _one(_i: int) -> None:
                blob = _mutate(rng, seed)
                try:
                    parse_gguf_stream(io.BytesIO(blob), actual_size=len(blob))
                except GGUFParseError:
                    pass
                p.write_bytes(blob)
                scan_local_gguf(p)

            return _run_loop(_one)
    if target == "safetensors":
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        seed = struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8
        return _run_loop(
            lambda _i: scan_safetensors_file(
                Path("f.safetensors"), fileobj=io.BytesIO(b := _mutate(rng, seed)), size=len(b), name="f.safetensors"
            )
        )
    if target == "pickle":
        pkl_seed = b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00}\x94\x8c\x01a\x94K\x01s."
        npy_hdr = b"{'descr': '|O', 'fortran_order': False, 'shape': (1,), }"
        npy_seed = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(npy_hdr)) + npy_hdr + pkl_seed

        def _one(_i: int) -> None:
            pb = _mutate(rng, pkl_seed)
            scan_pickle_bytes(pb, "f.pkl", total_size=len(pb))
            nb = _mutate(rng, npy_seed)
            _scan_npy_stream(io.BytesIO(nb), "f.npy", len(nb))

        return _run_loop(_one)
    if target == "archives":
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("data.pkl", b"\x80\x04}q\x00.")
            zf.writestr("config.json", '{"class_name": "Dense"}')
        zseed = zbuf.getvalue()
        h5seed = b'\x89HDF\r\n\x1a\n{"class_name": "Dense"}'

        tbuf = io.BytesIO()
        with tarfile.open(fileobj=tbuf, mode="w:gz") as tf:
            data = b"print('ok')\n"
            info = tarfile.TarInfo("helper.py")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        tseed = tbuf.getvalue()
        oseed = b"\x0a\x08location\x12\x0a../../.env"

        with tempfile.TemporaryDirectory() as td:
            zp, kp, hp, tp, op = (
                Path(td) / "f.zip",
                Path(td) / "f.keras",
                Path(td) / "f.h5",
                Path(td) / "f.tar.gz",
                Path(td) / "f.onnx",
            )

            def _one(_i: int) -> None:
                zb = _mutate(rng, zseed)
                zp.write_bytes(zb)
                scan_zip_archive(zp)
                kp.write_bytes(zb)
                scan_keras_file(kp)
                hp.write_bytes(_mutate(rng, h5seed))
                scan_keras_file(hp)
                tp.write_bytes(_mutate(rng, tseed))
                scan_tar_archive(tp)
                op.write_bytes(_mutate(rng, oseed))
                scan_onnx_file(op)

            return _run_loop(_one)
    if target == "text":
        jseed = BENIGN_QWEN_TOOL_TEMPLATE.encode("utf-8")
        pseed = b"import os\ndef f(x):\n    return getattr(x, 'a' + 'b')\n"

        def _one(_i: int) -> None:
            scan_jinja_template_structural(_mutate(rng, jseed).decode("utf-8", errors="replace"), "f.jinja")
            scan_python_ast(_mutate(rng, pseed).decode("utf-8", errors="replace"), "f.py")

        return _run_loop(_one)
    if target == "configs":
        cseed = b'{"auto_map": {"AutoModel": "m.M"}, "weight_map": {"w": "a.safetensors"}, "base_model_name_or_path": "org/m"}'
        mseed = b"FROM ./model.gguf\nSYSTEM You are helpful.\n"
        rseed = b"torch==2.5.0\nnumpy>=1.26\n"

        def _one(_i: int) -> None:
            ctxt = _mutate(rng, cseed).decode("utf-8", errors="replace")
            scan_hf_config_json(ctxt, "config.json")
            scan_index_json(ctxt, "model.safetensors.index.json")
            scan_adapter_config_json(ctxt, "adapter_config.json")
            scan_modelfile_text(_mutate(rng, mseed).decode("utf-8", errors="replace"), "Modelfile")
            scan_requirements_txt(_mutate(rng, rseed).decode("utf-8", errors="replace"), "requirements.txt")

        return _run_loop(_one)
    raise ValueError(f"Unknown fuzz target: {target}")


TARGETS = ("gguf", "safetensors", "pickle", "archives", "text", "configs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Subprocess-isolated fuzz runner for Patriot Shield parsers.")
    parser.add_argument("--iterations", type=int, default=300, help="Mutations per target parser.")
    parser.add_argument("--seed", type=int, default=20260603, help="Base PRNG seed.")
    parser.add_argument("--timeout", type=int, default=60, help="Hard wall-clock timeout per target worker (seconds).")
    parser.add_argument("--per-input-limit", type=float, default=5.0, help="Max allowed seconds for a single mutated input.")
    parser.add_argument("--mem-mb", type=int, default=512, help="Linux RLIMIT_AS memory cap per worker (MiB).")
    parser.add_argument("--worker", choices=TARGETS, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        return _run_worker(args.worker, args.seed, args.iterations, args.mem_mb, args.timeout, args.per_input_limit)

    failures = 0
    for idx, target in enumerate(TARGETS):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            target,
            "--iterations",
            str(args.iterations),
            "--seed",
            str(args.seed + idx),
            "--timeout",
            str(args.timeout),
            "--per-input-limit",
            str(args.per_input_limit),
            "--mem-mb",
            str(args.mem_mb),
        ]
        try:
            proc = subprocess.run(cmd, timeout=args.timeout, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            print(f"[FAIL] fuzz worker `{target}` (seed={args.seed + idx}) timed out after {args.timeout}s", file=sys.stderr)
            failures += 1
            continue
        if proc.returncode != 0:
            print(f"[FAIL] fuzz worker `{target}` (seed={args.seed + idx}) exited {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
            failures += 1
        else:
            print(f"[OK]   fuzz worker `{target}` ({args.iterations} mutations, seed={args.seed + idx})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
