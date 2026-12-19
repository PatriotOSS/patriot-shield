"""Backwards-compatible facade re-exporting Patriot Shield's modular static artifact parsers.

Individual format parsers live in:
- ``patriot_shield.pickle_vm`` (Pickle, PyTorch, NumPy)
- ``patriot_shield.safetensors_parser`` (SafeTensors)
- ``patriot_shield.archive_parsers`` (ZIP, TAR, Keras, ONNX)
- ``patriot_shield.config_parsers`` (Modelfile, HF configs, MCP, shard indexes, requirements.txt)
"""

from __future__ import annotations

from .archive_parsers import (
    BIN_EXTS,
    MAX_ZIP_UNCOMPRESSED_BYTES,
    SCRIPT_EXTS,
    _json_has_keras_lambda,
    _raw_text_has_keras_lambda,
    scan_keras_file,
    scan_onnx_file,
    scan_tar_archive,
    scan_zip_archive,
)
from .config_parsers import (
    extract_tokenizer_chat_templates,
    scan_adapter_config_json,
    scan_chat_template_json,
    scan_hf_config_json,
    scan_index_json,
    scan_mcp_json,
    scan_modelfile_text,
    scan_requirements_txt,
    scan_tokenizer_config_json,
)
from .pickle_vm import (
    DANGEROUS_PICKLE_CALLABLES,
    DANGEROUS_PICKLE_MODULES,
    MAX_PICKLE_NESTING,
    MAX_PICKLE_OPS,
    MAX_PICKLE_SCAN_BYTES,
    MAX_PICKLE_STACK,
    MAX_ZIP_ENTRIES,
    ML_LIBRARY_ROOTS,
    NESTED_PAYLOAD_LOADERS,
    SAFE_PICKLE_ALLOWLIST_PREFIXES,
    SAFE_PICKLE_GLOBALS,
    SNIFF_SAMPLE_BYTES,
    _is_allowlisted_pickle_global,
    _is_pickle_start,
    _is_raw_tensor_storage,
    _parses_as_pickle,
    _scan_npy_stream,
    _trace_pickles,
    looks_like_pickle_magic,
    scan_npy_file,
    scan_pickle_bytes,
    scan_pickle_file,
)
from .safetensors_parser import (
    MAX_SAFETENSORS_HEADER,
    SAFETENSORS_DTYPE_BITS,
    _scan_region,
    scan_safetensors_file,
    sniff_safetensors_file,
    sniff_safetensors_stream,
)

__all__ = [
    "BIN_EXTS",
    "DANGEROUS_PICKLE_CALLABLES",
    "DANGEROUS_PICKLE_MODULES",
    "MAX_PICKLE_NESTING",
    "MAX_PICKLE_OPS",
    "MAX_PICKLE_SCAN_BYTES",
    "MAX_PICKLE_STACK",
    "MAX_SAFETENSORS_HEADER",
    "MAX_ZIP_ENTRIES",
    "MAX_ZIP_UNCOMPRESSED_BYTES",
    "ML_LIBRARY_ROOTS",
    "NESTED_PAYLOAD_LOADERS",
    "SAFE_PICKLE_ALLOWLIST_PREFIXES",
    "SAFE_PICKLE_GLOBALS",
    "SAFETENSORS_DTYPE_BITS",
    "SCRIPT_EXTS",
    "SNIFF_SAMPLE_BYTES",
    "_is_allowlisted_pickle_global",
    "_is_pickle_start",
    "_is_raw_tensor_storage",
    "_json_has_keras_lambda",
    "_parses_as_pickle",
    "_raw_text_has_keras_lambda",
    "_scan_npy_stream",
    "_scan_region",
    "_trace_pickles",
    "extract_tokenizer_chat_templates",
    "looks_like_pickle_magic",
    "scan_adapter_config_json",
    "scan_chat_template_json",
    "scan_hf_config_json",
    "scan_index_json",
    "scan_keras_file",
    "scan_mcp_json",
    "scan_modelfile_text",
    "scan_npy_file",
    "scan_onnx_file",
    "scan_pickle_bytes",
    "scan_pickle_file",
    "scan_requirements_txt",
    "scan_safetensors_file",
    "scan_tar_archive",
    "sniff_safetensors_file",
    "sniff_safetensors_stream",
    "scan_tokenizer_config_json",
    "scan_zip_archive",
]
