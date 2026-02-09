"""Binary weight format read by ``cpp/src/loader.cpp``.

Little-endian:
  magic "OFMS" | u32 format version | u32 tokenizer version | u32 n_tensors
  per tensor: u32 name_len | name | u32 ndim | u32 dims[ndim] | f32 data
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from ..config import StudentConfig
from ..data.schema import TOKEN_FIELDS
from ..data.tokenizer import TOKENIZER_VERSION
from ..models.student import StudentModel
from ..training.common import load_checkpoint

MAGIC = b"OFMS"
FORMAT_VERSION = 1


def student_tensors(model: StudentModel,
                    label_scale: float) -> dict[str, np.ndarray]:
    """Flatten the student into the names the C++ loader expects.

    PyTorch packs GRU weights as [reset; update; new] along dim 0.
    """
    def array(tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy().astype("<f4")

    out: dict[str, np.ndarray] = {}
    for name in TOKEN_FIELDS:
        out[f"embed.{name}"] = array(model.embed.tables[name].weight)
    out["gru.w_ih"] = array(model.gru.weight_ih_l0)
    out["gru.w_hh"] = array(model.gru.weight_hh_l0)
    out["gru.b_ih"] = array(model.gru.bias_ih_l0)
    out["gru.b_hh"] = array(model.gru.bias_hh_l0)
    out["head.w1"] = array(model.returns.fc1.weight)
    out["head.b1"] = array(model.returns.fc1.bias)
    out["head.w2"] = array(model.returns.fc2.weight)
    out["head.b2"] = array(model.returns.fc2.bias)
    out["label_scale"] = np.array([label_scale], dtype="<f4")
    return out


def write_tensors(path: str | Path, tensors: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<III", FORMAT_VERSION, TOKENIZER_VERSION,
                                 len(tensors)))
        for name, value in tensors.items():
            encoded = name.encode()
            handle.write(struct.pack("<I", len(encoded)) + encoded)
            handle.write(struct.pack("<I", value.ndim))
            handle.write(struct.pack(f"<{value.ndim}I", *value.shape))
            handle.write(np.ascontiguousarray(value, dtype="<f4").tobytes())


def read_tensors(path: str | Path) -> dict[str, np.ndarray]:
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError("not an OFMS file")
    version, _, count = struct.unpack_from("<III", data, 4)
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported format version {version}")
    offset = 16
    out = {}
    for _ in range(count):
        (length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        name = data[offset:offset + length].decode()
        offset += length
        (ndim,) = struct.unpack_from("<I", data, offset)
        offset += 4
        shape = struct.unpack_from(f"<{ndim}I", data, offset)
        offset += 4 * ndim
        size = int(np.prod(shape))
        out[name] = np.frombuffer(data, "<f4", size, offset).reshape(shape)
        offset += 4 * size
    return out


def export_student(checkpoint: str | Path, cfg: StudentConfig,
                   out_path: str | Path) -> Path:
    model = StudentModel(cfg)
    payload = load_checkpoint(checkpoint, model)
    write_tensors(out_path, student_tensors(model, float(payload["label_scale"])))
    return Path(out_path)
