#!/usr/bin/env python3
"""
ie_export.py - Export sequential neural networks to the .iemod binary format.

Supports converting weights from PyTorch or standard Python dictionaries/NumPy
into the zero-dependency, bit-exact IEMOD format consumable by InferenceEngine.
"""

import struct
import sys
import numpy as np


def fnv1a_32(data: bytes, hash_init: int = 2166136261) -> int:
    """Compute 32-bit FNV-1a checksum matching model.c."""
    h = hash_init
    for b in data:
        h = (h ^ b) & 0xFFFFFFFF
        h = (h * 16777619) & 0xFFFFFFFF
    return h


class IEMODWriter:
    def __init__(self, name: str = "exported_model"):
        self.name = name
        self.layers = []
        self.input_size = None
        self.output_size = None

    def add_matmul_layer(self, name: str, weights_fp32: np.ndarray, bias_fp32: np.ndarray = None, act_scale_in: float = None, act_scale_out: float = None):
        """
        Add a quantized dense layer.
        weights_fp32: 2D array [k, n]
        bias_fp32: optional 1D array [n]
        act_scale_in: optional calibrated input activation scale (defaults to 1.0/128.0)
        act_scale_out: optional calibrated output activation scale (defaults to 1.0/128.0)
        """
        assert weights_fp32.ndim == 2, "Weights must be 2D [k, n]"
        k, n = weights_fp32.shape

        if self.input_size is None:
            self.input_size = k
        self.output_size = n

        # Symmetric quantization for weights: scale = max(|min|, |max|) / 127.0
        max_abs = float(np.max(np.abs(weights_fp32)))
        w_scale = (max_abs / 127.0) if max_abs > 0 else 1.0
        w_i8 = np.clip(np.round(weights_fp32 / w_scale), -128, 127).astype(np.int8)

        # Standard activations scale default: 1.0 / 128.0 if not calibrated
        scale_in = float(act_scale_in) if act_scale_in is not None and act_scale_in > 0 else (1.0 / 128.0)
        scale_out = float(act_scale_out) if act_scale_out is not None and act_scale_out > 0 else (1.0 / 128.0)

        layer_dict = {
            "type": 0,  # LAYER_MATMUL
            "name": name,
            "m": 1,
            "n": n,
            "k": k,
            "qW": {"scale": w_scale, "zero_point": 0, "scheme": 0, "min": float(np.min(weights_fp32)), "max": float(np.max(weights_fp32))},
            "qB": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0.0, "max": 0.0},
            "qA_in": {"scale": scale_in, "zero_point": 0, "scheme": 0, "min": -128.0 * scale_in, "max": 127.0 * scale_in},
            "qA_out": {"scale": scale_out, "zero_point": 0, "scheme": 0, "min": -128.0 * scale_out, "max": 127.0 * scale_out},
            "weights": w_i8,
            "bias": bias_fp32.astype(np.float32) if bias_fp32 is not None else None
        }
        self.layers.append(layer_dict)

    def calibrate_scales_from_samples(self, layer_activations: list):
        """
        Calibrate activation scales using actual sample distributions:
        scale = max(|min_val|, |max_val|) / 127.0
        """
        for idx, act in enumerate(layer_activations):
            if idx < len(self.layers) and self.layers[idx]["type"] == 0:
                max_abs = float(np.max(np.abs(act)))
                if max_abs > 0:
                    calibrated_scale = max_abs / 127.0
                    self.layers[idx]["qA_in"]["scale"] = calibrated_scale
                    self.layers[idx]["qA_out"]["scale"] = calibrated_scale

    def add_relu_layer(self, name: str = "relu"):
        self.layers.append({
            "type": 1,  # LAYER_RELU
            "name": name,
            "m": 1, "n": self.output_size, "k": self.output_size,
            "qW": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qB": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qA_in": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qA_out": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "weights": None, "bias": None
        })

    def add_tanh_layer(self, name: str = "tanh"):
        self.layers.append({
            "type": 4,  # LAYER_TANH
            "name": name,
            "m": 1, "n": self.output_size, "k": self.output_size,
            "qW": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qB": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qA_in": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qA_out": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "weights": None, "bias": None
        })

    def add_sigmoid_layer(self, name: str = "sigmoid"):
        self.layers.append({
            "type": 5,  # LAYER_SIGMOID
            "name": name,
            "m": 1, "n": self.output_size, "k": self.output_size,
            "qW": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qB": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qA_in": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "qA_out": {"scale": 1.0, "zero_point": 0, "scheme": 0, "min": 0, "max": 0},
            "weights": None, "bias": None
        })

    def save(self, filepath: str):
        buf = bytearray()

        def pack_u32(val): buf.extend(struct.pack("<I", val))
        def pack_i32(val): buf.extend(struct.pack("<i", val))
        def pack_f32(val): buf.extend(struct.pack("<f", val))
        def pack_str(s):
            if s:
                encoded = s.encode("utf-8")
                pack_u32(len(encoded))
                buf.extend(encoded)
            else:
                pack_u32(0)

        def pack_qparams(q):
            pack_f32(q["scale"])
            pack_i32(q["zero_point"])
            pack_i32(q["scheme"])
            pack_f32(q["min"])
            pack_f32(q["max"])
            pack_f32(q["min"])
            pack_f32(q["max"])

        def pack_tensor(data, dtype, shape):
            pack_i32(dtype)
            pack_i32(len(shape))
            shape4 = list(shape) + [0] * (4 - len(shape))
            for dim in shape4:
                pack_i32(dim)
            raw = data.tobytes()
            pack_u32(len(raw))
            buf.extend(raw)

        # Header fields hashed with FNV-1a
        pack_u32(1)  # version = 1
        pack_str(self.name)
        pack_i32(self.input_size)
        pack_i32(self.output_size)
        pack_qparams({"scale": 1.0 / 128.0, "zero_point": 0, "scheme": 0, "min": -1.0, "max": 1.0})
        pack_i32(len(self.layers))

        for l in self.layers:
            pack_i32(l["type"])
            pack_str(l["name"])
            pack_i32(l["m"])
            pack_i32(l["n"])
            pack_i32(l["k"])
            pack_qparams(l["qW"])
            pack_qparams(l["qB"])
            pack_qparams(l["qA_in"])
            pack_qparams(l["qA_out"])

            has_bias = 1 if l["bias"] is not None else 0
            pack_u32(has_bias)

            if l["type"] == 0:  # MATMUL
                pack_tensor(l["weights"], dtype=1, shape=l["weights"].shape)  # DTYPE_INT8 = 1
                if has_bias:
                    pack_tensor(l["bias"], dtype=0, shape=l["bias"].shape)    # DTYPE_FLOAT32 = 0

        # Calculate FNV-1a checksum
        checksum = fnv1a_32(bytes(buf))

        # Final file: Magic "IEMOD" + payload + checksum trailer
        full_data = b"IEMOD" + bytes(buf) + struct.pack("<I", checksum)
        with open(filepath, "wb") as f:
            f.write(full_data)

        print(f"[IEMODWriter] Successfully saved '{filepath}' ({len(full_data)} bytes, hash={checksum:#x})")

    def export_c_header(self, filepath: str, array_name: str = "g_model_data"):
        """
        Export the model as a static C byte array for direct Flash ROM embedding in microcontrollers.
        """
        buf = bytearray()

        def pack_u32(val): buf.extend(struct.pack("<I", val))
        def pack_i32(val): buf.extend(struct.pack("<i", val))
        def pack_f32(val): buf.extend(struct.pack("<f", val))
        def pack_str(s):
            if s is None:
                pack_u32(0)
            else:
                raw = s.encode("utf-8")
                pack_u32(len(raw))
                buf.extend(raw)

        def pack_qparams(q):
            pack_f32(q["scale"])
            pack_i32(q["zero_point"])
            pack_i32(q["scheme"])
            pack_f32(q["min"])
            pack_f32(q["max"])
            pack_f32(q["min"])
            pack_f32(q["max"])

        def pack_tensor(t_arr, dtype: int, shape):
            pack_i32(dtype)
            pack_i32(len(shape))
            shape4 = list(shape) + [0] * (4 - len(shape))
            for dim in shape4:
                pack_i32(dim)
            raw = t_arr.tobytes()
            pack_u32(len(raw))
            buf.extend(raw)

        version = 1
        pack_u32(version)
        pack_str(self.name)
        pack_i32(self.input_size)
        pack_i32(self.output_size)
        pack_qparams({"scale": 1.0, "zero_point": 0, "scheme": 0, "min": -1.0, "max": 1.0})
        pack_i32(len(self.layers))

        for l in self.layers:
            pack_i32(l["type"])
            pack_str(l["name"])
            pack_i32(l["m"])
            pack_i32(l["n"])
            pack_i32(l["k"])
            pack_qparams(l["qW"])
            pack_qparams(l["qB"])
            pack_qparams(l["qA_in"])
            pack_qparams(l["qA_out"])

            has_bias = 1 if l["bias"] is not None else 0
            pack_u32(has_bias)

            if l["type"] == 0:  # MATMUL
                pack_tensor(l["weights"], dtype=1, shape=l["weights"].shape)
                if has_bias:
                    pack_tensor(l["bias"], dtype=0, shape=l["bias"].shape)

        checksum = fnv1a_32(bytes(buf))
        full_data = b"IEMOD" + bytes(buf) + struct.pack("<I", checksum)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("/* Auto-generated by InferenceEngine ie_export.py for Embedded Flash ROM */\n")
            f.write("#ifndef MODEL_DATA_H_INCLUDED\n#define MODEL_DATA_H_INCLUDED\n\n")
            f.write("#include <stdint.h>\n#include <stddef.h>\n\n")
            f.write(f"static const uint8_t {array_name}[{len(full_data)}] = {{\n    ")
            for i, byte in enumerate(full_data):
                f.write(f"0x{byte:02x}, ")
                if (i + 1) % 12 == 0 and (i + 1) < len(full_data):
                    f.write("\n    ")
            f.write("\n};\n\n")
            f.write(f"static const size_t {array_name}_len = sizeof({array_name});\n\n")
            f.write("#endif /* MODEL_DATA_H_INCLUDED */\n")

        print(f"[IEMODWriter] Successfully exported C header '{filepath}' ({len(full_data)} bytes in Flash)")


def export_pytorch_sequential(torch_model, sample_input, filepath: str, model_name: str = "exported_model"):
    """
    Export a PyTorch nn.Sequential model with automated activation range calibration.
    Runs a forward pass with sample_input to capture real layer activation distributions.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("[ie_export] Warning: PyTorch is not installed in the current environment.")
        return False

    writer = IEMODWriter(name=model_name)
    activations = []

    def hook_fn(module, inp, out):
        activations.append(out.detach().cpu().numpy())

    hooks = []
    for layer in torch_model:
        if isinstance(layer, nn.Linear):
            hooks.append(layer.register_forward_hook(hook_fn))

    # Run calibration pass
    with torch.no_grad():
        if not isinstance(sample_input, torch.Tensor):
            sample_input = torch.tensor(sample_input, dtype=torch.float32)
        torch_model(sample_input)

    for h in hooks:
        h.remove()

    act_idx = 0
    for idx, layer in enumerate(torch_model):
        if isinstance(layer, nn.Linear):
            w = layer.weight.detach().cpu().numpy().T  # [k, n]
            b = layer.bias.detach().cpu().numpy() if layer.bias is not None else None
            scale_out = None
            if act_idx < len(activations):
                max_abs = float(np.max(np.abs(activations[act_idx])))
                if max_abs > 0:
                    scale_out = max_abs / 127.0
                act_idx += 1
            writer.add_matmul_layer(f"fc_{idx}", w, b, act_scale_out=scale_out)
        elif isinstance(layer, nn.ReLU):
            writer.add_relu_layer(f"relu_{idx}")

    writer.save(filepath)
    return True


if __name__ == "__main__":
    print("InferenceEngine Python Exporter Module loaded.")
