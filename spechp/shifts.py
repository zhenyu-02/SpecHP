"""Exact 8-bit illumination shift transforms used in VisA and MVTec AD stress benchmarks."""

from __future__ import annotations

import numpy as np


def _quantize_uint8(arr_f32: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.clip(arr_f32, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def shift_clean(img_u8: np.ndarray) -> np.ndarray:
    return img_u8.copy()


def shift_dark(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    return _quantize_uint8(0.25 * x)


def shift_overexp(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    return _quantize_uint8(1.65 * x + 0.12)


def shift_gamma(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    return _quantize_uint8(np.power(np.clip(x, 0.0, 1.0), 2.4))


def shift_color_temp(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    gain = np.array([1.35, 0.95, 0.62], dtype=np.float32).reshape(1, 1, 3)
    return _quantize_uint8(x * gain)


def shift_spotlight(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    h, w = x.shape[:2]
    uy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    ux = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = (uy - 0.35) ** 2 + (ux - 0.40) ** 2
    mask = 0.30 + 1.35 * np.exp(-r2 / (2.0 * 0.28 * 0.28))
    return _quantize_uint8(x * mask[:, :, None])


ILLUMINATION_SHIFTS = {
    "clean": shift_clean,
    "dark": shift_dark,
    "over_exp": shift_overexp,
    "gamma": shift_gamma,
    "spotlight": shift_spotlight,
    "color_temp": shift_color_temp,
}


def apply_shift(img_u8: np.ndarray, shift_name: str) -> np.ndarray:
    if shift_name not in ILLUMINATION_SHIFTS:
        raise ValueError(f"Unknown shift '{shift_name}'. Choose from {list(ILLUMINATION_SHIFTS)}.")
    return ILLUMINATION_SHIFTS[shift_name](img_u8)
