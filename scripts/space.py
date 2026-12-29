"""Local composition measurements. No remote processing."""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).absolute().parents[1] / "assets"


@lru_cache(1)
def network():
    import onnxruntime as rt

    rt.disable_telemetry_events()
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return rt.InferenceSession(str(ROOT / "depth.onnx"), opts, providers=["CPUExecutionProvider"])


@lru_cache(1)
def faces_net():
    return cv.FaceDetectorYN.create(str(ROOT / "yunet.onnx"), "", (512, 512), 0.68, 0.3, 1200)


def faces(img):
    h, w = img.shape[:2]
    net = faces_net()
    net.setInputSize((w, h))
    yy = net.detect(img)[1]
    if yy is None:
        return []
    return sorted(
        [
            [
                round(float((x + 0.5 * ww) / w), 4),
                round(float((y + 0.5 * hh) / h), 4),
                round(float(ww / w), 4),
                round(float(hh / h), 4),
            ]
            for x, y, ww, hh in yy[:, :4]
        ]
    )


def depth(img):
    h, w = img.shape[:2]
    dims = tuple(max(8, round(36 * k / max(h, w))) * 14 for k in (w, h))
    small = cv.resize(img, dims, interpolation=cv.INTER_AREA)
    inp = small[:, :, ::-1].astype(np.float32) / 255.0
    inp = (inp - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    z = network().run(None, {"pixel_values": np.ascontiguousarray(inp.transpose(2, 0, 1)[None])})[0][0]
    low, high = np.percentile(z, [1, 99])
    return np.clip((z - float(low)) / max(1e-5, float(high - low)), 0, 1).astype(np.float32)
