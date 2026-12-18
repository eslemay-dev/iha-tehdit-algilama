import hashlib
import shutil
from pathlib import Path
import cv2
import numpy as np
import yaml


def image_seed(base_seed: int, name: str) -> int:
    digest = hashlib.md5(f"{base_seed}:{name}".encode("utf-8")).hexdigest()[:8]
    return int(digest, 16)


def apply_fog(img: np.ndarray, intensity: float, atmospheric_light: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = img.astype(np.float32) / 255.0
    h, w, _ = f.shape
    y, _ = np.mgrid[0:h, 0:w].astype(np.float32)
    depth = 0.65 * (1.0 - y / max(h, 1)) + 0.35 * rng.random((h, w)).astype(np.float32)
    t = np.exp(-intensity * 1.6 * depth)[..., None]
    out = f * t + np.float32(atmospheric_light) * (1.0 - t)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def apply_lowlight(img: np.ndarray, gamma: float, noise_sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = img.astype(np.float32) / 255.0
    out = np.power(np.clip(f, 0.0, 1.0), gamma)
    if noise_sigma > 0:
        out = out + rng.normal(0.0, noise_sigma, out.shape).astype(np.float32)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def build_val_variants(clean_val_root: str, out_root: str, config_path: str = "config.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    base_seed = int(cfg["seeds"]["val_base_seed"])
    jpeg_q = int(cfg.get("jpeg_quality", 95))
    degs = cfg["degradations"]

    src = Path(clean_val_root)
    dst = Path(out_root)

    for variant, params in degs.items():
        v_img = dst / variant / "images"
        v_lbl = dst / variant / "labels"
        v_img.mkdir(parents=True, exist_ok=True)
        v_lbl.mkdir(parents=True, exist_ok=True)

        for img_path in sorted((src / "images").glob("*.jpg")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            seed = image_seed(base_seed, img_path.stem)

            if variant.startswith("fog"):
                out_img = apply_fog(img, float(params["intensity"]), float(params["atmospheric_light"]), seed)
            else:
                out_img = apply_lowlight(img, float(params["gamma"]), float(params.get("noise_sigma", 0.0)), seed)

            cv2.imwrite(str(v_img / img_path.name), out_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])

            lbl_src = src / "labels" / f"{img_path.stem}.txt"
            if lbl_src.exists():
                shutil.copy2(lbl_src, v_lbl / lbl_src.name)


if __name__ == "__main__":
    build_val_variants(
        "/content/datasets/VisDrone/VisDrone2019-DET-val",
        "/content/datasets/VisDrone_val_degraded",
    )
