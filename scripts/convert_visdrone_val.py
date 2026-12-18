from pathlib import Path
import cv2


def convert_val(val_root: str) -> None:
    root = Path(val_root)
    ann_dir = root / "annotations"
    img_dir = root / "images"
    lbl_dir = root / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for ann_file in sorted(ann_dir.glob("*.txt")):
        img_path = img_dir / f"{ann_file.stem}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        lines = []
        for line in ann_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue

            x, y, bw, bh = map(float, parts[:4])
            score = int(float(parts[4]))
            cls_id = int(float(parts[5]))

            if score == 0 or cls_id not in range(1, 11):
                continue

            xc = max(0.0, min(1.0, (x + bw / 2.0) / w))
            yc = max(0.0, min(1.0, (y + bh / 2.0) / h))
            nw = max(0.0, min(1.0, bw / w))
            nh = max(0.0, min(1.0, bh / h))
            lines.append(f"{cls_id - 1} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        (lbl_dir / f"{ann_file.stem}.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    convert_val("/content/datasets/VisDrone/VisDrone2019-DET-val")
