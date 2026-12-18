from pathlib import Path
import pandas as pd
import yaml
from ultralytics import YOLO

NAMES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}


def run_eval(
    weights_path: str,
    clean_root: str,
    deg_root: str,
    yaml_dir: str,
    out_dir: str,
    csv_path: str,
) -> pd.DataFrame:
    y_dir = Path(yaml_dir)
    y_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "clean": clean_root,
        "fog3": f"{deg_root}/fog3",
        "fog5": f"{deg_root}/fog5",
        "lowlight3": f"{deg_root}/lowlight3",
        "lowlight5": f"{deg_root}/lowlight5",
    }

    model = YOLO(weights_path)
    rows = []

    for name, path in splits.items():
        yp = y_dir / f"{name}.yaml"
        yp.write_text(
            yaml.safe_dump({"path": path, "train": "images", "val": "images", "names": NAMES}, sort_keys=False),
            encoding="utf-8",
        )
        res = model.val(
            data=str(yp),
            imgsz=640,
            batch=16,
            device=0,
            project=out_dir,
            name=name,
            exist_ok=True,
            verbose=False,
        )
        rows.append(
            {
                "split": name,
                "mAP50": round(float(res.box.map50), 4),
                "mAP50_95": round(float(res.box.map), 4),
                "precision": round(float(res.box.mp), 4),
                "recall": round(float(res.box.mr), 4),
            }
        )

    df = pd.DataFrame(rows)
    out_csv = Path(csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    run_eval(
        weights_path="/content/drive/MyDrive/tez/runs/model_A_s/weights/best.pt",
        clean_root="/content/datasets/VisDrone/VisDrone2019-DET-val",
        deg_root="/content/datasets/VisDrone_val_degraded",
        yaml_dir="/content/configs_val",
        out_dir="/content/drive/MyDrive/tez/runs/model_A_s_eval",
        csv_path="results/model_A_s/baseline_summary.csv",
    )
