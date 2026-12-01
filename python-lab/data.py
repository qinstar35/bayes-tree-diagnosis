"""Load the course subset and split features x and label."""
import json
from pathlib import Path


def age_group(age):
    if age < 18:
        return "未成年"
    if age < 40:
        return "18–39"
    if age < 65:
        return "40–64"
    return "65+"


def load_dataset(path=Path(__file__).resolve().parents[1] / "data" / "ddxplus.js"):
    source = Path(path).read_text(encoding="utf-8")
    _, found, payload = source.partition("window.DDXPLUS =")
    if not found:
        raise ValueError("dataset JSON not found")
    raw = json.loads(payload.strip().removesuffix(";"))
    features = {item["k"]: item["n"] for item in raw["features"]}
    labels = {item["k"]: item["n"] for item in raw["diseases"]}
    label_keys = list(labels)

    def decode_rows(split):
        rows = []
        for index, (age, sex, label_index, mask) in enumerate(raw[split]):
            x = {key: (mask >> bit) & 1 for bit, key in enumerate(features)}
            x.update(age=age_group(age), sex="男" if sex else "女")
            rows.append({"id": f"{split}-{index}", "x": x, "label": label_keys[label_index]})
        return rows

    return decode_rows("train"), decode_rows("test"), features, labels
