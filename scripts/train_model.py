"""Huấn luyện model Random Forest phân loại trạng thái tài xế (alert / drowsy / distracted).

Đầu vào : mọi file data/*features*.csv (thu bằng scripts.collect_data)
Đầu ra  : models/state_classifier.joblib, models/metrics.json

Chia train/test theo người (`subject`) để không rò rỉ dữ liệu giữa các phiên của cùng 1 người.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

from driver_monitor.config import resolve_path
from driver_monitor.decision import CLASS_NAMES
from driver_monitor.temporal import FEATURE_NAMES

log = logging.getLogger(__name__)


def load_data(pattern: str = "data/*features*.csv",
              root: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = sorted((root or resolve_path(".")).glob(pattern))
    if not files:
        raise SystemExit("Chưa có dữ liệu thật. Hãy thu dữ liệu bằng: python -m scripts.collect_data --subject ten_01")
    X, y, subjects, sessions = [], [], [], []
    for path in files:
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                X.append([float(row[n]) for n in FEATURE_NAMES])
                y.append(int(row["label"]))
                subjects.append(row["subject"])
                sessions.append(f"{subjects[-1]}:{row['session']}")
    print(f"Nạp {len(X)} mẫu từ {[p.name for p in files]}")
    return np.array(X), np.array(y), np.array(subjects), np.array(sessions)


def split_by_group(groups: np.ndarray, test_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Chia train/test theo nhóm (tuyệt đối không để 1 nhóm nằm cả ở train và test)."""
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("Cần ít nhất 2 người (subject) hoặc 2 phiên (session) riêng biệt để chia train/test.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(groups)), groups=groups))
    train_mask = np.zeros(len(groups), dtype=bool)
    train_mask[train_idx] = True
    return train_mask, ~train_mask


def split_covering_classes(y: np.ndarray, groups: np.ndarray, test_ratio: float,
                           seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Thử vài seed để cả train và test đều có đủ các lớp; không được thì cảnh báo."""
    classes = set(y.tolist())
    for offset in range(50):
        train, test = split_by_group(groups, test_ratio, seed + offset)
        if set(y[train].tolist()) == classes and set(y[test].tolist()) == classes:
            return train, test
    log.warning("Không chia được sao cho train và test đều đủ lớp - số liệu sẽ kém tin cậy.")
    return split_by_group(groups, test_ratio, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models/state_classifier.joblib")
    ap.add_argument("--data", default="data/*features*.csv", help="mẫu đường dẫn file CSV đặc trưng")
    args = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")

    X, y, subjects, sessions = load_data(args.data)
    if len(np.unique(y)) < 2:
        raise SystemExit("Dữ liệu mới có 1 nhãn. Hãy thu đủ 3 trạng thái (phím 0, 1, 2).")
    if len(np.unique(subjects)) >= 2:
        groups = subjects
        split_unit = "subject"
    else:
        log.warning("Mới có 1 người (%s) - tạm chia theo session (cần thu thêm người khác để tránh học vẹt).", subjects[0])
        groups = sessions
        split_unit = "session"

    if len(np.unique(groups)) < 2:
        raise SystemExit("Cần ít nhất 2 người hoặc 2 phiên thu riêng biệt để chia train/test.")
    train, test = split_covering_classes(y, groups, args.test_ratio, args.seed)
    print(f"Chia theo {split_unit}: Train = {train.sum()} mẫu | Test = {test.sum()} mẫu")

    def make_rf() -> RandomForestClassifier:
        # depth 5 / leaf 5 chọn qua leave-one-subject-out (8/3 cho kết quả kém hơn trên người lạ)
        return RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=5,
                                      class_weight="balanced", random_state=args.seed, n_jobs=-1)

    loso = None
    if len(np.unique(subjects)) >= 3:
        pooled = np.zeros_like(y)
        per_person = {}
        for s in np.unique(subjects):
            held = subjects == s
            pooled[held] = make_rf().fit(X[~held], y[~held]).predict(X[held])
            per_person[str(s)] = {CLASS_NAMES[c]: round(float((pooled[held][y[held] == c] == c).mean()), 2)
                                  for c in sorted(set(y[held].tolist()))}
        loso = {"macro_f1": round(float(f1_score(y, pooled, average="macro")), 4), "recall_per_person": per_person}
        print(f"\nLeave-one-subject-out (train trên người khác, test trên người bỏ ra): macro-F1 = {loso['macro_f1']}")
        for s, r in per_person.items():
            print(f"  {s}: {r}")

    clf = make_rf()
    clf.fit(X[train], y[train])

    pred = clf.predict(X[test])
    labels_present = sorted(set(y[test].tolist()) | set(pred.tolist()))
    f1 = f1_score(y[test], pred, average="macro")
    print(f"\nRandom Forest macro-F1 (test) = {f1:.4f}\n")
    print(classification_report(
        y[test], pred, labels=labels_present,
        target_names=[CLASS_NAMES[i] for i in labels_present], digits=3, zero_division=0,
    ))
    cm = confusion_matrix(y[test], pred, labels=[0, 1, 2])
    print("Confusion matrix (hàng = thật, cột = dự đoán [alert, drowsy, distracted]):\n", cm)

    importances = {n: round(float(v), 4) for n, v in sorted(zip(FEATURE_NAMES, clf.feature_importances_), key=lambda t: -t[1])}
    print("\nĐộ quan trọng đặc trưng:", importances)

    metrics = {
        "model": "random_forest",
        "split_unit": split_unit,
        "macro_f1_test": round(float(f1), 4),
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "n_subjects": int(len(np.unique(subjects))),
        "leave_one_subject_out": loso,
        "confusion_matrix": cm.tolist(),
        "classes": list(CLASS_NAMES),
        "feature_importance": importances,
    }
    clf = make_rf().fit(X, y)  # model dùng thật được huấn luyện lại trên toàn bộ dữ liệu
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": clf, "feature_names": list(FEATURE_NAMES), "metrics": metrics}, out)
    (out.parent / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu model: {out}")


if __name__ == "__main__":
    main()
