# -*- coding: utf-8 -*-
"""
emovec_reg_sweep_gui.py
GUI: CSV로부터 (라벨->4D 프로토타입) 회귀 모델 여러 개를 학습하고 loss 비교 리더보드 출력/저장

요구 패키지:
  pip install pyside6 pandas scikit-learn joblib

실행:
  python emovec_reg_sweep_gui.py
"""

from __future__ import annotations

import json
import math
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import LinearSVR, SVR
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

from PySide6 import QtCore, QtWidgets


# ----------------------------- Core utils -----------------------------

def set_global_seed(seed: int):
    np.random.seed(seed)


def safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x).strip()


def join_cols(row: pd.Series, cols: List[str]) -> str:
    parts = []
    for c in cols:
        s = safe_str(row.get(c))
        if s:
            parts.append(s)
    return " ".join(parts).strip()


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:
    na = np.linalg.norm(a) + eps
    nb = np.linalg.norm(b) + eps
    return float(np.dot(a, b) / (na * nb))


def mean_cosine_sim(A: np.ndarray, B: np.ndarray) -> float:
    sims = [cosine_sim(A[i], B[i]) for i in range(A.shape[0])]
    return float(np.mean(sims))


def minmax_scale_01(X: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    mn = X.min(axis=0)
    mx = X.max(axis=0)
    return (X - mn) / (mx - mn + eps)


# ----------------------------- Prototype builders -----------------------------

def build_label_prototypes_auto(
    X_train_texts: List[str],
    y_train_labels: List[str],
    tfidf_params: dict,
    n_components: int = 4,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """
    AUTO 프로토타입:
      - train 텍스트로 TF-IDF
      - 라벨별 centroid (고차원)
      - centroid를 TruncatedSVD로 4D 축소
      - 0~1 minmax 스케일
    """
    vec = TfidfVectorizer(**tfidf_params)
    X = vec.fit_transform(X_train_texts)  # (N,F)

    labels = np.array(y_train_labels)
    uniq = np.unique(labels)

    centroids = []
    for lab in uniq:
        idx = np.where(labels == lab)[0]
        C = X[idx].mean(axis=0)
        centroids.append(np.asarray(C).ravel())
    centroids = np.vstack(centroids)  # (L,F)

    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    Z = svd.fit_transform(centroids)  # (L,4)

    Z01 = minmax_scale_01(Z)
    return {str(lab): [float(x) for x in Z01[i]] for i, lab in enumerate(uniq)}


def load_label_prototypes_manual(path: Path, dim: int = 4) -> Dict[str, List[float]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    proto = {}
    for k, v in obj.items():
        if not isinstance(v, list) or len(v) != dim:
            raise ValueError(f"Prototype for '{k}' must be a list of length {dim}. Got: {v}")
        proto[str(k)] = [float(x) for x in v]
    return proto


def map_labels_to_targets(labels: List[str], proto: Dict[str, List[float]], dim: int = 4) -> np.ndarray:
    Y = []
    missing = 0
    default = [0.5] * dim
    for lab in labels:
        if lab not in proto:
            missing += 1
            Y.append(default)
        else:
            Y.append(proto[lab])
    return np.asarray(Y, dtype=float), missing


# ----------------------------- Models -----------------------------

@dataclass
class Result:
    name: str
    mae: float
    rmse: float
    r2: float
    cos: float
    notes: str


def make_models(fast: bool) -> Dict[str, object]:
    models = {}
    models["Ridge"] = Ridge(alpha=2.0, random_state=42)
    models["ElasticNet"] = ElasticNet(alpha=0.001, l1_ratio=0.2, random_state=42, max_iter=5000)

    models["LinearSVR"] = MultiOutputRegressor(
        LinearSVR(C=2.0, random_state=42, max_iter=5000)
    )

    if not fast:
        models["SVR_RBF"] = MultiOutputRegressor(
            SVR(C=10.0, gamma="scale", kernel="rbf", epsilon=0.01)
        )

    if fast:
        models["RandomForest_small"] = RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1, max_depth=18
        )
        models["HistGB"] = HistGradientBoostingRegressor(
            random_state=42, max_depth=8, learning_rate=0.08
        )
    else:
        models["RandomForest"] = RandomForestRegressor(
            n_estimators=600, random_state=42, n_jobs=-1, max_depth=None
        )
        models["HistGB"] = HistGradientBoostingRegressor(
            random_state=42, max_depth=10, learning_rate=0.06
        )

    models["MLP"] = MLPRegressor(
        hidden_layer_sizes=(512, 256),
        activation="relu",
        alpha=1e-4,
        learning_rate_init=2e-3,
        max_iter=25,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=5,
        verbose=False
    )
    return models


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    cos = float(mean_cosine_sim(y_true, y_pred))
    return mae, rmse, r2, cos


# ----------------------------- Worker thread -----------------------------

class SweepWorker(QtCore.QThread):
    log = QtCore.Signal(str)
    progress = QtCore.Signal(int, int)  # done, total
    finished_ok = QtCore.Signal(dict)   # summary
    finished_err = QtCore.Signal(str)   # traceback

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg

    def _log(self, s: str):
        self.log.emit(s)

    def run(self):
        try:
            cfg = self.cfg
            set_global_seed(cfg["seed"])

            out_dir = Path(cfg["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)

            # ---- load csv ----
            self._log(f"[load] {cfg['csv_path']} (encoding={cfg['encoding']})")
            df = pd.read_csv(cfg["csv_path"], encoding=cfg["encoding"])

            if "Unnamed: 0" in df.columns and cfg.get("drop_unnamed", True):
                df = df.drop(columns=["Unnamed: 0"])

            label_col = cfg["label_col"]
            if label_col not in df.columns:
                raise ValueError(f"label_col '{label_col}' not found in columns: {df.columns.tolist()}")

            text_cols = cfg["text_cols"]
            for c in text_cols:
                if c not in df.columns:
                    raise ValueError(f"text column '{c}' not found in CSV columns.")

            # ---- build X, y ----
            X, y = [], []
            for _, row in df.iterrows():
                lab = safe_str(row.get(label_col))
                txt = join_cols(row, text_cols)
                if not lab or not txt:
                    continue
                X.append(txt)
                y.append(lab)

            self._log(f"[data] usable samples = {len(X)}")
            if len(X) < 200:
                raise RuntimeError("Too few usable samples. Check text/label columns and missing values.")

            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=y
            )
            self._log(f"[split] train={len(Xtr)}, test={len(Xte)} (test_size={cfg['test_size']})")

            tfidf_params = dict(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=cfg["min_df"],
                max_features=cfg["max_features"],
                sublinear_tf=True
            )

            # ---- prototypes ----
            proto_dim = cfg["proto_dim"]
            if cfg["proto_mode"] == "manual":
                p = Path(cfg["proto_json"])
                self._log(f"[proto] manual: {p}")
                proto = load_label_prototypes_manual(p, dim=proto_dim)
                proto_mode = "manual"
            else:
                self._log(f"[proto] auto via TF-IDF centroid + SVD(dim={proto_dim})")
                proto = build_label_prototypes_auto(
                    X_train_texts=Xtr,
                    y_train_labels=ytr,
                    tfidf_params=tfidf_params,
                    n_components=proto_dim,
                    seed=cfg["seed"]
                )
                proto_mode = "auto"

            (out_dir / "label_prototypes.json").write_text(
                json.dumps({"mode": proto_mode, "dim": proto_dim, "prototypes": proto}, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            Ytr, missing_tr = map_labels_to_targets(ytr, proto, dim=proto_dim)
            Yte, missing_te = map_labels_to_targets(yte, proto, dim=proto_dim)
            if missing_tr or missing_te:
                self._log(f"[warn] missing prototypes: train={missing_tr}, test={missing_te} (filled with 0.5)")

            # ---- models ----
            fast = cfg["fast"]
            models = make_models(fast=fast)
            names = list(models.keys())
            total = len(names)
            self._log(f"[models] {total} models ({'FAST' if fast else 'ALL'})")

            results: List[Result] = []
            best_name = ""
            best_mae = 1e18
            best_model = None

            for i, name in enumerate(names, start=1):
                reg = models[name]
                notes = ""

                Xtr_used = Xtr
                Ytr_used = Ytr

                # heavy subsample for SVR_RBF
                if name == "SVR_RBF" and len(Xtr) > cfg["max_train_heavy"]:
                    rs = np.random.RandomState(cfg["seed"])
                    idx = rs.choice(len(Xtr), size=cfg["max_train_heavy"], replace=False)
                    Xtr_used = [Xtr[j] for j in idx]
                    Ytr_used = Ytr[idx]
                    notes = f"train_subsample={cfg['max_train_heavy']}"

                self._log(f"[fit] {name} {notes}".strip())
                pipe = Pipeline([
                    ("tfidf", TfidfVectorizer(**tfidf_params)),
                    ("reg", reg),
                ])

                try:
                    pipe.fit(Xtr_used, Ytr_used)
                    pred = pipe.predict(Xte)
                    mae, rmse, r2, cos = evaluate_model(Yte, pred)

                    results.append(Result(name, mae, rmse, r2, cos, notes))
                    dump(pipe, out_dir / f"model_{name}.joblib")

                    self._log(f"  -> MAE={mae:.5f}  RMSE={rmse:.5f}  R2={r2:.5f}  COS={cos:.5f}")

                    if mae < best_mae:
                        best_mae = mae
                        best_name = name
                        best_model = pipe

                except Exception as e:
                    results.append(Result(name, float("nan"), float("nan"), float("nan"), float("nan"), f"FAILED: {e}"))
                    self._log(f"  !! FAILED: {e}")

                self.progress.emit(i, total)

            # ---- save leaderboard ----
            dfres = pd.DataFrame([r.__dict__ for r in results]).sort_values(by="mae", na_position="last")
            dfres.to_csv(out_dir / "sweep_results.csv", index=False, encoding="utf-8-sig")

            if best_model is not None and best_name:
                dump(best_model, out_dir / "best_model.joblib")

            meta = {
                "csv_path": cfg["csv_path"],
                "encoding": cfg["encoding"],
                "label_col": cfg["label_col"],
                "text_cols": cfg["text_cols"],
                "proto_mode": proto_mode,
                "proto_dim": proto_dim,
                "test_size": cfg["test_size"],
                "seed": cfg["seed"],
                "fast": fast,
                "min_df": cfg["min_df"],
                "max_features": cfg["max_features"],
                "best_model": best_name,
                "out_dir": str(out_dir),
                "n_train": len(Xtr),
                "n_test": len(Xte),
            }
            (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            self.finished_ok.emit({
                "meta": meta,
                "leaderboard": dfres.to_dict(orient="records"),
            })

        except Exception:
            self.finished_err.emit(traceback.format_exc())


# ----------------------------- GUI -----------------------------

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EmoVec Regression Sweep GUI")
        self.resize(1100, 720)

        self.worker: Optional[SweepWorker] = None
        self.df_preview: Optional[pd.DataFrame] = None

        # widgets
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        # file row
        file_row = QtWidgets.QHBoxLayout()
        self.csv_path_edit = QtWidgets.QLineEdit()
        self.csv_path_edit.setPlaceholderText("CSV 파일 경로")
        btn_browse = QtWidgets.QPushButton("CSV 선택…")
        btn_browse.clicked.connect(self.on_browse_csv)
        btn_preview = QtWidgets.QPushButton("미리보기/컬럼 읽기")
        btn_preview.clicked.connect(self.on_preview)
        file_row.addWidget(QtWidgets.QLabel("CSV:"))
        file_row.addWidget(self.csv_path_edit, 1)
        file_row.addWidget(btn_browse)
        file_row.addWidget(btn_preview)
        layout.addLayout(file_row)

        # settings grid
        grid = QtWidgets.QGridLayout()
        r = 0

        self.encoding_combo = QtWidgets.QComboBox()
        self.encoding_combo.addItems(["cp949", "utf-8-sig", "utf-8"])
        grid.addWidget(QtWidgets.QLabel("인코딩"), r, 0)
        grid.addWidget(self.encoding_combo, r, 1)

        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 10_000_000)
        self.seed_spin.setValue(42)
        grid.addWidget(QtWidgets.QLabel("Seed"), r, 2)
        grid.addWidget(self.seed_spin, r, 3)

        self.test_size_spin = QtWidgets.QDoubleSpinBox()
        self.test_size_spin.setRange(0.05, 0.5)
        self.test_size_spin.setSingleStep(0.05)
        self.test_size_spin.setValue(0.2)
        grid.addWidget(QtWidgets.QLabel("Test size"), r, 4)
        grid.addWidget(self.test_size_spin, r, 5)

        r += 1

        self.label_col_combo = QtWidgets.QComboBox()
        self.label_col_combo.setEditable(True)
        self.label_col_combo.addItems(["감정_소분류", "감정_대분류"])
        grid.addWidget(QtWidgets.QLabel("라벨 컬럼"), r, 0)
        grid.addWidget(self.label_col_combo, r, 1, 1, 2)

        self.text_mode_combo = QtWidgets.QComboBox()
        self.text_mode_combo.addItems(["사람문장(1~3)", "시스템문장(1~3)", "사람+시스템(모두)"])
        grid.addWidget(QtWidgets.QLabel("텍스트 모드"), r, 3)
        grid.addWidget(self.text_mode_combo, r, 4, 1, 2)

        r += 1

        self.proto_mode_combo = QtWidgets.QComboBox()
        self.proto_mode_combo.addItems(["AUTO(권장)", "MANUAL(JSON)"])
        self.proto_mode_combo.currentIndexChanged.connect(self.on_proto_mode_change)
        grid.addWidget(QtWidgets.QLabel("프로토타입"), r, 0)
        grid.addWidget(self.proto_mode_combo, r, 1)

        self.proto_json_edit = QtWidgets.QLineEdit()
        self.proto_json_edit.setPlaceholderText("MANUAL 모드: label->4D json 경로")
        self.proto_json_edit.setEnabled(False)
        btn_proto = QtWidgets.QPushButton("JSON 선택…")
        btn_proto.clicked.connect(self.on_browse_proto)
        btn_proto.setEnabled(False)
        self.btn_proto = btn_proto
        grid.addWidget(self.proto_json_edit, r, 2, 1, 3)
        grid.addWidget(btn_proto, r, 5)

        r += 1

        self.fast_check = QtWidgets.QCheckBox("FAST(추천, 빠름)")
        self.fast_check.setChecked(True)
        grid.addWidget(self.fast_check, r, 0, 1, 2)

        self.max_train_heavy_spin = QtWidgets.QSpinBox()
        self.max_train_heavy_spin.setRange(1000, 200000)
        self.max_train_heavy_spin.setValue(12000)
        grid.addWidget(QtWidgets.QLabel("Heavy 모델 subsample"), r, 2)
        grid.addWidget(self.max_train_heavy_spin, r, 3)

        self.proto_dim_spin = QtWidgets.QSpinBox()
        self.proto_dim_spin.setRange(2, 16)
        self.proto_dim_spin.setValue(4)
        grid.addWidget(QtWidgets.QLabel("Proto dim"), r, 4)
        grid.addWidget(self.proto_dim_spin, r, 5)

        r += 1

        self.min_df_spin = QtWidgets.QSpinBox()
        self.min_df_spin.setRange(1, 100)
        self.min_df_spin.setValue(5)
        grid.addWidget(QtWidgets.QLabel("TF-IDF min_df"), r, 0)
        grid.addWidget(self.min_df_spin, r, 1)

        self.max_feat_spin = QtWidgets.QSpinBox()
        self.max_feat_spin.setRange(50_000, 1_000_000)
        self.max_feat_spin.setSingleStep(50_000)
        self.max_feat_spin.setValue(300_000)
        grid.addWidget(QtWidgets.QLabel("TF-IDF max_features"), r, 2)
        grid.addWidget(self.max_feat_spin, r, 3)

        self.out_dir_edit = QtWidgets.QLineEdit()
        self.out_dir_edit.setText("emovec_reg_sweep_out")
        btn_out = QtWidgets.QPushButton("폴더 선택…")
        btn_out.clicked.connect(self.on_browse_outdir)
        grid.addWidget(QtWidgets.QLabel("OUT_DIR"), r, 4)
        grid.addWidget(self.out_dir_edit, r, 5)
        r += 1
        # out button row
        out_row = QtWidgets.QHBoxLayout()
        out_row.addStretch(1)
        out_row.addWidget(btn_out)
        grid.addLayout(out_row, r, 0, 1, 6)

        layout.addLayout(grid)

        # run row
        run_row = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("▶ 실행 (스윕 시작)")
        self.btn_run.clicked.connect(self.on_run)
        self.btn_cancel = QtWidgets.QPushButton("■ 중지")
        self.btn_cancel.clicked.connect(self.on_cancel)
        self.btn_cancel.setEnabled(False)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        run_row.addWidget(self.btn_run)
        run_row.addWidget(self.btn_cancel)
        run_row.addWidget(self.progress_bar, 1)
        layout.addLayout(run_row)

        # split: log + leaderboard
        splitter = QtWidgets.QSplitter()
        splitter.setOrientation(QtCore.Qt.Orientation.Horizontal)

        # log
        log_box = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(log_box)
        log_layout.addWidget(QtWidgets.QLabel("로그"))
        self.log_edit = QtWidgets.QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        log_layout.addWidget(self.log_edit, 1)
        splitter.addWidget(log_box)

        # leaderboard table
        right_box = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_box)
        right_layout.addWidget(QtWidgets.QLabel("리더보드 (MAE 오름차순)"))
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["name", "mae", "rmse", "r2", "cos", "notes"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        right_layout.addWidget(self.table, 1)
        splitter.addWidget(right_box)

        splitter.setSizes([520, 560])
        layout.addWidget(splitter, 1)

    # ---------- UI helpers ----------
    def append_log(self, s: str):
        self.log_edit.appendPlainText(s)
        sb = self.log_edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def set_running(self, running: bool):
        self.btn_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

    def update_progress(self, done: int, total: int):
        if total <= 0:
            self.progress_bar.setValue(0)
            return
        self.progress_bar.setValue(int(done * 100 / total))

    def fill_table(self, rows: List[Dict[str, Any]]):
        self.table.setRowCount(0)
        for r in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            vals = [
                r.get("name", ""),
                r.get("mae", ""),
                r.get("rmse", ""),
                r.get("r2", ""),
                r.get("cos", ""),
                r.get("notes", ""),
            ]
            for j, v in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(str(v))
                self.table.setItem(i, j, item)

    # ---------- actions ----------
    def on_browse_csv(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "CSV 선택", "", "CSV (*.csv);;All (*.*)")
        if p:
            self.csv_path_edit.setText(p)

    def on_browse_outdir(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, "OUT_DIR 선택", "")
        if p:
            self.out_dir_edit.setText(p)

    def on_browse_proto(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "프로토타입 JSON 선택", "", "JSON (*.json);;All (*.*)")
        if p:
            self.proto_json_edit.setText(p)

    def on_proto_mode_change(self, idx: int):
        manual = (idx == 1)
        self.proto_json_edit.setEnabled(manual)
        self.btn_proto.setEnabled(manual)

    def on_preview(self):
        csv_path = self.csv_path_edit.text().strip()
        if not csv_path:
            QtWidgets.QMessageBox.warning(self, "경고", "CSV 경로를 먼저 선택해줘.")
            return
        enc = self.encoding_combo.currentText()
        try:
            df = pd.read_csv(csv_path, encoding=enc, nrows=50)
            self.df_preview = df
            cols = df.columns.tolist()
            self.append_log(f"[preview] columns: {cols}")

            # label col combo update
            self.label_col_combo.clear()
            self.label_col_combo.addItems(cols)

            # try to set defaults
            for cand in ["감정_소분류", "감정_대분류", "emotion", "label", "type"]:
                if cand in cols:
                    self.label_col_combo.setCurrentText(cand)
                    break

            QtWidgets.QMessageBox.information(self, "미리보기", "컬럼을 읽었어. 라벨 컬럼/텍스트 모드를 확인해줘.")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "에러", f"미리보기 실패: {e}")

    def build_text_cols(self) -> List[str]:
        mode = self.text_mode_combo.currentIndex()
        # 0: human, 1: system, 2: both
        if mode == 0:
            return ["사람문장1", "사람문장2", "사람문장3"]
        if mode == 1:
            return ["시스템문장1", "시스템문장2", "시스템문장3"]
        return ["사람문장1", "사람문장2", "사람문장3", "시스템문장1", "시스템문장2", "시스템문장3"]

    def on_run(self):
        if self.worker and self.worker.isRunning():
            return

        csv_path = self.csv_path_edit.text().strip()
        if not csv_path:
            QtWidgets.QMessageBox.warning(self, "경고", "CSV 파일을 선택해줘.")
            return

        out_dir = self.out_dir_edit.text().strip()
        if not out_dir:
            QtWidgets.QMessageBox.warning(self, "경고", "OUT_DIR을 지정해줘.")
            return

        proto_mode = "auto" if self.proto_mode_combo.currentIndex() == 0 else "manual"
        proto_json = self.proto_json_edit.text().strip()

        if proto_mode == "manual" and not proto_json:
            QtWidgets.QMessageBox.warning(self, "경고", "MANUAL 모드면 프로토타입 JSON 경로를 지정해야 해.")
            return

        cfg = {
            "csv_path": csv_path,
            "encoding": self.encoding_combo.currentText(),
            "seed": int(self.seed_spin.value()),
            "test_size": float(self.test_size_spin.value()),
            "label_col": self.label_col_combo.currentText().strip(),
            "text_cols": self.build_text_cols(),
            "proto_mode": proto_mode,
            "proto_json": proto_json,
            "proto_dim": int(self.proto_dim_spin.value()),
            "fast": bool(self.fast_check.isChecked()),
            "max_train_heavy": int(self.max_train_heavy_spin.value()),
            "min_df": int(self.min_df_spin.value()),
            "max_features": int(self.max_feat_spin.value()),
            "out_dir": out_dir,
            "drop_unnamed": True,
        }

        self.log_edit.clear()
        self.table.setRowCount(0)
        self.progress_bar.setValue(0)
        self.set_running(True)
        self.append_log("[start] sweep 시작")

        self.worker = SweepWorker(cfg)
        self.worker.log.connect(self.append_log)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished_ok.connect(self.on_finished_ok)
        self.worker.finished_err.connect(self.on_finished_err)
        self.worker.start()

    def on_cancel(self):
        if self.worker and self.worker.isRunning():
            self.append_log("[cancel] 요청됨 (즉시 중단은 아니고, 스레드 종료를 시도함)")
            self.worker.requestInterruption()
            self.worker.terminate()  # 강제 종료(권장X지만 사용자 요구에 맞게)
            self.worker.wait(3000)
        self.set_running(False)

    def on_finished_ok(self, summary: dict):
        self.set_running(False)
        self.progress_bar.setValue(100)

        meta = summary.get("meta", {})
        rows = summary.get("leaderboard", [])
        self.fill_table(rows)

        best = meta.get("best_model", "")
        out_dir = meta.get("out_dir", "")
        self.append_log(f"[done] best_model = {best}")
        self.append_log(f"[done] outputs saved in: {out_dir}")

        QtWidgets.QMessageBox.information(
            self,
            "완료",
            f"스윕 완료!\nBest: {best}\n저장 폴더: {out_dir}"
        )

    def on_finished_err(self, tb: str):
        self.set_running(False)
        self.append_log("[error] 실패")
        self.append_log(tb)
        QtWidgets.QMessageBox.critical(self, "에러", "실행 중 오류가 발생했어. 로그를 확인해줘.")


def main():
    app = QtWidgets.QApplication([])
    w = MainWindow()
    w.show()
    app.exec()


if __name__ == "__main__":
    main()
