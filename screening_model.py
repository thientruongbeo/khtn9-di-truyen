"""Mô hình SÀNG LỌC MÔ PHỎNG (mục đích giáo dục).

Điều cần nói thẳng ngay từ đầu:
  * Mô hình được huấn luyện trên dữ liệu TỔNG HỢP do chính chương trình sinh ra từ các
    "hồ sơ tham chiếu" mô phỏng (độ lệch tính bằng đơn vị σ so với hình thái điển hình).
    Không có dữ liệu bệnh nhân thật và các con số KHÔNG phải số liệu y khoa.
  * Vì vậy "mức tương đồng" chỉ có nghĩa trong thế giới mô phỏng này. Mô hình không được
    nối với ảnh người thật (xem tab "Giới hạn & đạo đức" trong ứng dụng).
  * Mục tiêu học: thấy vì sao nét mặt chỉ là tín hiệu yếu, các nhóm chồng lấn nhau, và vì sao
    kết quả sàng lọc khác với chẩn đoán (karyotype).

Cấu trúc:  hình thái khuôn mặt (hồi quy logistic, có huấn luyện)
         + dấu hiệu quan sát khác (bằng chứng Bayes ngây thơ, tính từ tần suất minh họa)
         -> softmax -> mức tương đồng với từng hồ sơ tham chiếu.
"""
from __future__ import annotations

import argparse
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from visuals import FACE_PARAM_KEYS, PARAM_SPECS

GROUPS = ("typical", "down", "turner", "cri_du_chat")
GROUP_NAMES = {
    "typical": "Biến thiên bình thường",
    "down": "Dấu hiệu tham chiếu: hội chứng Down",
    "turner": "Dấu hiệu tham chiếu: hội chứng Turner",
    "cri_du_chat": "Dấu hiệu tham chiếu: hội chứng mèo kêu",
}
GROUP_SHORT = {"typical": "Bình thường", "down": "Down", "turner": "Turner", "cri_du_chat": "Mèo kêu"}

FACE_KEYS: List[str] = list(FACE_PARAM_KEYS)

# Hình thái "điển hình" mô phỏng: (trung bình, độ lệch chuẩn σ)
_TYPICAL_SD = {"icd_ocd": 0.020, "eye_width_face": 0.010, "canthal_tilt": 2.5, "face_aspect": 0.060,
               "mouth_face": 0.025, "jaw_face": 0.035, "chin_ratio": 0.015, "nose_face": 0.015}
TYPICAL: Dict[str, tuple] = {k: (PARAM_SPECS[k][3], _TYPICAL_SD[k]) for k in FACE_KEYS}

# Hồ sơ tham chiếu = dịch chuyển (đơn vị σ) so với điển hình. Chỉ mô tả HƯỚNG thay đổi theo mô tả
# định tính trong tài liệu; độ lớn là giá trị giảng dạy, được chọn vừa phải để các nhóm vẫn chồng lấn.
SHIFTS: Dict[str, Dict[str, float]] = {
    "typical": {},
    "down": {"icd_ocd": 1.0, "eye_width_face": -1.0, "canthal_tilt": 1.5, "face_aspect": -0.8,
             "mouth_face": -1.0, "jaw_face": -0.4, "chin_ratio": -0.5, "nose_face": 0.6},
    "turner": {"icd_ocd": 0.2, "canthal_tilt": -0.8, "face_aspect": 0.2, "mouth_face": -0.1,
               "jaw_face": -1.0, "chin_ratio": -1.4},
    "cri_du_chat": {"icd_ocd": 1.4, "canthal_tilt": -1.2, "face_aspect": -0.8, "mouth_face": -0.5,
                    "jaw_face": -0.9, "chin_ratio": -1.2, "nose_face": 0.8},
}

# Mức mạnh yếu của tín hiệu khuôn mặt đối với từng nhóm (để nói thật về giới hạn)
FACE_SIGNAL = {
    "down": ("vừa phải", "Nhiều nét mặt (khe mắt xếch nhẹ, nếp góc mắt) cũng là biến thể bình thường ở nhiều người."),
    "turner": ("rất yếu", "Dấu hiệu chính của Turner nằm ở chiều cao, cổ, ngực và phát triển giới tính; "
                          "khuôn mặt chỉ cho tín hiệu kín đáo."),
    "cri_du_chat": ("yếu đến vừa", "Dấu hiệu nổi bật nhất là tiếng khóc the thé ở trẻ sơ sinh — không thể thấy trên ảnh, "
                                  "và nét mặt đổi theo tuổi."),
}

# Dấu hiệu quan sát khác (không đo được từ khuôn mặt)
SIGN_KEYS = ["short_neck", "thick_tongue", "dev_delay", "short_stature", "underdev_sex", "cat_cry", "microcephaly"]
SIGN_LABELS = {
    "short_neck": "Cổ ngắn, có thể có nếp da ở cổ",
    "thick_tongue": "Lưỡi dày, hay thè ra; miệng hay hơi há",
    "dev_delay": "Chậm phát triển trí tuệ / vận động",
    "short_stature": "Tầm vóc thấp so với tuổi",
    "underdev_sex": "Tuyến vú / cơ quan sinh dục kém phát triển (ở người có kiểu hình nữ)",
    "cat_cry": "Tiếng khóc the thé như mèo kêu (trẻ sơ sinh)",
    "microcephaly": "Đầu nhỏ",
}
# Tần suất MINH HỌA của từng dấu hiệu trong mỗi nhóm (không phải số liệu dịch tễ)
SIGN_PREV: Dict[str, Dict[str, float]] = {
    "typical":     {"short_neck": .04, "thick_tongue": .03, "dev_delay": .03, "short_stature": .05,
                    "underdev_sex": .01, "cat_cry": .005, "microcephaly": .02},
    "down":        {"short_neck": .60, "thick_tongue": .55, "dev_delay": .95, "short_stature": .70,
                    "underdev_sex": .05, "cat_cry": .01, "microcephaly": .10},
    "turner":      {"short_neck": .50, "thick_tongue": .02, "dev_delay": .10, "short_stature": .95,
                    "underdev_sex": .90, "cat_cry": .01, "microcephaly": .03},
    "cri_du_chat": {"short_neck": .10, "thick_tongue": .03, "dev_delay": .95, "short_stature": .40,
                    "underdev_sex": .05, "cat_cry": .90, "microcephaly": .90},
}
EVIDENCE_CAP = 3.5  # giới hạn bằng chứng của một dấu hiệu, tránh quá tự tin


def _sign_weights() -> np.ndarray:
    w = np.zeros((len(GROUPS), len(SIGN_KEYS)))
    for gi, g in enumerate(GROUPS):
        if g == "typical":
            continue
        for si, s in enumerate(SIGN_KEYS):
            w[gi, si] = float(np.clip(np.log(SIGN_PREV[g][s] / SIGN_PREV["typical"][s]), -EVIDENCE_CAP, EVIDENCE_CAP))
    return w


SIGN_W = _sign_weights()


# ----------------------------------------------------------------------------
# Dữ liệu tổng hợp
# ----------------------------------------------------------------------------
def _bounds() -> tuple:
    lo = np.array([PARAM_SPECS[k][0] for k in FACE_KEYS])
    hi = np.array([PARAM_SPECS[k][1] for k in FACE_KEYS])
    return lo, hi


def group_means(group: str) -> Dict[str, float]:
    """Hồ sơ trung bình của một nhóm tham chiếu (giá trị 8 tham số hình thái)."""
    out = {}
    for k in FACE_KEYS:
        mu, sd = TYPICAL[k]
        v = mu + SHIFTS[group].get(k, 0.0) * sd
        out[k] = float(min(max(v, PARAM_SPECS[k][0]), PARAM_SPECS[k][1]))
    return out


def sample_face_params(group: str, rng: np.random.Generator, noise: float = 1.0) -> Dict[str, float]:
    """Một cá thể mô phỏng: trung bình nhóm + biến thiên tự nhiên (σ × noise)."""
    mean = group_means(group)
    lo, hi = _bounds()
    vals = rng.normal([mean[k] for k in FACE_KEYS], [TYPICAL[k][1] * noise for k in FACE_KEYS])
    vals = np.clip(vals, lo, hi)
    return {k: float(v) for k, v in zip(FACE_KEYS, vals)}


def generate_dataset(n_per_class: int = 600, noise: float = 1.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    lo, hi = _bounds()
    sd = np.array([TYPICAL[k][1] for k in FACE_KEYS]) * noise
    X, y = [], []
    for gi, g in enumerate(GROUPS):
        mean = group_means(g)
        mu = np.array([mean[k] for k in FACE_KEYS])
        X.append(np.clip(rng.normal(mu, sd, size=(n_per_class, len(FACE_KEYS))), lo, hi))
        y.append(np.full(n_per_class, gi))
    return np.vstack(X), np.concatenate(y)


# ----------------------------------------------------------------------------
# Hồi quy softmax bằng numpy (phương án dự phòng khi thiếu scikit-learn)
# ----------------------------------------------------------------------------
def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _softmax_regression(Z: np.ndarray, y: np.ndarray, k: int, l2: float = 1e-2, iters: int = 1500, lr: float = 0.5):
    n, d = Z.shape
    W, b = np.zeros((k, d)), np.zeros(k)
    Y = np.eye(k)[y]
    for _ in range(iters):
        G = _softmax(Z @ W.T + b) - Y
        W -= lr * (G.T @ Z / n + l2 * W)
        b -= lr * G.mean(axis=0)
    return W, b


# ----------------------------------------------------------------------------
# Mô hình
# ----------------------------------------------------------------------------
class ScreeningModel:
    def __init__(self, noise: float = 1.0, seed: int = 7, n_per_class: int = 600, force_numpy: bool = False):
        self.noise, self.seed, self.n_per_class, self.force_numpy = noise, seed, n_per_class, force_numpy
        self.backend = ""
        self.mu = self.sd = self.W = self.b = None
        self.metrics: Dict[str, object] = {}

    # --- huấn luyện + đánh giá trên phần dữ liệu giữ lại ---
    def fit(self) -> "ScreeningModel":
        X, y = generate_dataset(self.n_per_class, self.noise, self.seed)
        rng = np.random.default_rng(self.seed + 1)
        idx = rng.permutation(len(y))
        n_test = int(0.25 * len(y))
        test, train = idx[:n_test], idx[n_test:]
        self.mu = X[train].mean(axis=0)
        self.sd = X[train].std(axis=0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.W, self.b = self._train(Z[train], y[train])

        pred = np.argmax(Z[test] @ self.W.T + self.b, axis=1)
        k = len(GROUPS)
        cm = np.zeros((k, k), dtype=int)
        for t, p in zip(y[test], pred):
            cm[t, p] += 1
        total = cm.sum()
        recall, spec = {}, {}
        for gi, g in enumerate(GROUPS):
            tp = cm[gi, gi]
            fn = cm[gi].sum() - tp
            fp = cm[:, gi].sum() - tp
            tn = total - tp - fn - fp
            recall[g] = float(tp / (tp + fn)) if tp + fn else 0.0
            spec[g] = float(tn / (tn + fp)) if tn + fp else 0.0
        self.metrics = {"accuracy": float(np.trace(cm) / total), "recall": recall, "specificity": spec,
                        "confusion": cm.tolist(), "n_test": int(total)}
        return self

    def _train(self, Z: np.ndarray, y: np.ndarray):
        if not self.force_numpy:
            try:
                from sklearn.linear_model import LogisticRegression

                clf = LogisticRegression(C=1.0, max_iter=2000)
                clf.fit(Z, y)
                self.backend = "scikit-learn (LogisticRegression)"
                return clf.coef_.copy(), clf.intercept_.copy()
            except Exception:  # noqa: BLE001 - thiếu scikit-learn thì dùng numpy
                pass
        self.backend = "numpy (hồi quy softmax)"
        return _softmax_regression(Z, y, len(GROUPS))

    # --- suy luận ---
    def _vec(self, feats: Dict[str, Optional[float]]) -> np.ndarray:
        missing = [k for k in FACE_KEYS if feats.get(k) is None]
        if missing:
            raise ValueError(f"Thiếu chỉ số hình thái: {', '.join(missing)}")
        return np.array([float(feats[k]) for k in FACE_KEYS])

    def _sign_evidence(self, signs: Iterable[str]) -> np.ndarray:
        ev = np.zeros(len(GROUPS))
        for s in signs:
            if s in SIGN_KEYS:
                ev += SIGN_W[:, SIGN_KEYS.index(s)]
        return ev

    def predict(self, feats: Dict[str, Optional[float]], signs: Iterable[str] = ()) -> Dict[str, float]:
        z = (self._vec(feats) - self.mu) / self.sd
        logits = self.W @ z + self.b + self._sign_evidence(signs)
        p = _softmax(logits)
        return {g: float(p[i]) for i, g in enumerate(GROUPS)}

    def explain(self, feats: Dict[str, Optional[float]], signs: Iterable[str], group: str, top_k: int = 5) -> List[dict]:
        """Đặc trưng nào kéo kết quả về `group` (so với nhóm bình thường): đóng góp theo log-odds."""
        c, t = GROUPS.index(group), GROUPS.index("typical")
        x = self._vec(feats)
        z = (x - self.mu) / self.sd
        contrib = (self.W[c] - self.W[t]) * z
        items = [{"key": k, "kind": "face", "value": float(x[j]), "typical": TYPICAL[k][0],
                  "contrib": float(contrib[j])} for j, k in enumerate(FACE_KEYS)]
        for s in signs:
            if s in SIGN_KEYS:
                items.append({"key": s, "kind": "sign", "value": 1.0, "typical": None,
                              "contrib": float(SIGN_W[c, SIGN_KEYS.index(s)])})
        items.sort(key=lambda d: -abs(d["contrib"]))
        return items[:top_k]


def train_model(noise: float = 1.0, seed: int = 7, n_per_class: int = 600, force_numpy: bool = False) -> ScreeningModel:
    return ScreeningModel(noise, seed, n_per_class, force_numpy).fit()


# ----------------------------------------------------------------------------
# Tiện ích diễn giải
# ----------------------------------------------------------------------------
def band(p: float) -> str:
    return "Thấp" if p < 0.30 else ("Trung bình" if p < 0.60 else "Cao")


def ppv_example(sensitivity: float, specificity: float, prevalence: float, n: int = 10000) -> Dict[str, float]:
    """Trong n người, bao nhiêu dương tính thật / giả — minh họa vì sao sàng lọc ≠ chẩn đoán."""
    affected = n * prevalence
    tp = affected * sensitivity
    fn = affected - tp
    fp = (n - affected) * (1 - specificity)
    tn = (n - affected) - fp
    ppv = tp / (tp + fp) if tp + fp > 0 else 0.0
    return {"n": n, "affected": affected, "tp": tp, "fn": fn, "fp": fp, "tn": tn, "ppv": ppv}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Huấn luyện và đánh giá mô hình sàng lọc MÔ PHỎNG (dữ liệu tổng hợp).")
    ap.add_argument("--noise", type=float, default=1.0, help="hệ số nhân σ (biến thiên cá thể); lớn = chồng lấn nhiều")
    ap.add_argument("--n", type=int, default=600, help="số mẫu mô phỏng mỗi nhóm")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--numpy", action="store_true", help="ép dùng bản numpy thay vì scikit-learn")
    a = ap.parse_args(argv)
    m = train_model(a.noise, a.seed, a.n, a.numpy)
    print(f"Bộ huấn luyện: {m.backend} | noise={a.noise} | {a.n} mẫu/nhóm | {m.metrics['n_test']} mẫu giữ lại")
    print(f"Độ chính xác (chỉ nét mặt, dữ liệu mô phỏng): {m.metrics['accuracy']:.1%}")
    for g in GROUPS:
        print(f"  {GROUP_SHORT[g]:12s} độ nhạy {m.metrics['recall'][g]:.1%} | độ đặc hiệu {m.metrics['specificity'][g]:.1%}")
    print("Ma trận nhầm lẫn (hàng = nhóm thật, cột = nhóm dự đoán):")
    for g, row in zip(GROUPS, m.metrics["confusion"]):
        print(f"  {GROUP_SHORT[g]:12s}", row)
    print("Lưu ý: đây là mô phỏng giáo dục, không phải mô hình y khoa.")


if __name__ == "__main__":
    main()
