"""Tạo ảnh mẫu SƠ ĐỒ (synthetic) để thử ứng dụng hoặc làm bài tập trên lớp.

    python make_samples.py --out samples --n 3 --seed 11

Mỗi ảnh là một khuôn mặt sơ đồ sinh từ một hồ sơ tham chiếu mô phỏng (không phải người thật).
Tên tệp đánh số trung tính (mau_01.png …) để giáo viên cho học sinh «đoán nhóm» rồi đối chiếu
`manifest.csv` (đáp án + giá trị tham số). Mỗi mẫu có thêm bản `_diem_moc.png` vẽ điểm mốc và đường đo.
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Optional, Sequence

import numpy as np

from screening_model import FACE_KEYS, GROUP_NAMES, GROUPS, sample_face_params
from vision_features import compute_features
from visuals import FaceParams, build_face, render_face


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Tạo ảnh mẫu sơ đồ (synthetic) cho ứng dụng KHTN 9.")
    ap.add_argument("--out", default="samples", help="thư mục xuất ảnh")
    ap.add_argument("--n", type=int, default=3, help="số ảnh cho mỗi hồ sơ")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--noise", type=float, default=1.0, help="hệ số nhân biến thiên cá thể (× σ)")
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    jobs = [g for g in GROUPS for _ in range(a.n)]
    rng.shuffle(jobs)

    rows = []
    for i, group in enumerate(jobs, start=1):
        params = sample_face_params(group, rng, a.noise)
        face = build_face(FaceParams(**params, asym=float(rng.uniform(0.0, 0.4))))
        name = f"mau_{i:02d}.png"
        render_face(face).save(os.path.join(a.out, name))
        render_face(face, overlay=True).save(os.path.join(a.out, name.replace(".png", "_diem_moc.png")))
        feats = compute_features(face.landmarks)
        rows.append({"tep": name, "ho_so_tham_chieu": GROUP_NAMES[group],
                     **{k: round(feats[k], 4) for k in FACE_KEYS}, "do_lech_truc_mat_%": round(feats["asym_index"], 3)})

    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Đã tạo {len(rows)} ảnh mẫu (+ bản điểm mốc) và manifest.csv trong '{a.out}/'.")


if __name__ == "__main__":
    main()
