# -*- coding: utf-8 -*-
"""
Ridge 회귀 EmoVec 테스트
- best_model.joblib 로드
- 텍스트 입력 → 4D 감정 벡터 출력
"""

from joblib import load
import numpy as np

# ===============================
# 1. 모델 경로 (네 out_dir에 맞게 수정)
# ===============================
MODEL_PATH = "ver.iota/model_ridge.joblib"

# ===============================
# 2. 테스트 문장
# ===============================
TEST_TEXTS = [
    "일이 왜 이렇게 끝이 없지? 화가 난다.",
    "요즘 회사 생활이 편하고 좋아서 마음이 놓여.",
    "면접에서 예상치 못한 질문이 나와서 당황했어.",
    "취업이 안 돼서 미래가 너무 불안해."
]

# ===============================
# 3. 모델 로드
# ===============================
pipe = load(MODEL_PATH)

# ===============================
# 4. 예측 (회귀 출력)
# ===============================
vecs = pipe.predict(TEST_TEXTS)  # shape: (N, 4)

# ===============================
# 5. 출력
# ===============================
KEYS = ["dim1", "dim2", "dim3", "dim4"]  # 의미 이름은 네가 나중에 정의

for text, v in zip(TEST_TEXTS, vecs):
    print("=" * 60)
    print(f"TEXT: {text}")
    print("VECTOR:")
    for k, x in zip(KEYS, v):
        print(f"  {k}: {x:.4f}")
