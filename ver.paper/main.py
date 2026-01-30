# -*- coding: utf-8 -*-
"""Demo runner for the paper implementation."""
from __future__ import annotations

from snn import EmotionVectorizer, SNN, run_pipeline


def main() -> None:
    vectorizer = EmotionVectorizer()
    snn = SNN(seed=7)

    samples = [
        "좋아, 잘했어!",
        "난 너 싫어",
        "미안해",
        "왜 답을 안해?",
    ]

    for text in samples:
        state = run_pipeline(text, vectorizer, snn)
        print(f"입력: {text}")
        print(f"현재 감정 상태 (D,S,NE,M): {state}\n")


if __name__ == "__main__":
    main()
