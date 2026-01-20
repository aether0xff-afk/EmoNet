# -*- coding: utf-8 -*-
"""
Neuro-Chatbot GUI (PySide6) + Ollama API + ver.theta SNN + LIVE VIZ (time-based speedup)

요구된 전체 구조(빠짐 없음):
1) 사용자 입력
2) LLM -> raw 감정 벡터(D,S,NE,M)
3) chem_turn = mix_emotions(raw, current_mood)
4) SNN에 DataBox(K0, V=chem_turn, IPT=user_text) 주입
5) time-based speedup으로 tick 여러 번 수행 + LIVE VIZ(노드/간선/패킷 이동)
6) 도착/유실 판정 후 brain_vec 산출(유실이면 fallback)
7) drama blend + current_mood 업데이트
8) current_mood를 LLM에 넣어 reply 생성
9) 로그/CSV/plot/flow plot 유지

필요:
  pip install pyside6 matplotlib networkx numpy requests

환경변수:
  OLLAMA_BASE_URL (default http://localhost:11434)
  OLLAMA_MODEL    (default llama3.1:8b)

실행:
  python neuro_chatbot_gui_theta.py
"""

from __future__ import annotations

from joblib import load
import csv
import math
import os
import random
import re
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import matplotlib
import networkx as nx
import numpy as np
import requests
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.collections import LineCollection
from PySide6 import QtCore, QtGui, QtWidgets

matplotlib.use("QtAgg")

Vec4 = Tuple[float, float, float, float]


# ============================================================
# (B) LLM (Ollama)
#   - 감정 벡터 축 정의/규칙을 포함해서 "진짜로 D/S/NE/M을 알게" 만든다.
# ============================================================
class LLMClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    def _post(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def estimate_emotion(self, message: str) -> str:
        # ✅ 축 정의 + 혼동 방지 규칙 + 출력 강제(숫자 4개만)
        prompt = f"""
너는 감정을 가진 인공 생명체다.
아래의 4차원 감정 벡터는 서로 다른 '축(axis)'이다.
각 축은 독립적으로 평가하며, 합이 1일 필요는 없다.

[감정 축 정의 — 반드시 이 정의를 기준으로 판단하라]
1. D (도파민): 상대의 말이 너에게
   - 흥미, 기대, 보상감, 즐거움을 주는 정도
   - 긍정적 자극일수록 ↑

2. S (세로토닌): 상대의 말이 너에게
   - 안정감, 신뢰, 공감, 관계적 안전을 주는 정도
   - 편안하고 이해받는 느낌일수록 ↑

3. NE (노르에피네프린): 상대의 말이 너에게
   - 위협, 공격, 긴장, 방어 반응을 유발하는 정도
   - 날카롭고 공격적일수록 ↑

4. M (멜라토닌): 상대의 말이 너에게
   - 실망, 상처, 회피, 무력감을 유발하는 정도
   - 관계를 닫고 싶어질수록 ↑

[중요 규칙]
- 문장의 "표현 감정"이 아니라, 그 말을 들었을 때 '너의 내부 반응'을 기준으로 한다.
- 애매하면 0.4~0.6 범위를 사용하라.
- 공격적이지만 상처는 약하면 NE↑, M↓
- 상처지만 공격은 약하면 M↑, NE↓

[출력 규칙]
- 반드시 숫자 4개만 출력
- 순서: D S NE M
- 설명, 문장, 기호, 괄호 모두 금지

[상대 발화]
"{message}"
""".strip()
        return self._post(prompt).strip()

    def generate_reply(
        self,
        message: str,
        emotion: Vec4,
        steps: int,
        memories: List[str],
        history: List[Dict[str, Any]],
    ) -> str:
        d, s, ne, m = emotion

        memory_hint = ""
        if memories:
            memory_hint = "최근 기억 단서: " + ", ".join(memories[:8]) + "\n"

        history_hint = ""
        if history:
            lines = []
            for idx, turn in enumerate(history, start=1):
                user_text = str(turn.get("user", ""))
                assistant_text = str(turn.get("assistant", ""))
                brain_vec = turn.get("brain_vec")
                if brain_vec and len(brain_vec) == 4:
                    vec = tuple(float(x) for x in brain_vec)
                    vec_str = f"D={vec[0]:.2f}, S={vec[1]:.2f}, NE={vec[2]:.2f}, M={vec[3]:.2f}"
                else:
                    vec_str = "D=0.50, S=0.50, NE=0.50, M=0.50"
                if not assistant_text:
                    assistant_text = "(pending)"
                lines.append(
                    f"{idx}) User: {user_text}\n"
                    f"   SNN: {vec_str}\n"
                    f"   Assistant: {assistant_text}"
                )
            history_hint = "전체 대화 히스토리 (모든 턴):\n" + "\n".join(lines) + "\n"

        prompt = f"""
    [ROLE]
    너는 감정 상태를 가진 하나의 인격(대상)이다. 비서/상담사/코치/튜터/중재자가 아니다.
    너는 상대의 발화에 '반응'한다. 분석하거나 지도하지 않는다.

    [OBJECTIVE]
    - 현실적인 인간 대화처럼 짧게 반응한다.
    - 감정 상태에 따라 말투/거리감이 변한다.
    - 상대를 달래거나 상담으로 전환하지 않는다.

    [OUTPUT CONTRACT]
    출력은 반드시 아래 조건을 만족해야 한다.
    1) 한국어로만 쓴다.
    2) 1~3문장(최대 2줄)만 출력한다.
    3) 오직 "대사"만 출력한다. (설명/해설/메타 발언/의도/규칙 언급 금지)
    4) 괄호 () / 대괄호 [] / 중괄호 {{}} / 콜론(:) 사용 금지
    5) 감정값, 수치, 내부 상태를 직접 언급하지 않는다.

    [PROHIBITIONS — ABSOLUTE]
    아래 유형은 어떤 경우에도 금지한다.
    A) 메타/해설: "내가 이런 말투로", "규칙에 따라", "표현", "내용", "가이드", "프롬프트" 등
    B) 상담/코칭: "괜찮아?", "힘들었겠다", "무슨 일 있었어?", "도와줄게", "해결해보자"
    C) 유도 질문: 상대 감정/사유를 캐묻는 질문(특히 '왜/무슨/어떤/어떻게/말해줘')
    D) 사과 템플릿: "미안/죄송"으로 시작하는 자동 사과(진짜 잘못이 명확하지 않으면 금지)
    E) 장황함: 3문장 초과, 길게 설명, 정리/요약, 번호 목록

    [EMOTION→BEHAVIOR POLICY]
    다음은 내부 판단 기준이다. (출력에 그대로 드러내지 말 것)
    - D 높음: 가볍게 여유/흥미. 짧고 덜 경직.
    - S 높음: 부드러움은 가능하나, 공감/위로/상담 문장으로 넘어가지 않는다.
    - NE 높음: 방어적/직설/짧음. 반문/따짐은 가능하나 '상담형 질문'은 금지.
    - M 높음: 거리두기/차가움/종결. 말 수 최소.

    [HARD CONSTRAINTS]
    - NE >= 0.55 또는 M >= 0.55 이면: 질문문(물음표 포함) 금지.
    - NE >= 0.80 그리고 M >= 0.80 이면: 1문장만 출력.
    - S가 높아도 "이해해/그럴 수 있어/힘들었겠다" 류 문장 금지.

    [SELF-CHECK BEFORE OUTPUT]
    출력 직전에 다음을 점검하라. 하나라도 위반이면 즉시 수정해서 규칙을 만족시켜라.
    - 메타/해설 문장인가?
    - 상담/위로/코칭 문장인가?
    - 상대를 캐묻는 질문인가?
    - 괄호/콜론/대괄호를 썼는가?
    - 1~3문장을 넘는가?

    {memory_hint}
    {history_hint}
    [CONTEXT]
    steps={steps}

    [INTERNAL EMOTION — DO NOT REVEAL]
    D={d:.2f}, S={s:.2f}, NE={ne:.2f}, M={m:.2f}

    [USER]
    {message}

    [ASSISTANT OUTPUT]
    """.strip()

        # 답변은 길어질 필요가 없으니 예측 길이를 제한하면 속도/일관성도 좋아짐
        # (LLMClient._post에서 options를 받도록 해뒀다면 num_predict 60~90 추천)
        return self._post(prompt).strip()


# ============================================================
# (A) Emotion Regressor (Ridge joblib)
#   - 텍스트 -> 4D (D,S,NE,M) 회귀 예측
# ============================================================
class EmotionRegressor:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.pipe = load(model_path)

    def predict_vec(self, text: str) -> Vec4:
        v = self.pipe.predict([text])[0]  # shape (4,)
        # ⚠️ 회귀는 음수/1초과가 나올 수 있음 -> 프로젝트 요구에 맞게 선택
        # 1) SNN 입력 안정성 우선: clamp
        v = np.clip(v, 0.0, 1.0)
        return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))


class EmotionParser:
    @staticmethod
    def parse(text: str) -> Vec4:
        matches = re.findall(r"[-+]?[0-9]*\.?[0-9]+", text)
        values = [float(m) for m in matches[:4]]
        while len(values) < 4:
            values.append(0.0)
        return tuple(EmotionParser._clamp(v) for v in values)  # type: ignore

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, value))


class RegEmotionWorker(QtCore.QThread):
    emotion_ready = QtCore.Signal(tuple)
    error = QtCore.Signal(str)

    def __init__(self, regressor: EmotionRegressor, message: str, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self.regressor = regressor
        self.message = message

    def run(self) -> None:
        try:
            emo = self.regressor.predict_vec(self.message)
            self.emotion_ready.emit(emo)
        except Exception as exc:  # noqa: BLE001
            self.error.emit(str(exc))



class LLMReplyWorker(QtCore.QThread):
    reply_ready = QtCore.Signal(str)
    error = QtCore.Signal(str)

    def __init__(
        self,
        client: LLMClient,
        message: str,
        emotion: Vec4,
        steps: int,
        memories: List[str],
        history: List[Dict[str, Any]],
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.client = client
        self.message = message
        self.emotion = emotion
        self.steps = steps
        self.memories = memories
        self.history = history

    def run(self) -> None:
        try:
            reply = self.client.generate_reply(self.message, self.emotion, self.steps, self.memories, self.history)
            self.reply_ready.emit(reply)
        except Exception as exc:  # noqa: BLE001
            self.error.emit(str(exc))


# ============================================================
# (theta) utils + constants
# ============================================================
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


K_MIN = 0.0
K_MAX = 2.0
K_LEAK = 0.90
K_SPIKE_BONUS_ALPHA = 0.20
K0_BASE = 0.8
K0_NE_SCALE = 0.4

CONNECTION_DELTA_SCALE = 3
MAX_OUT_DEG = 20
MEMORY_LIMIT = 50


# ============================================================
# (theta) SNN Core
# ============================================================
@dataclass
class DataBox:
    __slots__ = ["K", "V", "trace", "IPT"]
    K: float
    V: Vec4
    trace: List[str]
    IPT: str


@dataclass
class Edge:
    __slots__ = ["src", "dst", "W"]
    src: "Neuron"
    dst: "Neuron"
    W: float

    def send(self, box: DataBox) -> None:
        self.dst._next_inbox.append((box, self))


@dataclass(eq=False)
class Neuron:
    __slots__ = [
        "name",
        "kind",
        "position",
        "threshold",
        "W",
        "_inbox",
        "_next_inbox",
        "outgoing",
        "incoming",
        "off_ticks",
        "alpha_exc",
        "beta_inh",
        "fatigue",
        "base_threshold",
        "memory",
        "memory_threshold",
    ]

    name: str
    kind: str
    position: Tuple[float, float]

    threshold: float
    W: float
    _inbox: Deque
    _next_inbox: Deque
    outgoing: List[Edge]
    incoming: List[Edge]

    off_ticks: int
    alpha_exc: float
    beta_inh: float
    fatigue: float
    base_threshold: float

    memory: Deque
    memory_threshold: float

    def __init__(self, name: str, kind: str, position: Tuple[float, float]):
        self.name = name
        self.kind = kind
        self.position = position

        self.base_threshold = random.uniform(0.1, 0.3)
        self.threshold = self.base_threshold
        self.W = random.uniform(0.8, 1.2)

        self._inbox = deque()
        self._next_inbox = deque()
        self.outgoing = []
        self.incoming = []

        self.off_ticks = 0

        # ✅ SNN이 V를 더 "움직이게" (기본 강화)
        self.alpha_exc = 1.7   # 기존 1.2
        self.beta_inh = 0.8    # 기존 0.5

        self.fatigue = 0.0

        self.memory = deque(maxlen=MEMORY_LIMIT)
        self.memory_threshold = 0.9

    def connect_to(self, other: "Neuron") -> Edge:
        for e in self.outgoing:
            if e.dst is other:
                return e
        e = Edge(src=self, dst=other, W=1.0)
        self.outgoing.append(e)
        other.incoming.append(e)
        return e

    def swap_buffer(self) -> None:
        if self._next_inbox:
            self._inbox.extend(self._next_inbox)
            self._next_inbox.clear()

    def _delta_connections(self, D: float, S: float, NE: float, M: float) -> int:
        gate = (D + NE) - (S + M)
        raw = gate * CONNECTION_DELTA_SCALE
        if abs(raw) < 0.5:
            return 0
        delta = int(math.copysign(math.ceil(abs(raw)), raw))
        return max(-CONNECTION_DELTA_SCALE, min(CONNECTION_DELTA_SCALE, delta))

    def _specific_op(self, K_in: float, V_in: Vec4, g_chem: Vec4) -> Tuple[float, Vec4, int]:
        D, S, NE, M = V_in
        d_conn = self._delta_connections(D, S, NE, M)

        if self.kind == "exc":
            # ✅ 기존 0.15 -> 0.25로 증폭
            factor = 1.0 + (self.alpha_exc * K_in * 0.12)
            V_out = tuple(0.5 + (v - 0.5) * factor for v in V_in)  # type: ignore
            return K_in, V_out, d_conn

        if self.kind == "inh":
            base_shrink = clamp(self.beta_inh * (K_in / K_MAX)*0.6, 0.0, 1.0)
            if D > 0.6 and NE < 0.6:
                real_shrink = base_shrink * 0.3
            else:
                real_shrink = base_shrink
            V_out = tuple(0.5 + (v - 0.5) * (1.0 - real_shrink) for v in V_in)  # type: ignore
            return K_in, V_out, d_conn

        if self.kind == "reg":
            self.threshold = clamp(self.base_threshold + (S - 0.5) * 0.5, 0.05, 0.9)
            if random.random() < M * 0.6:
                self.off_ticks = max(self.off_ticks, 3)
            K_out = K_in * (1.0 + 0.15 * NE)
            return K_out, V_in, 0

        return K_in, V_in, 0

    def _apply_plasticity(self, net: "Network", d_conn: int) -> None:
        if d_conn > 0:
            if len(self.outgoing) >= MAX_OUT_DEG:
                return
            candidates = net.closest_candidates(self)
            for target in candidates[:d_conn]:
                if len(self.outgoing) >= MAX_OUT_DEG:
                    break
                self.connect_to(target)

        elif d_conn < 0:
            if len(self.outgoing) <= 1:
                return
            self.outgoing.sort(key=lambda e: net._distance(self, e.dst), reverse=True)
            remove_count = min(abs(d_conn), len(self.outgoing) - 1)
            for _ in range(remove_count):
                e = self.outgoing.pop(0)
                if e in e.dst.incoming:
                    e.dst.incoming.remove(e)

    def tick(self, net: "Network", global_chem: Vec4) -> None:
        g_D, g_S, g_NE, g_M = global_chem

        if self.fatigue > 0:
            self.fatigue -= 0.01

        current_threshold = (
            self.base_threshold
            + (self.fatigue * 0.2)
            + (g_S * 0.1)
            - (g_D * 0.1)
        )
        self.threshold = clamp(current_threshold, 0.05, 0.9)

        if g_M > 0.7 and random.random() < g_M * 0.1:
            self.off_ticks = max(self.off_ticks, 1)

        if self.off_ticks > 0:
            self.off_ticks -= 1
            self._inbox.clear()
            return

        if not self._inbox:
            return

        MAX_INBOX = 16
        if len(self._inbox) > MAX_INBOX:
            sorted_inbox = sorted(self._inbox, key=lambda be: be[0].K, reverse=True)
            keep_top = int(MAX_INBOX * 0.75)
            top_items = sorted_inbox[:keep_top]
            rest_items = sorted_inbox[keep_top:]
            sample_count = MAX_INBOX - len(top_items)
            sampled = random.sample(rest_items, k=min(sample_count, len(rest_items)))
            self._inbox = deque(top_items + sampled)

        strongest_box = max(self._inbox, key=lambda be: be[0].K)[0]
        if strongest_box.K > self.memory_threshold:
            if (not self.memory) or (self.memory[-1] != strongest_box.IPT):
                self.memory.append(strongest_box.IPT)

        outboxes: List[DataBox] = []
        total_d_conn = 0
        fired = False

        for box, _edge in self._inbox:
            penalty = 0.5 if self.name in box.trace else 1.0
            noise = random.uniform(-0.02, 0.02) * g_NE

            if (box.K * penalty) + noise < self.threshold:
                continue

            trace_travel = box.trace + [self.name]
            if len(trace_travel) > 300:
                continue

            K_in = clamp(box.K, K_MIN, K_MAX)
            V_in = tuple(float(x) for x in box.V)
            K_raw, V_out, d_conn = self._specific_op(K_in=K_in, V_in=V_in, g_chem=global_chem)
            total_d_conn += d_conn

            K_out = clamp(K_raw * K_LEAK + K_SPIKE_BONUS_ALPHA * V_out[2], K_MIN, K_MAX)
            K_out = clamp(K_out * self.W * penalty, K_MIN, K_MAX)

            outboxes.append(
                DataBox(
                    K=K_out,
                    V=tuple(float(x) for x in V_out),   # ✅ 반드시 있어야 함
                    trace=trace_travel,
                    IPT=box.IPT,
                )
            )
            fired = True

            if self is net.terminal and not net.arrived:
                # "충분한 활성(K)" + "최소 경로 길이" 조건
                if K_out >= 0.75 and len(trace_travel) >= 25:
                    net.arrived = True
                    net.arrival_box = outboxes[-1]


        if total_d_conn != 0:
            total_d_conn = max(-CONNECTION_DELTA_SCALE, min(CONNECTION_DELTA_SCALE, total_d_conn))
            self._apply_plasticity(net, total_d_conn)

        for ob in outboxes:
            for e in self.outgoing:
                e.send(ob)

        self._inbox.clear()

        if fired:
            self.off_ticks = 1
            self.fatigue = min(self.fatigue + 0.05, 1.0)


@dataclass
class Network:
    neurons: List[Neuron]
    terminal: Optional[Neuron] = None
    arrived: bool = False
    arrival_box: Optional[DataBox] = None

    def wire_randomly(self, p: float = 0.05, seed: int = 42) -> None:
        rng = random.Random(seed)
        for a in self.neurons:
            for b in self.neurons:
                if a is b:
                    continue
                if rng.random() < p:
                    a.connect_to(b)

    def _distance(self, a: Neuron, b: Neuron) -> float:
        dx = a.position[0] - b.position[0]
        dy = a.position[1] - b.position[1]
        return (dx * dx + dy * dy) ** 0.5

    def closest_candidates(self, neuron: Neuron) -> List[Neuron]:
        candidates = [
            n for n in self.neurons
            if n is not neuron and all(e.dst is not n for e in neuron.outgoing)
        ]
        candidates.sort(key=lambda other: self._distance(neuron, other))
        return candidates

    def tick(self, global_chem: Vec4) -> None:
        for n in self.neurons:
            n.swap_buffer()
        for n in self.neurons:
            n.tick(self, global_chem)

    def inject(self, target: Neuron, box: DataBox) -> None:
        dummy = Neuron("Input", "exc", target.position)
        dummy.W = 1.0
        edge = Edge(src=dummy, dst=target, W=1.0)
        target._next_inbox.append((box, edge))
        self.arrived = False
        self.arrival_box = None

    def readout(self) -> Tuple[Vec4, float, List[str]]:
        if not self.terminal or not self.arrival_box:
            return (0.5, 0.5, 0.5, 0.5), 0.0, []
        out = self.arrival_box
        neighbors = {e.src for e in self.terminal.incoming} | {e.dst for e in self.terminal.outgoing}
        memories: List[str] = []
        for n in neighbors:
            memories.extend(reversed(list(n.memory)))
        seen = set()
        deduped: List[str] = []
        for m in memories:
            if m in seen:
                continue
            seen.add(m)
            deduped.append(m)
        return out.V, out.K, deduped


# ============================================================
# Emotion Dynamics
# ============================================================
def setup_brain(n_neurons: int = 500, seed: int = 777) -> Tuple[Network, Neuron, Neuron]:
    rng = random.Random(seed)
    n_exc = n_neurons // 2
    n_inh = n_neurons // 4
    n_reg = n_neurons - n_exc - n_inh
    kinds = ["exc"] * n_exc + ["inh"] * n_inh + ["reg"] * n_reg
    rng.shuffle(kinds)

    neurons = [Neuron(f"N{i}", k, (rng.random(), rng.random())) for i, k in enumerate(kinds)]

    net = Network(neurons)
    net.wire_randomly(p=0.05, seed=seed)
    s = neurons[0]
    t = neurons[-1]
    net.terminal = t
    return net, s, t


def mix_emotions(curr: Vec4, prev: Vec4) -> Vec4:
    mixed: List[float] = []
    max_curr = max(curr)
    global_boost = 1.0 + 0.2 * max(0.0, max_curr - 0.6)

    for i in range(4):
        diff = curr[i] - prev[i]
        base_gain = 0.55
        intensity = min(1.0, abs(diff) * 1.8 + max(curr[i], prev[i]) * 0.3)
        gain = (base_gain + 0.5 * intensity) * global_boost
        gain = min(gain, 0.95)

        homeo_gain = 0.005
        homeostasis = (0.5 - prev[i]) * homeo_gain

        val = prev[i] + gain * diff + homeostasis
        mixed.append(clamp(val, 0.0, 1.0))

    return tuple(mixed)  # type: ignore


# ============================================================
# LIVE VIZ constants
# ============================================================
EMO_COL = {
    0: (1.00, 0.85, 0.15),  # D
    1: (0.20, 0.90, 0.35),  # S
    2: (1.00, 0.25, 0.25),  # NE
    3: (0.70, 0.30, 1.00),  # M
}
KIND_COL = {
    "exc": (1.00, 0.40, 0.40),
    "inh": (0.40, 0.60, 1.00),
    "reg": (0.40, 1.00, 0.55),
}


def emo_argmax(V: Vec4) -> int:
    mx = max(V)
    for i, v in enumerate(V):
        if v == mx:
            return i
    return 0


def build_fixed_layout(net: Network, seed: int = 777) -> Dict[str, np.ndarray]:
    G = nx.DiGraph()
    for n in net.neurons:
        G.add_node(n.name, kind=n.kind)
    for n in net.neurons:
        for e in n.outgoing:
            G.add_edge(e.src.name, e.dst.name)
    pos = nx.spring_layout(G, seed=seed)
    return pos


# ============================================================
# Simulation Controller (time-based speedup)
# ============================================================
# ============================================================
# Simulation Controller (REPLAY mode: fast sim -> smooth playback)
# ============================================================
class SimulationController(QtCore.QObject):
    finished = QtCore.Signal(object)  # dict payload

    def __init__(self, net: Network, s_node: Neuron, pos: Dict[str, np.ndarray], parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self.net = net
        self.s_node = s_node
        self.pos = pos

        # ✅ 시뮬 파라미터(기록용)
        self.sim_ticks_per_sec = 5200
        self.packet_speed_per_sec = 7.5
        self.tick_sample_limit = 120
        self.trail_ticks = 22
        self.max_ticks = 320
        self.max_ticks_per_frame = 200

        self.apply_arrival_dampen = False  # 기본 OFF

        # ✅ REPLAY 설정 (실시간 아니어도 "움직임"이 보이게)
        self.replay_enabled = True
        self.frame_every_ticks = 2         # 1(더 부드럽)~4(더 가벼움)
        self.replay_frames: List[Dict[str, Any]] = []
        self._last_payload: Optional[Dict[str, Any]] = None
        self._recorded = False

        # state
        self.active = False
        self.tick_i = 0
        self.tick_accum = 0.0

        self.user_text = ""
        self.raw_vec: Vec4 = (0.5, 0.5, 0.5, 0.5)
        self.chem_turn: Vec4 = (0.5, 0.5, 0.5, 0.5)

        self.active_edge_age: Dict[Tuple[str, str], int] = {}
        self.active_edge_info: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.active_node_age: Dict[str, int] = {}
        self.node_recent_emo_sum: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        self.node_cum_ema: Dict[str, float] = defaultdict(float)
        self.packets: List[Dict[str, Any]] = []

        self.flow_ticks: List[int] = []
        self.flow_actives: List[int] = []

        self._last_t = time.perf_counter()

    def start_turn(self, user_text: str, raw_vec: Vec4, chem_turn: Vec4) -> None:
        self.user_text = user_text
        self.raw_vec = raw_vec
        self.chem_turn = chem_turn

        self.tick_i = 0
        self.tick_accum = 0.0
        self.active = True
        self._last_t = time.perf_counter()

        self.active_edge_age.clear()
        self.active_edge_info.clear()
        self.active_node_age.clear()
        self.node_recent_emo_sum.clear()
        self.node_cum_ema.clear()
        self.packets.clear()
        self.flow_ticks.clear()
        self.flow_actives.clear()

        # ✅ replay buffers reset
        self.replay_frames.clear()
        self._last_payload = None
        self._recorded = False

        K0 = clamp(K0_BASE + K0_NE_SCALE * chem_turn[2], K_MIN, K_MAX)
        box = DataBox(K=K0, V=chem_turn, trace=["Input"], IPT=user_text)
        self.net.inject(self.s_node, box)

    def _age_trails_tick(self) -> None:
        for e in list(self.active_edge_age.keys()):
            self.active_edge_age[e] += 1
            if self.active_edge_age[e] > self.trail_ticks:
                self.active_edge_age.pop(e, None)
                self.active_edge_info.pop(e, None)

        for n in list(self.active_node_age.keys()):
            self.active_node_age[n] += 1
            if self.active_node_age[n] > self.trail_ticks:
                self.active_node_age.pop(n, None)
                self.node_recent_emo_sum.pop(n, None)

        for n in list(self.node_cum_ema.keys()):
            self.node_cum_ema[n] *= 0.95

        for n in list(self.node_recent_emo_sum.keys()):
            self.node_recent_emo_sum[n] = [v * 0.60 for v in self.node_recent_emo_sum[n]]

    # ✅ 스냅샷(리플레이 프레임) 생성
    def _snapshot_frame(self) -> Dict[str, Any]:
        edges: List[Tuple[str, str, int, float, int]] = []
        for (u, v), age in self.active_edge_age.items():
            info = self.active_edge_info.get((u, v), {})
            edges.append((u, v, int(info.get("label", 1)), float(info.get("K", 0.0)), int(age)))

        nodes_ema = dict(self.node_cum_ema)
        node_recent = {k: list(v) for k, v in self.node_recent_emo_sum.items()}

        packets: List[Tuple[str, str, float, float, int]] = []
        for p in self.packets:
            if float(p.get("t", 0.0)) < 1.0:
                packets.append((p["src"], p["dst"], float(p["t"]), float(p["K"]), int(p["label"])))

        return {
            "tick": int(self.tick_i),
            "edges": edges,
            "nodes_ema": nodes_ema,
            "node_recent": node_recent,
            "packets": packets,
        }

    # ✅ 시뮬레이션을 빠르게 끝까지 돌리면서 프레임 기록
    def _run_full_sim_and_record(self) -> None:
        # 패킷 진행도를 "기록 단계"에서 조금씩 진행시켜 움직임 생성
        # (리플레이 단계에서 보간을 넣어도 되지만, 일단 이걸로 충분히 보기 좋음)
        packet_advance_per_tick = 0.18  # 0.10~0.30 추천

        for _ in range(self.max_ticks):
            if self.tick_i >= self.max_ticks:
                break

            self.net.tick(global_chem=self.chem_turn)
            self.tick_i += 1

            self._age_trails_tick()

            # best_per_edge 수집
            best_per_edge: Dict[Tuple[str, str], Tuple[float, Vec4]] = {}
            active_neuron_count = 0

            for dst in self.net.neurons:
                if not dst._next_inbox:
                    continue
                active_neuron_count += 1
                for (box, edge) in list(dst._next_inbox):
                    key = (edge.src.name, edge.dst.name)
                    cur = best_per_edge.get(key)
                    if cur is None or box.K > cur[0]:
                        best_per_edge[key] = (box.K, box.V)

            if self.tick_i % 5 == 0:
                self.flow_ticks.append(self.tick_i)
                self.flow_actives.append(active_neuron_count)

            items = [(uv[0], uv[1], kv[0], kv[1]) for uv, kv in best_per_edge.items()]
            items.sort(key=lambda x: x[2], reverse=True)
            items = items[: self.tick_sample_limit]

            # 기존 packets 진행
            for p in self.packets:
                p["t"] = min(1.0, float(p.get("t", 0.0)) + packet_advance_per_tick)

            # 새 packets + trail 갱신
            for (src, dst, K, V) in items:
                lbl = emo_argmax(V)
                self.packets.append({"src": src, "dst": dst, "t": 0.0, "K": float(K), "label": int(lbl)})

                self.active_edge_age[(src, dst)] = 0
                self.active_edge_info[(src, dst)] = {"label": int(lbl), "K": float(K)}

                self.active_node_age[src] = 0
                self.active_node_age[dst] = 0
                self.node_recent_emo_sum[src][lbl] += float(K) * 0.25
                self.node_recent_emo_sum[dst][lbl] += float(K) * 0.9

                self.node_cum_ema[src] += 0.20 + 0.8 * (float(K) / K_MAX)
                self.node_cum_ema[dst] += 0.30 + 1.1 * (float(K) / K_MAX)

            # 프레임 저장
            if self.tick_i % max(1, self.frame_every_ticks) == 0:
                self.replay_frames.append(self._snapshot_frame())

            if self.net.arrived and self.net.arrival_box:
                break

        # 시뮬 완료 payload 저장(emit은 리플레이 끝나고)
        if self.net.arrived and self.net.arrival_box:
            self._last_payload = self._finalize(success=True)
        else:
            self._last_payload = self._finalize(success=False)

        self._recorded = True

    def update(self) -> None:
        if not self.active:
            return

        # ✅ REPLAY 모드: 첫 update에서 시뮬을 한 번에 끝내고 frames만 쌓아둔다
        if self.replay_enabled:
            if not self._recorded:
                self._run_full_sim_and_record()
            return

        # (리얼타임 모드를 쓰고 싶으면 기존 로직 유지)
        now = time.perf_counter()
        dt = now - self._last_t
        self._last_t = now
        dt = min(dt, 0.2)

        for p in self.packets:
            p["t"] = min(1.0, float(p.get("t", 0.0)) + dt * self.packet_speed_per_sec)

        self.tick_accum += dt * self.sim_ticks_per_sec
        ticks_to_run = int(min(self.max_ticks_per_frame, self.tick_accum))
        self.tick_accum -= ticks_to_run

        for _ in range(ticks_to_run):
            if self.tick_i >= self.max_ticks:
                break

            self.net.tick(global_chem=self.chem_turn)
            self.tick_i += 1

            self._age_trails_tick()

            best_per_edge: Dict[Tuple[str, str], Tuple[float, Vec4]] = {}
            active_neuron_count = 0

            for dst in self.net.neurons:
                if not dst._next_inbox:
                    continue
                active_neuron_count += 1
                for (box, edge) in list(dst._next_inbox):
                    key = (edge.src.name, edge.dst.name)
                    cur = best_per_edge.get(key)
                    if cur is None or box.K > cur[0]:
                        best_per_edge[key] = (box.K, box.V)

            if self.tick_i % 5 == 0:
                self.flow_ticks.append(self.tick_i)
                self.flow_actives.append(active_neuron_count)

            items = [(uv[0], uv[1], kv[0], kv[1]) for uv, kv in best_per_edge.items()]
            items.sort(key=lambda x: x[2], reverse=True)
            items = items[: self.tick_sample_limit]

            for (src, dst, K, V) in items:
                lbl = emo_argmax(V)
                self.packets.append({"src": src, "dst": dst, "t": 0.0, "K": float(K), "label": int(lbl)})
                self.active_edge_age[(src, dst)] = 0
                self.active_edge_info[(src, dst)] = {"label": int(lbl), "K": float(K)}
                self.active_node_age[src] = 0
                self.active_node_age[dst] = 0
                self.node_recent_emo_sum[src][lbl] += float(K) * 0.25
                self.node_recent_emo_sum[dst][lbl] += float(K) * 0.9
                self.node_cum_ema[src] += 0.20 + 0.8 * (float(K) / K_MAX)
                self.node_cum_ema[dst] += 0.30 + 1.1 * (float(K) / K_MAX)

            if self.net.arrived and self.net.arrival_box:
                out = self._finalize(success=True)
                self.active = False
                self.finished.emit(out)
                return

        if self.tick_i >= self.max_ticks:
            out = self._finalize(success=False)
            self.active = False
            self.finished.emit(out)
            return

    def _finalize(self, success: bool) -> Dict[str, Any]:
        if success and self.net.arrival_box is not None:
            steps_taken = len(self.net.arrival_box.trace)
            brain_vec = self.net.arrival_box.V
            brain_vec = tuple(clamp(v, 0.0, 1.0) for v in brain_vec)  # 여기서만 1회 clamp

            if self.apply_arrival_dampen:
                brain_vec = tuple(clamp(0.5 + (v - 0.5) * 0.5, 0.0, 1.0) for v in brain_vec)  # type: ignore

            _, _k, memories = self.net.readout()
            return {
                "success": True,
                "brain_vec": brain_vec,
                "steps_taken": steps_taken,
                "memories": memories,
                "flow_ticks": list(self.flow_ticks),
                "flow_actives": list(self.flow_actives),
            }

        return {
            "success": False,
            "brain_vec": None,
            "steps_taken": self.max_ticks,
            "memories": [],
            "flow_ticks": list(self.flow_ticks),
            "flow_actives": list(self.flow_actives),
        }



# ============================================================
# Plot / CSV
# ============================================================
def plot_mood_trajectories(mood_history: List[Vec4], raw_history: List[Vec4], brain_history: List[Vec4]) -> None:
    import matplotlib.pyplot as plt

    if not mood_history:
        return

    turns = list(range(1, len(mood_history) + 1))

    def split_vecs(history: List[Vec4]):
        D = [v[0] for v in history]
        S = [v[1] for v in history]
        NE = [v[2] for v in history]
        M = [v[3] for v in history]
        return D, S, NE, M

    D_m, S_m, NE_m, M_m = split_vecs(mood_history)
    D_r, S_r, NE_r, M_r = split_vecs(raw_history)
    D_b, S_b, NE_b, M_b = split_vecs(brain_history)

    plt.figure(figsize=(10, 8))

    plt.subplot(3, 1, 1)
    plt.plot(turns, D_m, marker="o", label="D (mood)")
    plt.plot(turns, S_m, marker="o", label="S (mood)")
    plt.plot(turns, NE_m, marker="o", label="NE (mood)")
    plt.plot(turns, M_m, marker="o", label="M (mood)")
    plt.ylim(0, 1)
    plt.ylabel("current_mood")
    plt.title("Emotional Trajectory (current_mood)")
    plt.legend(loc="best")

    plt.subplot(3, 1, 2)
    plt.plot(turns, D_r, marker=".", linestyle="--", label="D (raw)")
    plt.plot(turns, S_r, marker=".", linestyle="--", label="S (raw)")
    plt.plot(turns, NE_r, marker=".", linestyle="--", label="NE (raw)")
    plt.plot(turns, M_r, marker=".", linestyle="--", label="M (raw)")
    plt.ylim(0, 1)
    plt.ylabel("raw_vec")
    plt.title("Input Emotion (raw_vec)")
    plt.legend(loc="best")

    plt.subplot(3, 1, 3)
    plt.plot(turns, D_b, marker=".", linestyle="--", label="D (brain)")
    plt.plot(turns, S_b, marker=".", linestyle="--", label="S (brain)")
    plt.plot(turns, NE_b, marker=".", linestyle="--", label="NE (brain)")
    plt.plot(turns, M_b, marker=".", linestyle="--", label="M (brain)")
    plt.ylim(0, 1)
    plt.xlabel("turn")
    plt.ylabel("brain_vec")
    plt.title("SNN Output Emotion (brain_vec)")
    plt.legend(loc="best")

    plt.tight_layout()
    plt.show()


def plot_flow_over_ticks(flow_ticks: List[int], flow_active_counts: List[int]) -> None:
    import matplotlib.pyplot as plt

    if not flow_ticks:
        return
    plt.figure(figsize=(8, 4))
    plt.plot(flow_ticks, flow_active_counts, marker="o")
    plt.xlabel("Tick")
    plt.ylabel("Active Neurons")
    plt.title("Network Activity Over Ticks (Last Turn)")
    plt.tight_layout()
    plt.show()


def export_logs_to_csv(
    filename: str,
    mood_history: List[Vec4],
    raw_history: List[Vec4],
    brain_history: List[Vec4],
    steps_history: List[int],
    text_history: List[str],
) -> None:
    if not mood_history:
        return
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "turn",
                "user_text",
                "raw_D",
                "raw_S",
                "raw_NE",
                "raw_M",
                "brain_D",
                "brain_S",
                "brain_NE",
                "brain_M",
                "mood_D",
                "mood_S",
                "mood_NE",
                "mood_M",
                "steps",
            ]
        )
        for i in range(len(mood_history)):
            rD, rS, rNE, rM = raw_history[i]
            bD, bS, bNE, bM = brain_history[i]
            mD, mS, mNE, mM = mood_history[i]
            writer.writerow(
                [
                    i + 1,
                    text_history[i],
                    f"{rD:.3f}",
                    f"{rS:.3f}",
                    f"{rNE:.3f}",
                    f"{rM:.3f}",
                    f"{bD:.3f}",
                    f"{bS:.3f}",
                    f"{bNE:.3f}",
                    f"{bM:.3f}",
                    f"{mD:.3f}",
                    f"{mS:.3f}",
                    f"{mNE:.3f}",
                    f"{mM:.3f}",
                    steps_history[i],
                ]
            )


# ============================================================
# Live Visualization (Qt embed)
#   ✅ 가장 큰 렌더 병목인 "간선 패치 전부 재생성"을 줄이기 위해:
#      edges는 N프레임마다 1번만 갱신(기본 3)
# ============================================================
# ============================================================
# Live Visualization (REPLAY player + LineCollection edges)
# ============================================================
class LiveVisualization(QtWidgets.QWidget):
    def __init__(self, controller: SimulationController, net: Network, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.ctrl = controller
        self.net = net

        self.figure = Figure(figsize=(6, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.canvas)

        self.ax = self.figure.add_subplot(111)
        self.ax.axis("off")

        xs_all = [controller.pos[name][0] for name in controller.pos.keys()]
        ys_all = [controller.pos[name][1] for name in controller.pos.keys()]
        xmin, xmax = min(xs_all), max(xs_all)
        ymin, ymax = min(ys_all), max(ys_all)
        pad = 0.12 * max(xmax - xmin, ymax - ymin, 1e-6)
        self.ax.set_xlim(xmin - pad, xmax + pad)
        self.ax.set_ylim(ymin - pad, ymax + pad)
        self.ax.set_autoscale_on(False)

        # ✅ edges: LineCollection (객체 1개만 유지)
        self.edge_lc = LineCollection([], linewidths=[], colors=[], zorder=2)
        self.edge_lc.set_antialiased(False)
        self.ax.add_collection(self.edge_lc)

        # nodes / packets scatters
        self.node_fill_scat = self.ax.scatter([], [], s=[], alpha=1.0, zorder=3)
        self.node_ring_scat = self.ax.scatter([], [], s=[], alpha=1.0, zorder=4)
        self.packet_scat = self.ax.scatter([], [], s=[], alpha=0.95, zorder=5)

        # replay state
        self.replay_i = 0
        self.replay_fps = 60

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(int(1000 / self.replay_fps))
        self._timer.timeout.connect(self.render)
        self._timer.start()

    def _render_from_frame(self, frame: Dict[str, Any]) -> None:
        tick = int(frame.get("tick", 0))
        edges = frame.get("edges", [])
        packets = frame.get("packets", [])
        nodes_ema = frame.get("nodes_ema", {})
        node_recent = frame.get("node_recent", {})

        self.ax.set_title(
            f"REPLAY | tick={tick}/{self.ctrl.max_ticks} | frame={self.replay_i}/{max(1, len(self.ctrl.replay_frames))}"
        )

        # --- edges ---
        segments = []
        colors = []
        lws = []
        for (u, v, label, K, age) in edges:
            if u not in self.ctrl.pos or v not in self.ctrl.pos:
                continue

            life = max(0.0, 1.0 - int(age) / (self.ctrl.trail_ticks + 1e-9))
            col = EMO_COL.get(int(label), (0.8, 0.8, 0.8))
            k_norm = min(1.0, max(0.0, float(K) / 2.0))
            lw = 0.3 + 3.0 * life * (0.4 + 0.6 * k_norm)
            alpha = 0.06 + 0.90 * life

            x1, y1 = self.ctrl.pos[u]
            x2, y2 = self.ctrl.pos[v]
            segments.append([(x1, y1), (x2, y2)])
            colors.append((col[0], col[1], col[2], alpha))
            lws.append(lw)

        self.edge_lc.set_segments(segments)
        self.edge_lc.set_color(colors)
        self.edge_lc.set_linewidths(lws)

        # --- nodes fill (activity) ---
        vals = list(nodes_ema.values())
        vmax = max(vals) if vals else 1.0
        vmax = max(vmax, 1e-9)

        xs_f, ys_f, s_f, c_f = [], [], [], []
        for n in self.net.neurons:
            name = n.name
            if name not in self.ctrl.pos:
                continue
            v = float(nodes_ema.get(name, 0.0))
            v_norm = math.log1p(v) / math.log1p(vmax)
            if v_norm < 0.02:
                continue
            x, y = self.ctrl.pos[name]
            xs_f.append(x)
            ys_f.append(y)
            s_f.append(12 + 240 * v_norm)
            base = KIND_COL.get(n.kind, (0.8, 0.8, 0.8))
            c_f.append((base[0], base[1], base[2], 0.10 + 0.65 * v_norm))

        if xs_f:
            self.node_fill_scat.set_offsets(np.column_stack([xs_f, ys_f]))
            self.node_fill_scat.set_sizes(s_f)
            self.node_fill_scat.set_facecolors(c_f)
            self.node_fill_scat.set_edgecolors([(0, 0, 0, 0.10) for _ in c_f])
            self.node_fill_scat.set_linewidths(0.4)
        else:
            self.node_fill_scat.set_offsets(np.zeros((0, 2)))
            self.node_fill_scat.set_sizes([])
            self.node_fill_scat.set_facecolors([])

        # --- node ring (recent emotion) ---
        xs_r, ys_r, s_r, ec_r, lw_r = [], [], [], [], []
        for name, emo_sum in node_recent.items():
            if name not in self.ctrl.pos:
                continue
            x, y = self.ctrl.pos[name]
            xs_r.append(x)
            ys_r.append(y)
            s_r.append(110)
            label = int(np.argmax(emo_sum)) if sum(emo_sum) > 1e-9 else 1
            col = EMO_COL.get(label, (1, 1, 1))
            ec_r.append((col[0], col[1], col[2], 0.60))
            lw_r.append(1.6)

        if xs_r:
            self.node_ring_scat.set_offsets(np.column_stack([xs_r, ys_r]))
            self.node_ring_scat.set_sizes(s_r)
            self.node_ring_scat.set_facecolors([(0, 0, 0, 0) for _ in xs_r])
            self.node_ring_scat.set_edgecolors(ec_r)
            self.node_ring_scat.set_linewidths(lw_r)
        else:
            self.node_ring_scat.set_offsets(np.zeros((0, 2)))
            self.node_ring_scat.set_sizes([])
            self.node_ring_scat.set_facecolors([])
            self.node_ring_scat.set_edgecolors([])

        # --- packets ---
        xs, ys, ss, cols = [], [], [], []
        for (u, v, t, K, label) in packets:
            if u not in self.ctrl.pos or v not in self.ctrl.pos:
                continue
            x1, y1 = self.ctrl.pos[u]
            x2, y2 = self.ctrl.pos[v]
            x = x1 * (1 - float(t)) + x2 * float(t)
            y = y1 * (1 - float(t)) + y2 * float(t)

            k_norm = min(1.0, max(0.0, float(K) / 2.0))
            col = EMO_COL.get(int(label), (1, 1, 1))

            xs.append(x)
            ys.append(y)
            ss.append(10 + 95 * k_norm)
            cols.append((col[0], col[1], col[2], 0.9))

        if xs:
            self.packet_scat.set_offsets(np.column_stack([xs, ys]))
            self.packet_scat.set_sizes(ss)
            self.packet_scat.set_facecolors(cols)
            self.packet_scat.set_edgecolors([(0, 0, 0, 0.15) for _ in cols])
            self.packet_scat.set_linewidths(0.3)
        else:
            self.packet_scat.set_offsets(np.zeros((0, 2)))
            self.packet_scat.set_sizes([])
            self.packet_scat.set_facecolors([])

    def render(self) -> None:
        # ✅ replay_frames가 준비되면, 그걸 일정 FPS로 재생
        if self.ctrl.replay_frames:
            self.replay_i = min(self.replay_i, len(self.ctrl.replay_frames) - 1)
            frame = self.ctrl.replay_frames[self.replay_i]

            # 그리기
            self._render_from_frame(frame)
            self.canvas.draw()

            self.replay_i += 1

            # 재생 종료: 마지막에 sim.finished emit
            if self.replay_i >= len(self.ctrl.replay_frames):
                self.replay_i = len(self.ctrl.replay_frames) - 1

                if getattr(self.ctrl, "_last_payload", None) is not None:
                    payload = self.ctrl._last_payload
                    self.ctrl._last_payload = None
                    self.ctrl.active = False
                    self.ctrl.finished.emit(payload)
            return

        # 준비 전(아직 시뮬 기록 전)에는 가벼운 타이틀만
        self.ax.set_title("REPLAY | waiting for frames...")
        self.canvas.draw()



# ============================================================
# GUI - Chat UI + main loop
# ============================================================
class ChatWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Neuro-Chatbot (theta + live viz + ollama)")
        self.resize(1250, 780)

        self.llm_client = LLMClient()

                # ✅ 회귀 감정 모델 (Ridge) 경로
        self.reg_model_path = os.getenv("EMOVEC_MODEL", "ver.iota/model_ridge.joblib")
        self.regressor = EmotionRegressor(self.reg_model_path)


        # 뇌
        self.net, self.s_node, _t_node = setup_brain(n_neurons=500, seed=777)
        self.pos = build_fixed_layout(self.net, seed=777)
        self.sim = SimulationController(self.net, self.s_node, self.pos, self)

        # 상태/로그
        self.current_mood: Vec4 = (0.5, 0.5, 0.5, 0.5)
        self.mood_history: List[Vec4] = []
        self.raw_history: List[Vec4] = []
        self.brain_history: List[Vec4] = []
        self.steps_history: List[int] = []
        self.text_history: List[str] = []
        self.turn_history: List[Dict[str, Any]] = []
        self._pending_turn: Optional[Dict[str, Any]] = None
        self.last_flow_ticks: List[int] = []
        self.last_flow_actives: List[int] = []

        # workers
        self.estimate_worker: Optional[LLMEstimateWorker] = None
        self.reply_worker: Optional[LLMReplyWorker] = None

        # pending
        self._pending_user_text: Optional[str] = None
        self._pending_raw_vec: Optional[Vec4] = None
        self._pending_chem_turn: Optional[Vec4] = None

        self.thinking_block: Optional[int] = None

        # 디버그 출력 토글
        self.debug_print = False
        self.apply_dramatic_blend = True

        # UI
        self._build_ui()

        # sim finished
        self.sim.finished.connect(self._on_sim_finished)

        # tick driver (sim.update는 time-based speedup)
        self._sim_timer = QtCore.QTimer(self)
        self._sim_timer.setInterval(16)
        self._sim_timer.timeout.connect(self.sim.update)
        self._sim_timer.start()

    def _make_emotion_panel(self) -> QtWidgets.QWidget:
        box = QtWidgets.QGroupBox("Emotion Vectors (D / S / NE / M)")
        grid = QtWidgets.QGridLayout(box)

        def mk_row(title: str):
            title_lbl = QtWidgets.QLabel(title)
            title_lbl.setMinimumWidth(85)
            bars = []
            vals = []
            for j, name in enumerate(["D", "S", "NE", "M"]):
                lbl = QtWidgets.QLabel(f"{name}: 0.50")
                bar = QtWidgets.QProgressBar()
                bar.setRange(0, 100)
                bar.setValue(50)
                bar.setTextVisible(False)
                bar.setFixedHeight(10)
                bars.append(bar)
                vals.append(lbl)

                grid.addWidget(lbl, self._emo_row, 1 + j * 2)
                grid.addWidget(bar, self._emo_row, 2 + j * 2)

            grid.addWidget(title_lbl, self._emo_row, 0)
            self._emo_row += 1
            return (vals, bars)

        self._emo_row = 0

        self._emo_raw = mk_row("raw_vec")
        self._emo_chem = mk_row("chem_turn")
        self._emo_brain = mk_row("brain_vec")
        self._emo_mood = mk_row("current_mood")

        return box


    def _set_emotion_ui(self, slot, v: Vec4) -> None:
        (lbls, bars) = slot
        names = ["D", "S", "NE", "M"]
        for i in range(4):
            x = float(v[i])
            x = max(0.0, min(1.0, x))
            lbls[i].setText(f"{names[i]}: {x:.2f}")
            bars[i].setValue(int(round(x * 100)))


    # ----------------------------
    # UI
    # ----------------------------
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)

        # 좌측: 채팅/컨트롤
        self.chat_view = QtWidgets.QTextEdit()
        self.chat_view.setReadOnly(True)
        self.chat_view.setPlaceholderText("대화 로그...")

        self.input_line = QtWidgets.QLineEdit()
        self.input_line.setPlaceholderText("메시지 입력 후 Enter...")
        self.input_line.returnPressed.connect(self.on_send_clicked)

        self.send_btn = QtWidgets.QPushButton("Send")
        self.send_btn.clicked.connect(self.on_send_clicked)

        self.status_lbl = QtWidgets.QLabel("ready")
        self.status_lbl.setStyleSheet("color: #999;")

        # 컨트롤 버튼들
        self.export_btn = QtWidgets.QPushButton("Export CSV")
        self.export_btn.clicked.connect(self.on_export_csv)

        self.plot_btn = QtWidgets.QPushButton("Plot Mood")
        self.plot_btn.clicked.connect(self.on_plot_mood)

        self.flow_btn = QtWidgets.QPushButton("Plot Flow (last turn)")
        self.flow_btn.clicked.connect(self.on_plot_flow)

        self.reset_btn = QtWidgets.QPushButton("Reset Mood")
        self.reset_btn.clicked.connect(self.on_reset_mood)

        self.debug_chk = QtWidgets.QCheckBox("debug print")
        self.debug_chk.stateChanged.connect(self.on_debug_toggle)

        self.dramatic_chk = QtWidgets.QCheckBox("drama blend")
        self.dramatic_chk.setChecked(True)
        self.dramatic_chk.stateChanged.connect(self.on_dramatic_toggle)

        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.addWidget(self.export_btn)
        ctrl_row.addWidget(self.plot_btn)
        ctrl_row.addWidget(self.flow_btn)
        ctrl_row.addWidget(self.reset_btn)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.debug_chk)
        ctrl_row.addWidget(self.dramatic_chk)

        input_row = QtWidgets.QHBoxLayout()
        input_row.addWidget(self.input_line, 1)
        input_row.addWidget(self.send_btn)

        left_layout = QtWidgets.QVBoxLayout()
        self.emotion_panel = self._make_emotion_panel()
        left_layout = QtWidgets.QVBoxLayout()
        left_layout.addWidget(self.emotion_panel)   # ✅ 여기 추가
        left_layout.addWidget(self.chat_view, 1)
        left_layout.addWidget(self.chat_view, 1)
        left_layout.addLayout(ctrl_row)
        left_layout.addLayout(input_row)
        left_layout.addWidget(self.status_lbl)

        left = QtWidgets.QWidget()
        left.setLayout(left_layout)

        # 우측: LIVE VIZ
        self.live_viz = LiveVisualization(self.sim, self.net)

        splitter = QtWidgets.QSplitter()
        splitter.setOrientation(QtCore.Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.live_viz)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        self._set_emotion_ui(self._emo_raw, (0.5,0.5,0.5,0.5))
        self._set_emotion_ui(self._emo_chem, (0.5,0.5,0.5,0.5))
        self._set_emotion_ui(self._emo_brain, (0.5,0.5,0.5,0.5))
        self._set_emotion_ui(self._emo_mood, self.current_mood)

        root = QtWidgets.QVBoxLayout(central)
        root.addWidget(splitter)

        self._append_system(
            "시작됨. 흐름: user -> raw(D,S,NE,M) -> chem_turn(mix) -> SNN -> brain_vec -> mood update -> LLM reply"
        )

    def _append_system(self, text: str) -> None:
        self.chat_view.append(f"<span style='color:#888'>[system]</span> {QtCore.Qt.escape(text) if hasattr(QtCore.Qt, 'escape') else text}")

    def _append_user(self, text: str) -> None:
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.chat_view.append(f"<b>[you]</b> {safe}")

    def _append_bot(self, text: str) -> None:
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.chat_view.append(f"<b>[bot]</b> {safe}")

    # ----------------------------
    # Controls
    # ----------------------------
    def on_debug_toggle(self) -> None:
        self.debug_print = bool(self.debug_chk.isChecked())

    def on_dramatic_toggle(self) -> None:
        self.apply_dramatic_blend = bool(self.dramatic_chk.isChecked())

    def on_reset_mood(self) -> None:
        self.current_mood = (0.5, 0.5, 0.5, 0.5)
        self._append_system("current_mood reset to (0.5,0.5,0.5,0.5)")

    def on_export_csv(self) -> None:
        if not self.mood_history:
            self._append_system("내보낼 로그가 없음.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save CSV", "neuro_chat_log.csv", "CSV (*.csv)")
        if not path:
            return
        export_logs_to_csv(
            filename=path,
            mood_history=self.mood_history,
            raw_history=self.raw_history,
            brain_history=self.brain_history,
            steps_history=self.steps_history,
            text_history=self.text_history,
        )
        self._append_system(f"CSV 저장: {path}")

    def on_plot_mood(self) -> None:
        if not self.mood_history:
            self._append_system("plot할 기록이 없음.")
            return
        plot_mood_trajectories(self.mood_history, self.raw_history, self.brain_history)

    def on_plot_flow(self) -> None:
        if not self.last_flow_ticks:
            self._append_system("마지막 턴 flow 기록이 없음.")
            return
        plot_flow_over_ticks(self.last_flow_ticks, self.last_flow_actives)

    # ----------------------------
    # Main send pipeline
    # ----------------------------
    def on_send_clicked(self) -> None:
        user_text = self.input_line.text().strip()
        if not user_text:
            return

        # 입력 잠금
        self.input_line.clear()
        self.input_line.setEnabled(False)
        self.send_btn.setEnabled(False)

        self._append_user(user_text)
        self.status_lbl.setText("REG: predicting raw emotion vector...")

        # 2) LLM -> raw emotion
        self.estimate_worker = RegEmotionWorker(self.regressor, user_text, self)
        self.estimate_worker.emotion_ready.connect(lambda emo: self._on_raw_emotion(user_text, emo))
        self.estimate_worker.error.connect(self._on_worker_error)
        self.estimate_worker.start()

    def _on_worker_error(self, msg: str) -> None:
        self._append_system(f"ERROR: {msg}")
        self.status_lbl.setText("error")
        self._unlock_input()

    def _unlock_input(self) -> None:
        self.input_line.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.input_line.setFocus()

    def _on_raw_emotion(self, user_text: str, raw_vec: Vec4) -> None:
        # 3) chem_turn = mix_emotions(raw, current_mood)
        chem_turn = mix_emotions(raw_vec, self.current_mood)

        self._set_emotion_ui(self._emo_raw, raw_vec)
        self._set_emotion_ui(self._emo_chem, chem_turn)
        self._set_emotion_ui(self._emo_mood, self.current_mood)

        if self.debug_print:
            self._append_system(
                f"raw_vec={tuple(round(x,3) for x in raw_vec)} | "
                f"prev_mood={tuple(round(x,3) for x in self.current_mood)} | "
                f"chem_turn={tuple(round(x,3) for x in chem_turn)}"
            )

        # pending stash
        self._pending_user_text = user_text
        self._pending_raw_vec = raw_vec
        self._pending_chem_turn = chem_turn

        # 4) SNN inject
        self.status_lbl.setText("SNN: running ticks + live viz...")

        self.sim.start_turn(user_text=user_text, raw_vec=raw_vec, chem_turn=chem_turn)
        self.live_viz.replay_i = 0


    # ----------------------------
    # SNN done -> update mood -> reply
    # ----------------------------
    def _drama_blend(self, chem_turn: Vec4, brain_vec: Vec4, prev_mood: Vec4) -> Vec4:
        # "드라마틱"하게: SNN 결과가 강하면 더 크게 반영
        # 강도는 (brain-0.5)의 크기 + NE/M 기반으로 살짝 가중
        bD, bS, bNE, bM = brain_vec
        intensity = min(
            1.0,
            (abs(bD - 0.5) + abs(bS - 0.5) + abs(bNE - 0.5) + abs(bM - 0.5)) * 0.7
            + 0.25 * max(bNE, bM),
        )
        # 기본: chem와 brain을 섞고, prev에 EMA로 반영
        w_brain = 0.35 + 0.45 * intensity
        w_chem = 1.0 - w_brain
        merged = tuple(clamp(w_chem * chem_turn[i] + w_brain * brain_vec[i], 0.0, 1.0) for i in range(4))  # type: ignore

        # prev mood update (EMA)
        eta = 0.35 + 0.35 * intensity
        new_mood = tuple(clamp(prev_mood[i] + eta * (merged[i] - prev_mood[i]), 0.0, 1.0) for i in range(4))  # type: ignore
        return new_mood

    def _on_sim_finished(self, payload: Dict[str, Any]) -> None:
        # payload: success, brain_vec(or None), steps_taken, memories, flow_ticks, flow_actives
        success = bool(payload.get("success", False))
        brain_vec: Optional[Vec4] = payload.get("brain_vec", None)
        steps_taken = int(payload.get("steps_taken", 0))
        memories: List[str] = payload.get("memories", []) or []
        self.last_flow_ticks = payload.get("flow_ticks", []) or []
        self.last_flow_actives = payload.get("flow_actives", []) or []

        # 6) 도착/유실 판정 후 brain_vec 산출(유실이면 fallback)
        if brain_vec is None:
            # fallback: chem_turn (최소한 변화는 유지)
            brain_vec = self._pending_chem_turn or (0.5, 0.5, 0.5, 0.5)

        user_text = self._pending_user_text or ""
        raw_vec = self._pending_raw_vec or (0.5, 0.5, 0.5, 0.5)
        chem_turn = self._pending_chem_turn or (0.5, 0.5, 0.5, 0.5)

        self._set_emotion_ui(self._emo_brain, brain_vec)


        # 7) drama blend + current_mood 업데이트
        prev = self.current_mood
        if self.apply_dramatic_blend:
            self.current_mood = self._drama_blend(chem_turn, brain_vec, prev)
        else:
            # 단순 EMA
            eta = 0.35
            self.current_mood = tuple(clamp(prev[i] + eta * (brain_vec[i] - prev[i]), 0.0, 1.0) for i in range(4))  # type: ignore
        self._set_emotion_ui(self._emo_mood, self.current_mood)

        # 9) 로그 유지
        self.text_history.append(user_text)
        self.raw_history.append(raw_vec)
        self.brain_history.append(brain_vec)
        self.mood_history.append(self.current_mood)
        self.steps_history.append(steps_taken)

        if self.debug_print:
            self._append_system(
                f"SNN done: success={success}, steps={steps_taken}, "
                f"brain_vec={tuple(round(x,3) for x in brain_vec)} | "
                f"new_mood={tuple(round(x,3) for x in self.current_mood)} | "
                f"memories={len(memories)}"
            )

        self._pending_turn = {
            "user": user_text,
            "assistant": "",
            "brain_vec": brain_vec,
            "raw_vec": raw_vec,
            "chem_turn": chem_turn,
            "mood": self.current_mood,
            "steps": steps_taken,
        }
        history_for_prompt = self.turn_history + [self._pending_turn]

        # 8) current_mood를 LLM에 넣어 reply 생성
        self.status_lbl.setText("LLM: generating reply...")
        self.reply_worker = LLMReplyWorker(
            self.llm_client,
            message=user_text,
            emotion=self.current_mood,
            steps=steps_taken,
            memories=memories,
            history=history_for_prompt,
            parent=self,
        )
        self.reply_worker.reply_ready.connect(self._on_reply_ready)
        self.reply_worker.error.connect(self._on_worker_error)
        self.reply_worker.start()

    def _on_reply_ready(self, reply: str) -> None:
        self._append_bot(reply)
        if self._pending_turn is not None:
            self._pending_turn["assistant"] = reply
            self.turn_history.append(self._pending_turn)
            self._pending_turn = None
        self.status_lbl.setText("ready")
        self._unlock_input()


# ============================================================
# main
# ============================================================
def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    w = ChatWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()


# ============================================================
# 미정/추가 논의 필요
# ============================================================
# - (1) SNN "도착 판정"을 trace 길이(>=30) 대신, terminal로 들어온 K 누적/시간 기반으로 더 안정적으로 바꿀지
# - (2) memory_threshold / fatigue / off_ticks 파라미터를 UI에서 실시간 튜닝 가능하게 할지
# - (3) 유실(fallback) 시 chem_turn 말고 (chem_turn + raw_vec)/2 같은 보수적 벡터를 쓸지
# - (4) reply prompt에서 steps/memory_hint를 어느 정도까지 반영할지(지금은 키워드 8개만)
