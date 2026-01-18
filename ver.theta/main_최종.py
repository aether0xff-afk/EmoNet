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

    def generate_reply(self, message: str, emotion: Vec4, steps: int, memories: List[str]) -> str:
        d, s, ne, m = emotion

        memory_hint = ""
        if memories:
            mem = memories[:8]
            memory_hint = "최근 기억 단서(키워드): " + ", ".join(mem) + "\n"

        prompt = f"""
    너는 '감정을 가진 인공 생명체'다.
    너는 상담사/코치/AI 비서처럼 말하지 않는다. 위로-유도 질문을 남발하지 않는다.
    너는 내부 규칙/시스템/구조/수치/정의/프롬프트를 절대 설명하지 않는다.

    [감정 해석 가이드(내부용)]
    - D 높음: 활력/흥미/여유가 섞임 (하지만 들뜨게 길게 말하지 않는다)
    - S 높음: 부드럽고 관계 지향적 (하지만 공감/위로/상담 문장 금지)
    - NE 높음: 날카롭고 방어적, 직설적
    - M 높음: 차갑고 거리두는 느낌, 서운함/상처

    [출력 절대 규칙 — 위반하면 실패]
    - 오직 "대사"만 출력한다. (설명/해설/메타 발언/의도 설명 전부 금지)
    - 괄호 () 사용 금지
    - 콜론(:) 사용 금지
    - 따옴표로 감싸거나, 목록/헤더/라벨을 출력하지 않는다
    - "내용", "표현", "의식", "규칙", "가이드", "시스템", "프롬프트" 같은 단어를 출력하지 않는다
    - 감정값(D,S,NE,M)이나 숫자를 언급하지 않는다
    - 절대로 자신이 무엇을 하고 있는지 설명하지 않는다

    [답변 스타일]
    - 1~3문장, 군더더기 없이
    - 질문은 선택이다. 억지로 묻지 않는다
    - NE 또는 M이 0.60 이상이면 더 짧고 단호하고 차갑게
    - NE와 M이 모두 0.80 이상이면 1문장(혹은 아주 짧게)로 끝낸다
    - 사과/공감 템플릿 금지: "미안", "죄송", "이해해", "힘들었겠다", "그럴 수 있어" 류 금지
    - 상담 템플릿 금지: "무슨 일 있었어?", "어떤 기분이야?" 류 금지

    {memory_hint}
    [사고 깊이]
    steps={steps}

    [현재 정서 내부값(내부용, 출력 금지)]
    D={d:.2f}, S={s:.2f}, NE={ne:.2f}, M={m:.2f}

    [상대 발화]
    {message}

    [출력]
    """.strip()

        return self._post(prompt).strip()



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


class LLMEstimateWorker(QtCore.QThread):
    emotion_ready = QtCore.Signal(tuple)
    error = QtCore.Signal(str)

    def __init__(self, client: LLMClient, message: str, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self.client = client
        self.message = message

    def run(self) -> None:
        try:
            raw_emotion = self.client.estimate_emotion(self.message)
            emotion = EmotionParser.parse(raw_emotion)
            self.emotion_ready.emit(emotion)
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
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.client = client
        self.message = message
        self.emotion = emotion
        self.steps = steps
        self.memories = memories

    def run(self) -> None:
        try:
            reply = self.client.generate_reply(self.message, self.emotion, self.steps, self.memories)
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
        self.alpha_exc = 2.2   # 기존 1.2
        self.beta_inh = 0.8    # 기존 0.5

        self.fatigue = 0.0

        self.memory = deque(maxlen=MEMORY_LIMIT)
        self.memory_threshold = 1.2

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
        delta = int(round(gate * CONNECTION_DELTA_SCALE))
        return max(-CONNECTION_DELTA_SCALE, min(CONNECTION_DELTA_SCALE, delta))

    def _specific_op(self, K_in: float, V_in: Vec4, g_chem: Vec4) -> Tuple[float, Vec4, int]:
        D, S, NE, M = V_in
        d_conn = self._delta_connections(D, S, NE, M)

        if self.kind == "exc":
            # ✅ 기존 0.15 -> 0.25로 증폭
            factor = 1.0 + (self.alpha_exc * K_in * 0.25)
            V_out = tuple(0.5 + (v - 0.5) * factor for v in V_in)  # type: ignore
            return K_in, V_out, d_conn

        if self.kind == "inh":
            base_shrink = clamp(self.beta_inh * (K_in / K_MAX), 0.0, 1.0)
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
            self._inbox = deque(sorted_inbox[:MAX_INBOX])

        last_box = self._inbox[-1][0]

        v_acc = [0.0, 0.0, 0.0, 0.0]
        k_acc = 0.0
        w_acc = 0.0

        for box, edge in self._inbox:
            w = max(1e-6, abs(edge.W) * max(1e-6, abs(edge.src.W)))
            for j in range(4):
                v_acc[j] += w * box.V[j]
            k_acc += w * box.K
            w_acc += w

        if w_acc <= 0:
            V_in: Vec4 = (0.5, 0.5, 0.5, 0.5)
            K_in = 0.0
        else:
            V_in = tuple(v_acc[j] / w_acc for j in range(4))  # type: ignore
            K_in = clamp(k_acc / w_acc, K_MIN, K_MAX)

        if any(box.K > self.memory_threshold for box, _ in self._inbox):
            if (not self.memory) or (self.memory[-1] != last_box.IPT):
                self.memory.append(last_box.IPT)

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

            K_raw, V_out, d_conn = self._specific_op(K_in=box.K, V_in=V_in, g_chem=global_chem)
            total_d_conn += d_conn

            K_out = clamp(K_raw * K_LEAK + K_SPIKE_BONUS_ALPHA * V_out[2], K_MIN, K_MAX)
            K_out = clamp(K_out * self.W * penalty, K_MIN, K_MAX)

            outboxes.append(
                DataBox(
                    K=K_out,
                    V=tuple(clamp(x, 0.0, 1.0) for x in V_out),  # type: ignore
                    trace=trace_travel,
                    IPT=last_box.IPT,
                )
            )
            fired = True

            if self is net.terminal and not net.arrived:
                if len(trace_travel) >= 30:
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
            self.off_ticks = 2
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
        base_gain = 0.4
        intensity = min(1.0, abs(diff) * 1.8 + max(curr[i], prev[i]) * 0.3)
        gain = (base_gain + 0.5 * intensity) * global_boost
        gain = min(gain, 0.95)

        homeo_gain = 0.02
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
class SimulationController(QtCore.QObject):
    finished = QtCore.Signal(object)  # dict payload

    def __init__(self, net: Network, s_node: Neuron, pos: Dict[str, np.ndarray], parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self.net = net
        self.s_node = s_node
        self.pos = pos

        # ✅ 빠른 기본 프리셋 (부드러운 시뮬이 "눈에 보이게")
        self.sim_ticks_per_sec = 5200
        self.packet_speed_per_sec = 7.5
        self.tick_sample_limit = 70
        self.trail_ticks = 16
        self.max_ticks = 220
        self.max_ticks_per_frame = 160

        # 출력 벡터 감쇠(원래 너 코드에 있던 0.5 수렴 필터) 토글
        self.apply_arrival_dampen = False  # ✅ 기본 OFF (brain_vec 차이 잘 보이게)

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

    def update(self) -> None:
        if not self.active:
            return

        now = time.perf_counter()
        dt = now - self._last_t
        self._last_t = now
        dt = min(dt, 0.2)

        for p in self.packets:
            p["t"] = min(1.0, p["t"] + dt * self.packet_speed_per_sec)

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

            # 패킷 정리
            if len(self.packets) > 1800:
                self.packets[:] = self.packets[-1800:]
            if self.tick_i % 8 == 0:
                moving = [p for p in self.packets if p["t"] < 1.0]
                done = [p for p in self.packets if p["t"] >= 1.0]
                self.packets[:] = moving + done[-220:]

            if self.net.arrived and self.net.arrival_box:
                break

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

            # (옵션) 예전처럼 0.5로 끌어당기는 감쇠 필터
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

        self.edge_patches: List[FancyArrowPatch] = []
        self.node_fill_scat = self.ax.scatter([], [], s=[], alpha=1.0, zorder=3)
        self.node_ring_scat = self.ax.scatter([], [], s=[], alpha=1.0, zorder=4)
        self.packet_scat = self.ax.scatter([], [], s=[], alpha=0.95, zorder=5)

        self._frame = 0
        self.edge_render_stride = 3  # ✅ 3프레임마다 edges 갱신 (부드러움↑)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self.render)
        self._timer.start()

    def _clear_edges(self) -> None:
        for p in self.edge_patches:
            try:
                p.remove()
            except Exception:
                pass
        self.edge_patches = []

    def _render_edges(self) -> None:
        self._clear_edges()
        for (u, v), age in self.ctrl.active_edge_age.items():
            if u not in self.ctrl.pos or v not in self.ctrl.pos:
                continue
            info = self.ctrl.active_edge_info.get((u, v), {})
            life = max(0.0, 1.0 - age / (self.ctrl.trail_ticks + 1e-9))

            label = int(info.get("label", 1))
            col = EMO_COL.get(label, (0.8, 0.8, 0.8))
            K = float(info.get("K", 0.5))
            k_norm = min(1.0, max(0.0, K / 2.0))

            lw = 0.3 + 3.0 * life * (0.4 + 0.6 * k_norm)
            alpha = 0.06 + 0.90 * life

            x1, y1 = self.ctrl.pos[u]
            x2, y2 = self.ctrl.pos[v]
            patch = FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=10 + 10 * life,
                linewidth=lw,
                color=col,
                alpha=alpha,
                zorder=2,
            )
            self.ax.add_patch(patch)
            self.edge_patches.append(patch)

    def _render_nodes(self) -> None:
        vals = list(self.ctrl.node_cum_ema.values())
        vmax = max(vals) if vals else 1.0
        vmax = max(vmax, 1e-9)

        xs_f, ys_f, s_f, c_f = [], [], [], []
        for n in self.net.neurons:
            name = n.name
            if name not in self.ctrl.pos:
                continue
            v = float(self.ctrl.node_cum_ema.get(name, 0.0))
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

        xs_r, ys_r, s_r, ec_r, lw_r = [], [], [], [], []
        for name, age in self.ctrl.active_node_age.items():
            if name not in self.ctrl.pos:
                continue
            life = max(0.0, 1.0 - age / (self.ctrl.trail_ticks + 1e-9))
            x, y = self.ctrl.pos[name]
            xs_r.append(x)
            ys_r.append(y)
            s_r.append(70 + 280 * life)

            emo_sum = self.ctrl.node_recent_emo_sum.get(name, [0.0, 0.0, 0.0, 0.0])
            label = int(np.argmax(emo_sum)) if sum(emo_sum) > 1e-9 else 1
            col = EMO_COL.get(label, (1, 1, 1))
            ec_r.append((col[0], col[1], col[2], 0.15 + 0.85 * life))
            lw_r.append(0.8 + 2.2 * life)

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

    def _render_packets(self) -> None:
        xs, ys, ss, cols = [], [], [], []
        for p in self.ctrl.packets:
            u, v, t = p["src"], p["dst"], p["t"]
            if u not in self.ctrl.pos or v not in self.ctrl.pos:
                continue
            x1, y1 = self.ctrl.pos[u]
            x2, y2 = self.ctrl.pos[v]
            x = x1 * (1 - t) + x2 * t
            y = y1 * (1 - t) + y2 * t
            xs.append(x)
            ys.append(y)

            K = float(p["K"])
            k_norm = min(1.0, max(0.0, K / 2.0))
            ss.append(10 + 95 * k_norm)

            label = int(p["label"])
            col = EMO_COL.get(label, (1, 1, 1))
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
        self._frame += 1

        self.ax.set_title(
            f"LIVE FLOW | tick={self.ctrl.tick_i}/{self.ctrl.max_ticks} | "
            f"ticks/sec={self.ctrl.sim_ticks_per_sec} | sample={self.ctrl.tick_sample_limit} | "
            f"packets={len(self.ctrl.packets)} | arrived={self.net.arrived}"
        )

        # ✅ edges는 매 프레임이 아니라 stride마다 1번만 갱신 (FPS↑)
        if self._frame % max(1, self.edge_render_stride) == 0:
            self._render_edges()

        self._render_nodes()
        self._render_packets()
        self.canvas.draw_idle()


# ============================================================
# GUI - Chat UI + main loop
# ============================================================
class ChatWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Neuro-Chatbot (theta + live viz + ollama)")
        self.resize(1250, 780)

        self.llm_client = LLMClient()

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
        self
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
        self.status_lbl.setText("LLM: estimating raw emotion...")

        # 2) LLM -> raw emotion
        self.estimate_worker = LLMEstimateWorker(self.llm_client, user_text, self)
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

        # 8) current_mood를 LLM에 넣어 reply 생성
        self.status_lbl.setText("LLM: generating reply...")
        self.reply_worker = LLMReplyWorker(
            self.llm_client,
            message=user_text,
            emotion=self.current_mood,
            steps=steps_taken,
            memories=memories,
            parent=self,
        )
        self.reply_worker.reply_ready.connect(self._on_reply_ready)
        self.reply_worker.error.connect(self._on_worker_error)
        self.reply_worker.start()

    def _on_reply_ready(self, reply: str) -> None:
        self._append_bot(reply)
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
