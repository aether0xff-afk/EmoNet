# -*- coding: utf-8 -*-
"""
Neuro-Chatbot GUI (PySide6) + Ollama API + ver.theta SNN + LIVE VIZ (time-based speedup)
- GUI/시각화/Ollama 호출 스타일: 첫 코드 기반
- 메인 프로세스/뇌 시뮬레이션/플라스티시티/메모리/K dynamics/로그/플롯: 두 번째 코드 기능 전부 이식

필요:
  pip install pyside6 matplotlib networkx numpy requests

실행:
  set OLLAMA_BASE_URL=http://localhost:11434
  set OLLAMA_MODEL=llama3.1:8b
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
# (B) LLM (Ollama) - 첫 코드 스타일 유지
# ============================================================
class LLMClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_MODEL", "llama3")

    def _post(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def estimate_emotion(self, message: str) -> str:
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
    - 문장의 "표현 감정"이 아니라, 그 말을 들었을 때
    '너의 내부 반응'을 기준으로 한다.
    - 애매하면 0.4~0.6 범위를 사용하라.
    - 공격적이지만 상처는 안 되면 NE↑, M↓
    - 상처지만 공격은 아니면 M↑, NE↓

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
    중요: 너는 상담사/코치/AI 비서처럼 말하지 않는다. 위로-유도 질문을 남발하지 않는다.
    중요: 내부 구조, 시스템, 수치, 규칙을 설명하지 않는다. (감정값 언급 금지)

    [감정 해석 가이드]
- D 높음: 말에 활력/흥미/여유가 섞임
- S 높음: 말이 부드럽고 관계 지향적
- NE 높음: 말이 날카롭고 방어적
- M 높음: 말이 차갑고 거리두는 느낌

    [현재 정서 상태(내부값)]
    D={d:.2f}, S={s:.2f}, NE={ne:.2f}, M={m:.2f}
    사고 깊이 steps={steps}

    [연기 규칙]
    - 답변은 1~3문장. 군더더기 없이.
    - 상대가 공격적이면, 너도 '상처/짜증/방어/거리두기'가 자연스럽게 드러나야 한다.
    - NE 또는 M이 0.60 이상이면: 더 직설적이고 차갑고 단호하게, 서운함이 보이게 답한다.
    - D 또는 S가 0.60 이상이면: 부드럽고 따뜻하게, 하지만 너무 상담사 같지 않게.
    - "그런 말씀인지 모르겠는데요", "혹시 무슨 일 있었나요?" 같은 상담 문장 금지.
    - 마지막에 반문/질문을 꼭 넣을 필요 없다. (질문 강박 금지)

    {memory_hint}
    [상대 발화]
    "{message}"

    위 조건을 모두 만족하는 '대화 답변'만 출력해라.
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
# (theta) Core utils + K dynamics (원 코드 유지)
# ============================================================
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# K dynamics (ver.theta style)
K_MIN = 0.0
K_MAX = 2.0
K_LEAK = 0.90
K_SPIKE_BONUS_ALPHA = 0.20
K0_BASE = 0.8
K0_NE_SCALE = 0.4

# Plasticity: connection delta (ver.theta style)
CONNECTION_DELTA_SCALE = 3
MAX_OUT_DEG = 20

# Memory
MEMORY_LIMIT = 50


# ============================================================
# (theta) SNN Core (원 코드 기능 유지)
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

<<<<<<< Updated upstream
    def _init_graph(self, node_count: int) -> None:
        self.graph.clear()
        self.positions.clear()
        self.node_types.clear()
        self.node_activity.clear()
        angle_step = 2 * 3.14159 / node_count
        for i in range(node_count):
            angle = angle_step * i
            x = 0.5 + 0.4 * (1 + random.uniform(-0.05, 0.05)) * math.cos(angle)
            y = 0.5 + 0.4 * (1 + random.uniform(-0.05, 0.05)) * math.sin(angle)
            self.graph.add_node(i)
            self.positions[i] = (x, y)
            self.node_types[i] = random.choice(["exc", "inh", "reg"])
            self.node_activity[i] = 0.2
        for i in range(node_count):
            for j in range(node_count):
                if i != j and random.random() < 0.2:
                    self.graph.add_edge(i, j, weight=random.uniform(0.5, 1.5))
=======
    def send(self, box: DataBox) -> None:
        self.dst._next_inbox.append((box, self))
>>>>>>> Stashed changes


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
        self.alpha_exc = 2.2
        self.beta_inh = 0.8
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
            factor = 1.0 + (self.alpha_exc * K_in * 0.15)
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
# Emotion Dynamics (원 코드 유지)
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
# LIVE VIZ (theta time-based) - FuncAnimation 대신 Qt 타이머로 이식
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


class SimulationController(QtCore.QObject):
    """
    - time-based speedup tick
    - packet interpolation dt 기반
    - trails/flow stats 유지
    - arrived 체크/brain_vec 산출까지 담당
    """

    finished = QtCore.Signal(object)  # payload dict

    def __init__(self, net: Network, s_node: Neuron, pos: Dict[str, np.ndarray], parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self.net = net
        self.s_node = s_node
        self.pos = pos

        # knobs (원 코드 기능 유지, GUI에서 바꿀 수 있게)
        self.sim_ticks_per_sec = 4200
        self.packet_speed_per_sec = 6.0
        self.tick_sample_limit = 60
        self.trail_ticks = 18
        self.max_ticks = 200
        self.max_ticks_per_frame = 140

        # state
        self.active = False
        self.tick_i = 0
        self.tick_accum = 0.0
        self.user_text = ""
        self.raw_vec: Vec4 = (0.5, 0.5, 0.5, 0.5)
        self.chem_turn: Vec4 = (0.5, 0.5, 0.5, 0.5)

        # trails & viz state (원 코드 기능 이식)
        self.max_age = max(1, self.trail_ticks)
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

        # trails 리셋(원 코드처럼 turn마다 새롭게 본다고 가정)
        self.active_edge_age.clear()
        self.active_edge_info.clear()
        self.active_node_age.clear()
        self.node_recent_emo_sum.clear()
        self.node_cum_ema.clear()
        self.packets.clear()
        self.flow_ticks.clear()
        self.flow_actives.clear()

        # inject (원 코드 그대로)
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

        # 패킷 이동 (dt 기반)
        for p in self.packets:
            p["t"] = min(1.0, p["t"] + dt * self.packet_speed_per_sec)

        # 이번 프레임 tick 계산 (time-based speedup)
        self.tick_accum += dt * self.sim_ticks_per_sec
        ticks_to_run = int(min(self.max_ticks_per_frame, self.tick_accum))
        self.tick_accum -= ticks_to_run

        for _ in range(ticks_to_run):
            if self.tick_i >= self.max_ticks:
                break

            self.net.tick(global_chem=self.chem_turn)
            self.tick_i += 1

            # 잔상 tick 기반 aging
            self._age_trails_tick()

            # tick에서 발생한 흐름 수집(_next_inbox)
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

            # 패킷 정리(원 코드 유지)
            if len(self.packets) > 1800:
                self.packets[:] = self.packets[-1800:]
            if self.tick_i % 8 == 0:
                moving = [p for p in self.packets if p["t"] < 1.0]
                done = [p for p in self.packets if p["t"] >= 1.0]
                self.packets[:] = moving + done[-220:]

            # 도착 체크
            if self.net.arrived and self.net.arrival_box:
                break

        # 종료 조건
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
            #brain_vec = tuple(clamp(0.5 + (v - 0.5) * 0.5, 0.0, 1.0) for v in brain_vec)  # type: ignore
            _, _k, memories = self.net.readout()
            return {
                "success": True,
                "brain_vec": brain_vec,
                "steps_taken": steps_taken,
                "memories": memories,
                "flow_ticks": list(self.flow_ticks),
                "flow_actives": list(self.flow_actives),
            }

        # 유실 fallback (원 코드 유지)
        return {
            "success": False,
            "brain_vec": None,
            "steps_taken": self.max_ticks,
            "memories": [],
            "flow_ticks": list(self.flow_ticks),
            "flow_actives": list(self.flow_actives),
        }


# ============================================================
# Plot / CSV (원 코드 기능 유지)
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

<<<<<<< Updated upstream
    def tick(self, dt: float) -> None:
        speed = 0.6
        new_boxes: List[DataBox] = []
        for box in self.data_boxes:
            box.progress += dt * speed
            if box.progress >= 1.0:
                _, dst = box.edge
                self.node_activity[dst] = min(1.5, self.node_activity[dst] + box.k * 0.2)
                for nxt in self.graph.successors(dst):
                    new_boxes.append(
                        DataBox(edge=(dst, nxt), progress=0.0, k=box.k * 0.9, emotion=box.emotion)
                    )
            else:
                new_boxes.append(box)
        for node in self.node_activity:
            self.node_activity[node] *= 0.98
        self.data_boxes = new_boxes


class SNNWorker(QtCore.QThread):
    def __init__(self, engine: SNNEngine, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.running = True
        self.tick_interval = 1.0 / 120.0

    def run(self) -> None:
        last = time.perf_counter()
        accumulator = 0.0
        while self.running:
            now = time.perf_counter()
            dt = now - last
            last = now
            accumulator += dt
            while accumulator >= self.tick_interval:
                self.engine.tick(self.tick_interval)
                accumulator -= self.tick_interval
            if accumulator < self.tick_interval:
                self.msleep(1)

    def stop(self) -> None:
        self.running = False

=======
>>>>>>> Stashed changes

# ============================================================
# (D) Live Visualization Widget (Qt 내 임베드)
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
<<<<<<< Updated upstream
        self.axes = self.figure.add_subplot(111)
        self.axes.set_axis_off()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.render)
        self.timer.start()

    def render(self) -> None:
        self.axes.clear()
        self.axes.set_axis_off()
        nodes = list(self.engine.graph.nodes)
        pos = self.engine.positions
        node_colors = []
        node_sizes = []
        for node in nodes:
            kind = self.engine.node_types[node]
            if kind == "exc":
                node_colors.append("#ff6b6b")
            elif kind == "inh":
                node_colors.append("#4dabf7")
            else:
                node_colors.append("#ffd43b")
            node_sizes.append(300 + self.engine.node_activity[node] * 300)
        nx.draw_networkx_nodes(
            self.engine.graph,
            pos,
            node_color=node_colors,
            node_size=node_sizes,
            ax=self.axes,
        )
        edge_colors = []
        for u, v in self.engine.graph.edges:
            weight = self.engine.graph[u][v]["weight"]
            intensity = max(0.2, min(1.0, weight / 1.5))
            edge_colors.append((0.2, 0.2, 0.2, intensity))
        nx.draw_networkx_edges(
            self.engine.graph,
            pos,
            edge_color=edge_colors,
            arrows=False,
            ax=self.axes,
        )
        for box in self.engine.data_boxes:
            start = pos[box.edge[0]]
            end = pos[box.edge[1]]
            x = start[0] + (end[0] - start[0]) * box.progress
            y = start[1] + (end[1] - start[1]) * box.progress
            color = emotion_color(box.emotion)
            size = 30 + box.k * 40
            self.axes.scatter([x], [y], s=size, c=[color], alpha=0.9)
=======

        self.ax = self.figure.add_subplot(111)
        self.ax.axis("off")

        # 축 고정(원 코드: autoscale 방지)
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
        # 누적 fill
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

        # 최근 ring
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
        # 시뮬 진행 상태도 title에 유지(원 코드 느낌)
        self.ax.set_title(
            f"LIVE FLOW (Qt time-based) | tick={self.ctrl.tick_i}/{self.ctrl.max_ticks} | "
            f"ticks/sec={self.ctrl.sim_ticks_per_sec} | packets={len(self.ctrl.packets)} | arrived={self.net.arrived}"
        )
        self._render_edges()
        self._render_nodes()
        self._render_packets()
>>>>>>> Stashed changes
        self.canvas.draw_idle()


# ============================================================
# (A) GUI - Chat UI + main loop 통합
# ============================================================
class ChatWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Neuro-Chatbot (theta + live viz + ollama)")
        self.resize(1200, 760)

        # LLM
        self.llm_client = LLMClient()

        # theta brain
        self.net, self.s_node, self.t_node = setup_brain(n_neurons=500, seed=777)
        self.pos = build_fixed_layout(self.net, seed=777)

        # sim controller (Qt 타이머에서 update)
        self.sim = SimulationController(self.net, self.s_node, self.pos, self)

        # mood state & logs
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

        # turn state
        self._pending_user_text: Optional[str] = None
        self._pending_raw_vec: Optional[Vec4] = None
        self._pending_chem_turn: Optional[Vec4] = None

        self.thinking_block: Optional[int] = None

        # UI
        self._build_ui()

        # sim timer
        self._sim_timer = QtCore.QTimer(self)
        self._sim_timer.setInterval(16)
        self._sim_timer.timeout.connect(self._on_sim_timer)
        self._sim_timer.start()

        # sim finished signal
        self.sim.finished.connect(self._on_sim_finished)

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        # LEFT
        left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_panel)

        self.chat_log = QtWidgets.QTextEdit()
        self.chat_log.setReadOnly(True)
        left_layout.addWidget(self.chat_log)

        input_row = QtWidgets.QHBoxLayout()
        self.input_box = QtWidgets.QLineEdit()
        self.input_box.returnPressed.connect(self.on_send)
        send_button = QtWidgets.QPushButton("Send")
        send_button.clicked.connect(self.on_send)
        input_row.addWidget(self.input_box)
        input_row.addWidget(send_button)
        left_layout.addLayout(input_row)

        # sliders (첫 코드 기능 유지: 감정 벡터를 슬라이더로 표시/수동조절)
        slider_group = QtWidgets.QGroupBox("Emotion Vector (current_mood)")
        slider_layout = QtWidgets.QGridLayout(slider_group)
        self.sliders: Dict[str, QtWidgets.QSlider] = {}
        for idx, key in enumerate(["D", "S", "NE", "M"]):
            label = QtWidgets.QLabel(key)
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(self.current_mood[idx] * 100))
            slider.valueChanged.connect(self.on_slider_change)
            self.sliders[key] = slider
            slider_layout.addWidget(label, idx, 0)
            slider_layout.addWidget(slider, idx, 1)

        left_layout.addWidget(slider_group)

        # knobs (time-based speedup 파라미터)
        knob_group = QtWidgets.QGroupBox("Simulation Knobs (time-based speedup)")
        knob_layout = QtWidgets.QFormLayout(knob_group)

        self.knob_ticks = QtWidgets.QSpinBox()
        self.knob_ticks.setRange(30, 5000)
        self.knob_ticks.setValue(self.sim.sim_ticks_per_sec)
        self.knob_ticks.valueChanged.connect(lambda v: setattr(self.sim, "sim_ticks_per_sec", int(v)))

        self.knob_packet = QtWidgets.QDoubleSpinBox()
        self.knob_packet.setRange(0.1, 20.0)
        self.knob_packet.setSingleStep(0.1)
        self.knob_packet.setValue(self.sim.packet_speed_per_sec)
        self.knob_packet.valueChanged.connect(lambda v: setattr(self.sim, "packet_speed_per_sec", float(v)))

        self.knob_trail = QtWidgets.QSpinBox()
        self.knob_trail.setRange(1, 80)
        self.knob_trail.setValue(self.sim.trail_ticks)
        self.knob_trail.valueChanged.connect(lambda v: setattr(self.sim, "trail_ticks", int(v)))

        self.knob_max_ticks = QtWidgets.QSpinBox()
        self.knob_max_ticks.setRange(30, 2000)
        self.knob_max_ticks.setValue(self.sim.max_ticks)
        self.knob_max_ticks.valueChanged.connect(lambda v: setattr(self.sim, "max_ticks", int(v)))

        self.knob_ticks_per_frame = QtWidgets.QSpinBox()
        self.knob_ticks_per_frame.setRange(1, 500)
        self.knob_ticks_per_frame.setValue(self.sim.max_ticks_per_frame)
        self.knob_ticks_per_frame.valueChanged.connect(lambda v: setattr(self.sim, "max_ticks_per_frame", int(v)))

        knob_layout.addRow("sim_ticks_per_sec", self.knob_ticks)
        knob_layout.addRow("packet_speed_per_sec", self.knob_packet)
        knob_layout.addRow("trail_ticks", self.knob_trail)
        knob_layout.addRow("max_ticks", self.knob_max_ticks)
        knob_layout.addRow("max_ticks_per_frame", self.knob_ticks_per_frame)

        left_layout.addWidget(knob_group)

        # tools row (CSV/plot)
        tools_row = QtWidgets.QHBoxLayout()
        btn_export = QtWidgets.QPushButton("Export CSV")
        btn_export.clicked.connect(self.on_export_csv)
        btn_plot = QtWidgets.QPushButton("Plot Mood/Raw/Brain")
        btn_plot.clicked.connect(self.on_plot_trajectories)
        btn_flow = QtWidgets.QPushButton("Plot Flow")
        btn_flow.clicked.connect(self.on_plot_flow)

        tools_row.addWidget(btn_export)
        tools_row.addWidget(btn_plot)
        tools_row.addWidget(btn_flow)
        left_layout.addLayout(tools_row)

        # RIGHT: Live viz
        viz = LiveVisualization(self.sim, self.net)

        layout.addWidget(left_panel, 2)
        layout.addWidget(viz, 3)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        # 종료 시 자동 CSV 저장(원 코드 로그 유지 느낌)
        try:
            if self.mood_history:
                export_logs_to_csv("emotion_log.csv", self.mood_history, self.raw_history, self.brain_history, self.steps_history, self.text_history)
        except Exception:
            pass
        super().closeEvent(event)

    # ------------------------
    # Chat actions
    # ------------------------
    def on_send(self) -> None:
        message = self.input_box.text().strip()
        if not message:
            return
        # 진행 중이면 입력 막기(원 코드: current_worker not None 느낌)
        if self.estimate_worker is not None or self.reply_worker is not None or self.sim.active:
            return

        self.input_box.clear()
        self.append_chat("User", message)
        self.append_thinking()

        self._pending_user_text = message

        # 1) raw emotion 추정 (ollama)
        self.estimate_worker = LLMEstimateWorker(self.llm_client, message)
        self.estimate_worker.emotion_ready.connect(self._on_raw_emotion_ready)
        self.estimate_worker.error.connect(self._on_llm_error)
        self.estimate_worker.start()

    def _on_raw_emotion_ready(self, raw_vec: Vec4) -> None:
        self.estimate_worker = None
        if self._pending_user_text is None:
            self.clear_thinking()
            return

        self._pending_raw_vec = raw_vec

        # 2) chem_turn = mix(raw, current_mood)
        chem_turn = mix_emotions(raw_vec, self.current_mood)
        self._pending_chem_turn = chem_turn

        # 슬라이더는 "current_mood"용이지만, turn 입력의 영향이 보이도록 일단 chem_turn로 잠깐 표시
        self._set_sliders(chem_turn)

        # 3) 시뮬 시작 (time-based speedup, GUI 타이머가 update)
        self.sim.start_turn(self._pending_user_text, raw_vec, chem_turn)

        # thinking은 "reply 생성까지" 유지 (원하는 구조: brain 통과 후 LLM)

    def _on_sim_timer(self) -> None:
        # 매 프레임 시뮬 업데이트
        if self.sim.active:
            self.sim.update()

    def _on_sim_finished(self, payload: object) -> None:
        data = payload  # dict
        if not isinstance(data, dict):
            self.clear_thinking()
            return

        if self._pending_user_text is None or self._pending_raw_vec is None or self._pending_chem_turn is None:
            self.clear_thinking()
            return

        user_text = self._pending_user_text
        raw_vec = self._pending_raw_vec
        chem_turn = self._pending_chem_turn

        success = bool(data.get("success", False))
        brain_vec: Optional[Vec4] = data.get("brain_vec", None)
        steps_taken = int(data.get("steps_taken", self.sim.max_ticks))
        memories: List[str] = data.get("memories", []) or []

        self.last_flow_ticks = data.get("flow_ticks", []) or []
        self.last_flow_actives = data.get("flow_actives", []) or []

        if success and brain_vec is not None:
            self.append_chat("System", f"✅ SIGNAL ARRIVED at Node {self.net.terminal.name} (Steps: {steps_taken})")
        else:
            self.append_chat("System", "❌ SIGNAL LOST (Complex thought process)")

            # 원 코드 fallback 유지
            d, s, ne, m = self.current_mood
            brain_vec = (d * 0.95, s * 0.95, clamp(ne + 0.05), clamp(m + 0.05))
            steps_taken = self.sim.max_ticks

        # 4) drama blend (원 코드 유지)
        pos_raw = (raw_vec[0] + raw_vec[1]) * 0.5
        neg_raw = (raw_vec[2] + raw_vec[3]) * 0.5
        emotion_strength = max(abs(pos_raw - neg_raw), 0.2)
        w_raw = clamp(0.55 + 0.25 * emotion_strength, 0.55, 0.80)
        w_brain = 1.0 - w_raw

        target_vec: Vec4 = tuple(w_raw * raw_vec[i] + w_brain * brain_vec[i] for i in range(4))  # type: ignore
        self.current_mood = mix_emotions(target_vec, self.current_mood)

        # 슬라이더는 최종 current_mood 반영
        self._set_sliders(self.current_mood)

        # 5) logs update (원 코드 유지)
        self.raw_history.append(raw_vec)
        self.brain_history.append(brain_vec)
        self.mood_history.append(self.current_mood)
        self.steps_history.append(steps_taken)
        self.text_history.append(user_text)

        # 6) 이제 LLM에 "current_mood" 넣어서 reply 생성
        self.reply_worker = LLMReplyWorker(
            self.llm_client,
            user_text,
            self.current_mood,
            steps_taken,
            memories,
        )
        self.reply_worker.reply_ready.connect(self._on_reply_ready)
        self.reply_worker.error.connect(self._on_llm_error)
        self.reply_worker.start()

        # pending clear는 reply 완료 후

    def _on_reply_ready(self, reply: str) -> None:
        self.reply_worker = None
        self.clear_thinking()
        self.append_chat("Neuro", reply)

        # turn done
        self._pending_user_text = None
        self._pending_raw_vec = None
        self._pending_chem_turn = None

    def _on_llm_error(self, message: str) -> None:
        self.estimate_worker = None
        self.reply_worker = None
        self.clear_thinking()
        self.append_chat("System", f"LLM 오류: {message}")

        # turn reset
        self._pending_user_text = None
        self._pending_raw_vec = None
        self._pending_chem_turn = None

    def on_slider_change(self) -> None:
        # 수동조절 허용(첫 코드 기능 유지): current_mood를 직접 바꾼다.
        self.current_mood = tuple(self.sliders[key].value() / 100.0 for key in ["D", "S", "NE", "M"])  # type: ignore

    def _set_sliders(self, v: Vec4) -> None:
        for key, value in zip(["D", "S", "NE", "M"], v):
            slider = self.sliders[key]
            slider.blockSignals(True)
            slider.setValue(int(value * 100))
            slider.blockSignals(False)

    # ------------------------
    # CSV / Plot
    # ------------------------
    def on_export_csv(self) -> None:
        if not self.mood_history:
            self.append_chat("System", "⚠️ 저장할 로그가 아직 없다.")
            return
        export_logs_to_csv("emotion_log.csv", self.mood_history, self.raw_history, self.brain_history, self.steps_history, self.text_history)
        self.append_chat("System", "✅ emotion_log.csv 로 저장했다.")

    def on_plot_trajectories(self) -> None:
        if not self.mood_history:
            self.append_chat("System", "⚠️ 플롯할 데이터가 아직 없다.")
            return
        plot_mood_trajectories(self.mood_history, self.raw_history, self.brain_history)

    def on_plot_flow(self) -> None:
        if not self.last_flow_ticks:
            self.append_chat("System", "⚠️ 마지막 turn 흐름 데이터가 아직 없다.")
            return
        plot_flow_over_ticks(self.last_flow_ticks, self.last_flow_actives)

    # ------------------------
    # Chat log helpers (첫 코드 유지)
    # ------------------------
    def append_chat(self, sender: str, message: str) -> None:
        self.chat_log.append(f"<b>{sender}:</b> {message}")

    def append_thinking(self) -> None:
        self.append_chat("System", "… 생각 중")
        self.thinking_block = self.chat_log.document().blockCount() - 1

    def clear_thinking(self) -> None:
        if self.thinking_block is None:
            return
        block = self.chat_log.document().findBlockByNumber(self.thinking_block)
        if block.isValid():
            cursor = QtGui.QTextCursor(block)
            cursor.select(QtGui.QTextCursor.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()
        self.thinking_block = None


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    window = ChatWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
