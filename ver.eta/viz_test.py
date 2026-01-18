# -*- coding: utf-8 -*-
"""
Neuro-Chatbot theta SNN + REALTIME GUI (PyQt5)
- 실시간(프레임 예산 기반) tick 실행: PC 성능에 맞춰 "가능한 만큼" tick -> 속도 자동 최적
- 노드 수/연결확률/샘플 제한/패킷 속도/잔상 길이: GUI에서 즉시 변경
- matplotlib embed(QtAgg) + artist 업데이트 방식(지우고 다시 그리기 최소화)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from collections import deque, defaultdict
import sys, random, math, time

import numpy as np
import networkx as nx

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QSlider, QLineEdit, QSpinBox, QDoubleSpinBox,
    QGroupBox, QFormLayout
)

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.collections import LineCollection


# =========================
# Core types / utils
# =========================
Vec4 = Tuple[float, float, float, float]

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))

def emo_argmax(V: Vec4) -> int:
    # D,S,NE,M 중 최대 축
    mx = V[0]; idx = 0
    for i in range(1, 4):
        if V[i] > mx:
            mx = V[i]; idx = i
    return idx


# =========================
# theta-ish params
# =========================
K_MIN = 0.0
K_MAX = 2.0
K_LEAK = 0.90
K_SPIKE_BONUS_ALPHA = 0.20
K0_BASE = 0.8
K0_NE_SCALE = 0.4

CONNECTION_DELTA_SCALE = 3
MAX_OUT_DEG = 20
MEMORY_LIMIT = 50


# =========================
# SNN Core (네 코드 기반)
# =========================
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

class Neuron:
    __slots__ = [
        "name", "kind", "position",
        "threshold", "W",
        "_inbox", "_next_inbox", "outgoing", "incoming",
        "off_ticks", "alpha_exc", "beta_inh", "fatigue", "base_threshold",
        "memory", "memory_threshold"
    ]
    def __init__(self, name: str, kind: str, position: Tuple[float, float]):
        self.name = name
        self.kind = kind
        self.position = position

        self.base_threshold = random.uniform(0.1, 0.3)
        self.threshold = self.base_threshold
        self.W = random.uniform(0.8, 1.2)

        self._inbox = deque()
        self._next_inbox = deque()
        self.outgoing: List[Edge] = []
        self.incoming: List[Edge] = []

        self.off_ticks = 0
        self.alpha_exc = 1.2
        self.beta_inh = 0.5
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

    def swap_buffer(self):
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
            V_out = (0.5 + (D - 0.5) * factor,
                     0.5 + (S - 0.5) * factor,
                     0.5 + (NE - 0.5) * factor,
                     0.5 + (M - 0.5) * factor)
            return K_in, V_out, d_conn

        if self.kind == "inh":
            base_shrink = clamp(self.beta_inh * (K_in / K_MAX), 0.0, 1.0)
            real_shrink = base_shrink * 0.3 if (D > 0.6 and NE < 0.6) else base_shrink
            V_out = (0.5 + (D - 0.5) * (1.0 - real_shrink),
                     0.5 + (S - 0.5) * (1.0 - real_shrink),
                     0.5 + (NE - 0.5) * (1.0 - real_shrink),
                     0.5 + (M - 0.5) * (1.0 - real_shrink))
            return K_in, V_out, d_conn

        if self.kind == "reg":
            self.threshold = clamp(self.base_threshold + (S - 0.5) * 0.5, 0.05, 0.9)
            if random.random() < M * 0.6:
                self.off_ticks = max(self.off_ticks, 3)
            K_out = K_in * (1.0 + 0.15 * NE)
            return K_out, V_in, 0

        return K_in, V_in, 0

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

        # inbox cap
        MAX_INBOX = 16
        if len(self._inbox) > MAX_INBOX:
            sorted_inbox = sorted(self._inbox, key=lambda be: be[0].K, reverse=True)
            self._inbox = deque(sorted_inbox[:MAX_INBOX])

        last_box = self._inbox[-1][0]

        # merge V/K
        v_acc = [0.0, 0.0, 0.0, 0.0]
        k_acc = 0.0
        w_acc = 0.0
        for box, edge in self._inbox:
            w = max(1e-6, abs(edge.W) * max(1e-6, abs(edge.src.W)))
            v_acc[0] += w * box.V[0]
            v_acc[1] += w * box.V[1]
            v_acc[2] += w * box.V[2]
            v_acc[3] += w * box.V[3]
            k_acc += w * box.K
            w_acc += w

        if w_acc <= 0:
            V_in: Vec4 = (0.5, 0.5, 0.5, 0.5)
            K_in = 0.0
        else:
            V_in = (v_acc[0] / w_acc, v_acc[1] / w_acc, v_acc[2] / w_acc, v_acc[3] / w_acc)
            K_in = clamp(k_acc / w_acc, K_MIN, K_MAX)

        # memory store
        if any(box.K > self.memory_threshold for box, _ in self._inbox):
            if (not self.memory) or (self.memory[-1] != last_box.IPT):
                self.memory.append(last_box.IPT)

        # fire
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

            # K dynamics
            K_out = clamp(K_raw * K_LEAK + K_SPIKE_BONUS_ALPHA * V_out[2], K_MIN, K_MAX)
            K_out = clamp(K_out * self.W * penalty, K_MIN, K_MAX)

            outboxes.append(DataBox(
                K=K_out,
                V=(clamp(V_out[0]), clamp(V_out[1]), clamp(V_out[2]), clamp(V_out[3])),
                trace=trace_travel,
                IPT=last_box.IPT
            ))
            fired = True

            if self is net.terminal and not net.arrived:
                if len(trace_travel) >= 30:
                    net.arrived = True
                    net.arrival_box = outboxes[-1]

        # plasticity (간단/안전 버전: 너 원본과 동일 원리지만 GUI에선 과격하면 시각화 흔들림 심해질 수 있어 유지)
        if total_d_conn != 0:
            total_d_conn = max(-CONNECTION_DELTA_SCALE, min(CONNECTION_DELTA_SCALE, total_d_conn))
            net.apply_plasticity(self, total_d_conn)

        for ob in outboxes:
            for e in self.outgoing:
                e.send(ob)

        self._inbox.clear()
        if fired:
            self.off_ticks = 2
            self.fatigue = min(self.fatigue + 0.05, 1.0)


class Network:
    def __init__(self, neurons: List[Neuron]):
        self.neurons = neurons
        self.terminal: Optional[Neuron] = None
        self.arrived = False
        self.arrival_box: Optional[DataBox] = None

    def wire_randomly(self, p: float = 0.05, seed: int = 42):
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
        return (dx*dx + dy*dy) ** 0.5

    def closest_candidates(self, neuron: Neuron) -> List[Neuron]:
        candidates = [
            n for n in self.neurons
            if n is not neuron and all(e.dst is not n for e in neuron.outgoing)
        ]
        candidates.sort(key=lambda other: self._distance(neuron, other))
        return candidates

    def apply_plasticity(self, neuron: Neuron, d_conn: int):
        if d_conn > 0:
            if len(neuron.outgoing) >= MAX_OUT_DEG:
                return
            candidates = self.closest_candidates(neuron)
            for target in candidates[:d_conn]:
                if len(neuron.outgoing) >= MAX_OUT_DEG:
                    break
                neuron.connect_to(target)
        elif d_conn < 0:
            if len(neuron.outgoing) <= 1:
                return
            neuron.outgoing.sort(key=lambda e: self._distance(neuron, e.dst), reverse=True)
            remove_count = min(abs(d_conn), len(neuron.outgoing) - 1)
            for _ in range(remove_count):
                e = neuron.outgoing.pop(0)
                if e in e.dst.incoming:
                    e.dst.incoming.remove(e)

    def tick(self, global_chem: Vec4):
        for n in self.neurons:
            n.swap_buffer()
        for n in self.neurons:
            n.tick(self, global_chem)

    def inject(self, target: Neuron, box: DataBox):
        dummy = Neuron("Input", "exc", target.position)
        edge = Edge(src=dummy, dst=target, W=1.0)
        target._next_inbox.append((box, edge))
        self.arrived = False
        self.arrival_box = None


# =========================
# Visualization colors
# =========================
EMO_COL = {
    0: (1.00, 0.85, 0.15, 0.95),  # D
    1: (0.20, 0.90, 0.35, 0.95),  # S
    2: (1.00, 0.25, 0.25, 0.95),  # NE
    3: (0.70, 0.30, 1.00, 0.95),  # M
}
KIND_COL = {
    "exc": (1.00, 0.40, 0.40, 0.60),
    "inh": (0.40, 0.60, 1.00, 0.60),
    "reg": (0.40, 1.00, 0.55, 0.60),
}


def setup_brain(n_neurons=160, p=0.05, seed=777) -> Tuple[Network, Neuron, Neuron]:
    rng = random.Random(seed)
    n_exc = n_neurons // 2
    n_inh = n_neurons // 4
    n_reg = n_neurons - n_exc - n_inh
    kinds = ["exc"] * n_exc + ["inh"] * n_inh + ["reg"] * n_reg
    rng.shuffle(kinds)

    neurons = [Neuron(f"N{i}", kinds[i], (rng.random(), rng.random())) for i in range(n_neurons)]
    net = Network(neurons)
    net.wire_randomly(p=p, seed=seed)
    s = neurons[0]
    t = neurons[-1]
    net.terminal = t
    return net, s, t

def build_layout(net: Network, seed: int = 777) -> Dict[str, np.ndarray]:
    G = nx.DiGraph()
    for n in net.neurons:
        G.add_node(n.name)
    for n in net.neurons:
        for e in n.outgoing:
            G.add_edge(e.src.name, e.dst.name)
    # 고정 레이아웃(리셋 시에만 재계산)
    pos = nx.spring_layout(G, seed=seed)
    return pos


# =========================
# GUI App
# =========================
class NeuroThetaGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Neuro-Chatbot theta SNN - Realtime GUI")

        # ---- runtime state ----
        self.running = False
        self.seed = 777

        # defaults
        self.n_neurons = 160
        self.p_conn = 0.05
        self.tick_sample_limit = 120
        self.trail_age = 12
        self.packet_speed = 1.0   # "이동이 보이게" 기본
        self.frame_budget_ms = 13.0  # 60fps 근처에서 tick 돌릴 시간(자동 최적 핵심)

        self.chem_turn: Vec4 = (0.5, 0.5, 0.5, 0.5)
        self.current_ipt = ""

        self.net, self.s_node, self.t_node = setup_brain(self.n_neurons, self.p_conn, self.seed)
        self.pos = build_layout(self.net, self.seed)

        # viz state
        self.active_edge_age: Dict[Tuple[str, str], int] = {}
        self.active_edge_info: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.active_node_age: Dict[str, int] = {}
        self.node_cum_ema: Dict[str, float] = defaultdict(float)
        self.node_recent_emo_sum: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        self.packets: List[Dict[str, Any]] = []

        # ---- matplotlib embed ----
        self.fig, self.ax = plt.subplots(figsize=(9, 7))
        self.canvas = FigureCanvas(self.fig)

        self.ax.axis("off")

        # Artists: nodes(fill), nodes(ring), packets, active edges(LineCollection)
        self.node_fill = self.ax.scatter([], [], s=[], zorder=3)
        self.node_ring = self.ax.scatter([], [], s=[], zorder=4)
        self.packet_scat = self.ax.scatter([], [], s=[], zorder=5)
        self.edge_lc = LineCollection([], linewidths=[], colors=[], zorder=2)
        self.ax.add_collection(self.edge_lc)

        # fix bounds once per layout
        self._apply_fixed_bounds()

        # ---- Controls ----
        controls = QWidget()
        form = QFormLayout()

        self.btn_toggle = QPushButton("Start")
        self.btn_toggle.clicked.connect(self.toggle_run)

        self.btn_reset = QPushButton("Reset/Rebuild")
        self.btn_reset.clicked.connect(self.rebuild_net)

        self.n_spin = QSpinBox()
        self.n_spin.setRange(20, 800)
        self.n_spin.setValue(self.n_neurons)

        self.p_spin = QDoubleSpinBox()
        self.p_spin.setDecimals(3)
        self.p_spin.setSingleStep(0.01)
        self.p_spin.setRange(0.001, 0.40)
        self.p_spin.setValue(self.p_conn)

        self.sample_spin = QSpinBox()
        self.sample_spin.setRange(20, 400)
        self.sample_spin.setValue(self.tick_sample_limit)

        self.trail_spin = QSpinBox()
        self.trail_spin.setRange(2, 60)
        self.trail_spin.setValue(self.trail_age)

        self.packet_speed_spin = QDoubleSpinBox()
        self.packet_speed_spin.setDecimals(2)
        self.packet_speed_spin.setSingleStep(0.1)
        self.packet_speed_spin.setRange(0.1, 5.0)
        self.packet_speed_spin.setValue(self.packet_speed)

        self.budget_spin = QDoubleSpinBox()
        self.budget_spin.setDecimals(1)
        self.budget_spin.setSingleStep(0.5)
        self.budget_spin.setRange(3.0, 30.0)
        self.budget_spin.setValue(self.frame_budget_ms)

        self.input_line = QLineEdit()
        self.input_line.setPlaceholderText("텍스트 입력 후 Enter (예: 안녕)")
        self.input_line.returnPressed.connect(self.inject_text)

        self.chem_label = QLabel("Chem: D0.50 S0.50 NE0.50 M0.50")
        self.tick_label = QLabel("tick: 0 | packets: 0")

        form.addRow(self.btn_toggle)
        form.addRow(self.btn_reset)
        form.addRow("N neurons", self.n_spin)
        form.addRow("p connect", self.p_spin)
        form.addRow("tick sample limit", self.sample_spin)
        form.addRow("trail age (ticks)", self.trail_spin)
        form.addRow("packet speed", self.packet_speed_spin)
        form.addRow("frame budget (ms)", self.budget_spin)
        form.addRow("input", self.input_line)
        form.addRow(self.chem_label)
        form.addRow(self.tick_label)

        controls.setLayout(form)

        # layout
        root = QWidget()
        h = QHBoxLayout()
        h.addWidget(self.canvas, 4)
        h.addWidget(controls, 1)
        root.setLayout(h)
        self.setCentralWidget(root)

        # timer loop (real-time)
        self.timer = QTimer()
        self.timer.timeout.connect(self.on_frame)
        self.timer.start(16)  # ~60fps

        self.last_t = time.perf_counter()
        self.tick_counter = 0

        # initial draw
        self.render_all()

    def _apply_fixed_bounds(self):
        xs = [self.pos[name][0] for name in self.pos.keys()]
        ys = [self.pos[name][1] for name in self.pos.keys()]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        pad = 0.12 * max(xmax - xmin, ymax - ymin, 1e-6)
        self.ax.set_xlim(xmin - pad, xmax + pad)
        self.ax.set_ylim(ymin - pad, ymax + pad)
        self.ax.set_autoscale_on(False)
        self.ax.set_aspect("equal", adjustable="box")

    def toggle_run(self):
        self.running = not self.running
        self.btn_toggle.setText("Pause" if self.running else "Start")

    def rebuild_net(self):
        # read controls
        self.n_neurons = int(self.n_spin.value())
        self.p_conn = float(self.p_spin.value())

        self.net, self.s_node, self.t_node = setup_brain(self.n_neurons, self.p_conn, self.seed)
        self.pos = build_layout(self.net, self.seed)

        # reset viz state
        self.active_edge_age.clear()
        self.active_edge_info.clear()
        self.active_node_age.clear()
        self.node_cum_ema.clear()
        self.node_recent_emo_sum.clear()
        self.packets.clear()
        self.tick_counter = 0

        self.ax.clear()
        self.ax.axis("off")

        # recreate artists after clear
        self.node_fill = self.ax.scatter([], [], s=[], zorder=3)
        self.node_ring = self.ax.scatter([], [], s=[], zorder=4)
        self.packet_scat = self.ax.scatter([], [], s=[], zorder=5)
        self.edge_lc = LineCollection([], linewidths=[], colors=[], zorder=2)
        self.ax.add_collection(self.edge_lc)

        self._apply_fixed_bounds()
        self.render_all()

    def inject_text(self):
        text = self.input_line.text().strip()
        if not text:
            return
        self.input_line.clear()

        # 여기서 네 manual vector 대신 "간단 매핑"을 기본으로 둠
        # (원하면 GUI에서 D/S/NE/M 입력받는 위젯도 붙일 수 있음)
        V = self.heuristic_emotion(text)
        self.chem_turn = V
        self.current_ipt = text

        K0 = clamp(K0_BASE + K0_NE_SCALE * self.chem_turn[2], K_MIN, K_MAX)
        box = DataBox(K=K0, V=self.chem_turn, trace=["Input"], IPT=text)
        self.net.inject(self.s_node, box)
        self.net.arrived = False
        self.net.arrival_box = None

        self.chem_label.setText(f"Chem: D{V[0]:.2f} S{V[1]:.2f} NE{V[2]:.2f} M{V[3]:.2f}")

    def heuristic_emotion(self, text: str) -> Vec4:
        # 초간단 휴리스틱(‘안녕’ 같은 경우 대체로 D/S 약간 높게)
        t = text.strip()
        D = 0.55; S = 0.55; NE = 0.35; M = 0.35
        if any(k in t for k in ["고마", "좋아", "ㅎㅎ", "ㅋㅋ", "yay", "love"]):
            D = 0.75; S = 0.65; NE = 0.20; M = 0.25
        if any(k in t for k in ["싫", "짜증", "왜", "뭐야", "ㅅㅂ", "angry"]):
            NE = 0.78; M = 0.55; D = 0.35; S = 0.30
        if any(k in t for k in ["미안", "죄송", "불안", "무서", "걱정"]):
            S = 0.45; NE = 0.55; M = 0.55; D = 0.35
        if any(k in t for k in ["안녕", "hello", "hi"]):
            D = 0.60; S = 0.62; NE = 0.25; M = 0.25
        return (clamp(D), clamp(S), clamp(NE), clamp(M))

    def age_trails_one_tick(self):
        max_age = max(1, int(self.trail_age))
        # edges
        for e in list(self.active_edge_age.keys()):
            self.active_edge_age[e] += 1
            if self.active_edge_age[e] > max_age:
                self.active_edge_age.pop(e, None)
                self.active_edge_info.pop(e, None)
        # nodes
        for n in list(self.active_node_age.keys()):
            self.active_node_age[n] += 1
            if self.active_node_age[n] > max_age:
                self.active_node_age.pop(n, None)
                self.node_recent_emo_sum.pop(n, None)

        # EMA decay
        for n in list(self.node_cum_ema.keys()):
            self.node_cum_ema[n] *= 0.95

        for n in list(self.node_recent_emo_sum.keys()):
            self.node_recent_emo_sum[n] = [v * 0.60 for v in self.node_recent_emo_sum[n]]

    def harvest_flows_one_tick(self):
        # dst._next_inbox 기반 "가장 강한 K"만 간선별로 기록
        best_per_edge: Dict[Tuple[str, str], Tuple[float, Vec4]] = {}
        for dst in self.net.neurons:
            if not dst._next_inbox:
                continue
            for (box, edge) in list(dst._next_inbox):
                key = (edge.src.name, edge.dst.name)
                cur = best_per_edge.get(key)
                if cur is None or box.K > cur[0]:
                    best_per_edge[key] = (box.K, box.V)

        items = [(uv[0], uv[1], kv[0], kv[1]) for uv, kv in best_per_edge.items()]
        items.sort(key=lambda x: x[2], reverse=True)

        lim = int(self.tick_sample_limit)
        if len(items) > lim:
            items = items[:lim]

        for (src, dst, K, V) in items:
            lbl = emo_argmax(V)
            self.packets.append({"src": src, "dst": dst, "t": 0.0, "K": K, "label": lbl})

            self.active_edge_age[(src, dst)] = 0
            self.active_edge_info[(src, dst)] = {"label": lbl, "K": K}

            self.active_node_age[src] = 0
            self.active_node_age[dst] = 0

            self.node_recent_emo_sum[src][lbl] += float(K) * 0.25
            self.node_recent_emo_sum[dst][lbl] += float(K) * 0.9

            self.node_cum_ema[src] += 0.20 + 0.8 * (K / K_MAX)
            self.node_cum_ema[dst] += 0.30 + 1.1 * (K / K_MAX)

        # packets cap
        if len(self.packets) > 2000:
            self.packets[:] = self.packets[-2000:]

    def on_frame(self):
        # pull UI controls
        self.tick_sample_limit = int(self.sample_spin.value())
        self.trail_age = int(self.trail_spin.value())
        self.packet_speed = float(self.packet_speed_spin.value())
        self.frame_budget_ms = float(self.budget_spin.value())

        now = time.perf_counter()
        dt = now - self.last_t
        self.last_t = now
        dt = min(dt, 0.1)

        # move packets (time-based)
        for p in self.packets:
            p["t"] = min(1.0, p["t"] + dt * self.packet_speed)

        # real-time sim: frame budget loop
        if self.running:
            budget = self.frame_budget_ms / 1000.0
            frame_start = time.perf_counter()
            ticks_this_frame = 0

            while (time.perf_counter() - frame_start) < budget:
                # 안전: 너무 길어지면 끊기
                if ticks_this_frame > 10_000:
                    break

                self.net.tick(global_chem=self.chem_turn)
                self.tick_counter += 1
                ticks_this_frame += 1

                # tick마다 age + harvest
                self.age_trails_one_tick()
                self.harvest_flows_one_tick()

        # cleanup done packets (가끔만)
        if self.tick_counter % 20 == 0:
            moving = [p for p in self.packets if p["t"] < 1.0]
            done = [p for p in self.packets if p["t"] >= 1.0]
            self.packets[:] = moving + done[-250:]

        self.tick_label.setText(f"tick: {self.tick_counter} | packets: {len(self.packets)} | arrived: {self.net.arrived}")
        self.render_all()

    def render_all(self):
        # edges: active only, LineCollection
        segs = []
        widths = []
        colors = []
        max_age = max(1, int(self.trail_age))

        for (u, v), age in self.active_edge_age.items():
            if u not in self.pos or v not in self.pos:
                continue
            info = self.active_edge_info.get((u, v), {})
            life = max(0.0, 1.0 - age / (max_age + 1e-9))
            K = float(info.get("K", 0.5))
            lbl = int(info.get("label", 1))
            col = EMO_COL.get(lbl, (0.8, 0.8, 0.8, 0.8))
            k_norm = min(1.0, max(0.0, K / K_MAX))
            lw = 0.2 + 2.5 * life * (0.4 + 0.6 * k_norm)
            a = 0.05 + 0.85 * life
            c = (col[0], col[1], col[2], a)

            x1, y1 = self.pos[u]
            x2, y2 = self.pos[v]
            segs.append([(x1, y1), (x2, y2)])
            widths.append(lw)
            colors.append(c)

        self.edge_lc.set_segments(segs)
        self.edge_lc.set_linewidths(widths)
        self.edge_lc.set_colors(colors)

        # node fill (cum ema)
        vals = list(self.node_cum_ema.values())
        vmax = max(vals) if vals else 1.0
        vmax = max(vmax, 1e-9)

        xs_f, ys_f, s_f, c_f = [], [], [], []
        for n in self.net.neurons:
            name = n.name
            if name not in self.pos:
                continue
            v = float(self.node_cum_ema.get(name, 0.0))
            v_norm = math.log1p(v) / math.log1p(vmax)
            if v_norm < 0.01:
                continue
            x, y = self.pos[name]
            xs_f.append(x); ys_f.append(y)
            s_f.append(10 + 220 * v_norm)
            base = KIND_COL.get(n.kind, (0.8, 0.8, 0.8, 0.5))
            c_f.append((base[0], base[1], base[2], 0.10 + 0.55 * v_norm))

        if xs_f:
            self.node_fill.set_offsets(np.column_stack([xs_f, ys_f]))
            self.node_fill.set_sizes(s_f)
            self.node_fill.set_facecolors(c_f)
            self.node_fill.set_edgecolors([(0, 0, 0, 0.10) for _ in c_f])
            self.node_fill.set_linewidths(0.3)
        else:
            self.node_fill.set_offsets(np.zeros((0, 2)))
            self.node_fill.set_sizes([])
            self.node_fill.set_facecolors([])

        # node ring (recent)
        xs_r, ys_r, s_r, ec_r, lw_r = [], [], [], [], []
        for name, age in self.active_node_age.items():
            if name not in self.pos:
                continue
            life = max(0.0, 1.0 - age / (max_age + 1e-9))
            x, y = self.pos[name]
            xs_r.append(x); ys_r.append(y)
            s_r.append(60 + 260 * life)
            emo_sum = self.node_recent_emo_sum.get(name, [0.0, 0.0, 0.0, 0.0])
            lbl = int(np.argmax(emo_sum)) if sum(emo_sum) > 1e-9 else 1
            col = EMO_COL.get(lbl, (1, 1, 1, 1))
            ec_r.append((col[0], col[1], col[2], 0.10 + 0.85 * life))
            lw_r.append(0.6 + 2.0 * life)

        if xs_r:
            self.node_ring.set_offsets(np.column_stack([xs_r, ys_r]))
            self.node_ring.set_sizes(s_r)
            self.node_ring.set_facecolors([(0, 0, 0, 0) for _ in xs_r])
            self.node_ring.set_edgecolors(ec_r)
            self.node_ring.set_linewidths(lw_r)
        else:
            self.node_ring.set_offsets(np.zeros((0, 2)))
            self.node_ring.set_sizes([])
            self.node_ring.set_facecolors([])
            self.node_ring.set_edgecolors([])

        # packets
        xs, ys, ss, cols = [], [], [], []
        for p in self.packets:
            u, v, t = p["src"], p["dst"], p["t"]
            if u not in self.pos or v not in self.pos:
                continue
            x1, y1 = self.pos[u]; x2, y2 = self.pos[v]
            xs.append(x1 * (1 - t) + x2 * t)
            ys.append(y1 * (1 - t) + y2 * t)
            K = float(p["K"])
            k_norm = min(1.0, max(0.0, K / K_MAX))
            ss.append(8 + 90 * k_norm)
            lbl = int(p["label"])
            col = EMO_COL.get(lbl, (1, 1, 1, 1))
            cols.append((col[0], col[1], col[2], 0.9))

        if xs:
            self.packet_scat.set_offsets(np.column_stack([xs, ys]))
            self.packet_scat.set_sizes(ss)
            self.packet_scat.set_facecolors(cols)
            self.packet_scat.set_edgecolors([(0, 0, 0, 0.10) for _ in cols])
            self.packet_scat.set_linewidths(0.25)
        else:
            self.packet_scat.set_offsets(np.zeros((0, 2)))
            self.packet_scat.set_sizes([])
            self.packet_scat.set_facecolors([])

        self.ax.set_title(
            f"Realtime theta SNN | N={self.n_neurons} p={self.p_conn:.3f} | "
            f"budget={self.frame_budget_ms:.1f}ms | speed={self.packet_speed:.2f}"
        )
        self.canvas.draw_idle()


def main():
    app = QApplication(sys.argv)
    w = NeuroThetaGUI()
    w.resize(1280, 820)
    w.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
