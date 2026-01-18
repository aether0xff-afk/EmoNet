# -*- coding: utf-8 -*-
"""
[Neuro-Chatbot: SPEED & MAZE EDITION - DRAMATIC EMOTION VERSION]
+ ver.theta 기능(5/6/7/8) 이식 통합본
+ LIVE VIZ (노드/간선/박스 이동) + TIME-BASED SPEEDUP (CPU 더 써서 더 빠르고 부드럽게)

핵심:
- 스레딩 대신 시간 기반 업데이트:
  * 렌더는 60fps 근처로 유지
  * 프레임마다 가능한 만큼 여러 tick을 실행(=CPU 사용률↑, 진행속도↑)
  * 패킷 이동은 dt로 보간(=부드러움↑)

필요:
  pip install networkx
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import sys, random, csv, math, time
from collections import deque, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch


# ============================================================
# [PART 1] Manual Input Bridge
# ============================================================
Vec4 = Tuple[float, float, float, float]

def get_manual_vector(text: str) -> Vec4:
    print("\n" + "="*60)
    print("🤖 [1단계: 분석 요청] 아래를 복사해서 LLM에게 물어보세요:")
    print("-" * 60)
    print("당신은 인간과 대화 중인 '인공 생명체'입니다.")
    print("상대방이 아래와 같은 말을 했을 때, 당신의 뇌에서 어떤 호르몬이 분비될지 0.0~1.0으로 수치화하세요.")
    print("주의: 문장의 감정이 아니라, 그 말을 들은 '당신의 기분 변화'입니다.\n")
    print("1. 도파민 (D): 칭찬, 재미, 기대감, 보상 (기분 좋음)")
    print("2. 세로토닌 (S): 안도, 공감, 이해, 차분함 (편안함)")
    print("3. 노르에피네프린 (NE): 공격, 위협, 짜증, 긴장 (스트레스)")
    print("4. 멜라토닌 (M): 실망, 상처, 무시, 지루함 (우울/회피)\n")
    print(f'상대방 입력: "{text}"\n')
    print("출력 형식: [D, S, NE, M] 숫자 4개만 공백으로 구분해서 출력해.")
    print("-" * 60)

    while True:
        try:
            raw = input("📝 [2단계: 수치 주입] (예: 0.9 0.8 0.1 0.1) > ").strip()
            clean_raw = raw.replace(',', ' ').replace('[', ' ').replace(']', ' ')
            parts = clean_raw.split()
            if len(parts) >= 4:
                vec = tuple(float(p) for p in parts[:4])
                vec = tuple(max(0.0, min(1.0, v)) for v in vec)
                return vec  # type: ignore
            print("⚠️ 숫자 4개가 필요합니다.")
        except ValueError:
            print("⚠️ 숫자가 아닙니다.")


# ============================================================
# [PART 2] Core utils + K dynamics (ver.theta style)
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
# [PART 3] SNN Core
# ============================================================
@dataclass
class DataBox:
    __slots__ = ['K', 'V', 'trace', 'IPT']
    K: float
    V: Vec4
    trace: List[str]
    IPT: str

@dataclass
class Edge:
    __slots__ = ['src', 'dst', 'W']
    src: "Neuron"
    dst: "Neuron"
    W: float

    def send(self, box: DataBox) -> None:
        self.dst._next_inbox.append((box, self))

@dataclass(eq=False)
class Neuron:
    __slots__ = [
        'name', 'kind', 'position',
        'threshold', 'W',
        '_inbox', '_next_inbox', 'outgoing', 'incoming',
        'off_ticks', 'alpha_exc', 'beta_inh', 'fatigue', 'base_threshold',
        'memory', 'memory_threshold'
    ]

    name: str
    kind: str
    position: Tuple[float, float]

    threshold: float
    W: float
    _inbox: deque
    _next_inbox: deque
    outgoing: List[Edge]
    incoming: List[Edge]

    off_ticks: int
    alpha_exc: float
    beta_inh: float
    fatigue: float
    base_threshold: float

    memory: deque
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

        for box, edge in self._inbox:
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

    def wire_randomly(self, p: float = 0.5, seed: int = 42):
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
# [PART 4] Emotion Dynamics
# ============================================================
def setup_brain(n_neurons=5, seed=42):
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

def generate_prompt(user_text: str, vec: Vec4, steps: int) -> str:
    D, S, NE, M = vec
    moods = []
    if D > 0.7: moods.append("기대와 즐거움")
    elif D < 0.3: moods.append("흥미 저하")

    if S > 0.7: moods.append("안정과 신뢰")
    elif S < 0.3: moods.append("불안정함")

    if NE > 0.7: moods.append("긴장·짜증·방어적 상태")
    elif NE < 0.3: moods.append("긴장 완화")

    if M > 0.7: moods.append("실망·상처·회피 욕구")
    elif M < 0.3: moods.append("가벼움")

    mood_str = ", ".join(moods) if moods else "복합적이고 애매한 상태"
    depth_desc = "깊은 고뇌" if steps > 50 else ("적당한 생각" if steps > 25 else "직관적 반응")

    return f"""
[LLM 페르소나 지시문]
당신은 감정을 느끼는 인공 생명체이다.

[뇌 상태 수치]
- 도파민 D (보상/기대): {D:.2f}
- 세로토닌 S (안정/신뢰): {S:.2f}
- 노르에피네프린 NE (긴장/짜증): {NE:.2f}
- 멜라토닌 M (실망/우울/회피): {M:.2f}

[정성 요약]
- 전반적인 정서 기조: {mood_str}
- 최근 사고 깊이: {steps}단계의 신경망 경로 → {depth_desc}

[표현 강도 가이드]
1. NE와 M이 높을수록 말투가 더 직설적이고, 차갑고, 거칠어져도 좋다.
2. 상대를 똑바로 찌르는 말, 서운함이 드러나는 말, 상처받은 티가 나는 반응은 허용된다.

[연기 지침]
- 수치를 설명하지 말 것. 자연스럽게 한 번만 답할 것.

[입력 문장]
"{user_text}"

위 정보를 모두 반영하여, 당신의 현재 감정 상태에 어울리는 한 번의 답변만 생성하라.
"""


# ============================================================
# [PART 5] LIVE VIZ (time-based speed-up)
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

def build_fixed_layout(net: Network, seed: int = 777):
    G = nx.DiGraph()
    for n in net.neurons:
        G.add_node(n.name, kind=n.kind)
    for n in net.neurons:
        for e in n.outgoing:
            G.add_edge(e.src.name, e.dst.name)
    pos = nx.spring_layout(G, seed=seed)
    return G, pos

def edges_snapshot(net: Network) -> set[tuple[str, str]]:
    s = set()
    for n in net.neurons:
        for e in n.outgoing:
            s.add((e.src.name, e.dst.name))
    return s

def simulate_with_live_viz_timebased(
    net: Network,
    chem_turn: Vec4,
    pos: Dict[str, np.ndarray],
    max_ticks: int = 200,
    trail_ticks: int = 10,
    tick_sample_limit: int = 120,
    # --- 여기 두 개가 "CPU/속도 노브" ---
    sim_ticks_per_sec: int = 1400,     # 올리면 CPU 더 씀 + 시뮬 더 빨라짐
    packet_speed_per_sec: float = 3.2, # 올리면 박스가 간선 위 더 빨리 움직임
    # 렌더 fps
    target_fps: int = 60,
    # 프레임당 tick 상한(너무 몰아쳐서 UI 죽는거 방지)
    max_ticks_per_frame: int = 80,
) -> Tuple[Optional[Vec4], int, List[int], List[int]]:
    """
    반환: brain_vec(or None), steps_taken, flow_ticks, flow_actives
    """
    max_age = max(1, trail_ticks)  # age 단위는 "tick" 기준으로 관리

    # 잔상(틱 단위)
    active_edge_age: Dict[tuple[str, str], int] = {}
    active_edge_info: Dict[tuple[str, str], Dict[str, Any]] = {}
    active_node_age: Dict[str, int] = {}
    node_recent_emo_sum: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    node_cum_ema: Dict[str, float] = defaultdict(float)

    packets: List[Dict[str, Any]] = []  # src,dst,t,K,label

    flow_ticks: List[int] = []
    flow_actives: List[int] = []

    tick_i = 0
    result_vec: Optional[Vec4] = None
    result_steps = max_ticks

    # 그림 세팅
    fig, ax = plt.subplots(figsize=(11, 9))
    # ===== 화면이 확대되지 않게: 전체 그래프 bounding box로 축 고정 =====
    xs_all = [pos[name][0] for name in pos.keys()]
    ys_all = [pos[name][1] for name in pos.keys()]

    xmin, xmax = min(xs_all), max(xs_all)
    ymin, ymax = min(ys_all), max(ys_all)

    # 여백(패킷/화살표 끝이 잘리지 않게)
    pad = 0.12 * max(xmax - xmin, ymax - ymin, 1e-6)

    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)

    # matplotlib가 이후에 자동으로 축 바꾸지 못하게 고정
    ax.set_autoscale_on(False)

    ax.axis("off")

    edge_patches: List[FancyArrowPatch] = []

    node_fill_scat = ax.scatter([], [], s=[], alpha=1.0, zorder=3)
    node_ring_scat = ax.scatter([], [], s=[], alpha=1.0, zorder=4)
    packet_scat = ax.scatter([], [], s=[], alpha=0.95, zorder=5)

    def clear_edges():
        nonlocal edge_patches
        for p in edge_patches:
            try:
                p.remove()
            except Exception:
                pass
        edge_patches = []

    def age_trails():
        # tick 단위로 age 올리고 제거
        for e in list(active_edge_age.keys()):
            active_edge_age[e] += 1
            if active_edge_age[e] > max_age:
                active_edge_age.pop(e, None)
                active_edge_info.pop(e, None)
        for n in list(active_node_age.keys()):
            active_node_age[n] += 1
            if active_node_age[n] > max_age:
                active_node_age.pop(n, None)
                # recent emo는 조금 남겨도 되지만, 여기선 정리
                node_recent_emo_sum.pop(n, None)

        # 노드 누적은 EMA decay
        for n in list(node_cum_ema.keys()):
            node_cum_ema[n] *= 0.95

        # recent emo decay(링 색이 덜 깜빡이게)
        for n in list(node_recent_emo_sum.keys()):
            node_recent_emo_sum[n] = [v * 0.60 for v in node_recent_emo_sum[n]]

    def render_edges():
        clear_edges()
        # 활성 간선만 그림
        for (u, v), age in active_edge_age.items():
            if u not in pos or v not in pos:
                continue
            info = active_edge_info.get((u, v), {})
            life = max(0.0, 1.0 - age / (max_age + 1e-9))

            label = int(info.get("label", 1))
            col = EMO_COL.get(label, (0.8, 0.8, 0.8))
            K = float(info.get("K", 0.5))
            k_norm = min(1.0, max(0.0, K / 2.0))  # K_MAX=2

            lw = 0.3 + 3.0 * life * (0.4 + 0.6 * k_norm)
            alpha = 0.06 + 0.90 * life

            x1, y1 = pos[u]; x2, y2 = pos[v]
            patch = FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle='-|>',
                mutation_scale=10 + 10 * life,
                linewidth=lw,
                color=col,
                alpha=alpha,
                zorder=2
            )
            ax.add_patch(patch)
            edge_patches.append(patch)

    def render_nodes():
        # 누적 fill
        vals = list(node_cum_ema.values())
        vmax = max(vals) if vals else 1.0
        vmax = max(vmax, 1e-9)

        xs_f, ys_f, s_f, c_f = [], [], [], []
        for n in net.neurons:
            name = n.name
            if name not in pos:
                continue
            v = float(node_cum_ema.get(name, 0.0))
            v_norm = math.log1p(v) / math.log1p(vmax)
            if v_norm < 0.02:
                continue
            x, y = pos[name]
            xs_f.append(x); ys_f.append(y)
            s_f.append(12 + 240 * v_norm)
            base = KIND_COL.get(n.kind, (0.8, 0.8, 0.8))
            c_f.append((base[0], base[1], base[2], 0.10 + 0.65 * v_norm))

        if xs_f:
            node_fill_scat.set_offsets(np.column_stack([xs_f, ys_f]))
            node_fill_scat.set_sizes(s_f)
            node_fill_scat.set_facecolors(c_f)
            node_fill_scat.set_edgecolors([(0, 0, 0, 0.10) for _ in c_f])
            node_fill_scat.set_linewidths(0.4)
        else:
            node_fill_scat.set_offsets(np.zeros((0, 2)))
            node_fill_scat.set_sizes([])
            node_fill_scat.set_facecolors([])

        # 최근 ring
        xs_r, ys_r, s_r, ec_r, lw_r = [], [], [], [], []
        for name, age in active_node_age.items():
            if name not in pos:
                continue
            life = max(0.0, 1.0 - age / (max_age + 1e-9))
            x, y = pos[name]
            xs_r.append(x); ys_r.append(y)
            s_r.append(70 + 280 * life)

            emo_sum = node_recent_emo_sum.get(name, [0.0, 0.0, 0.0, 0.0])
            label = int(np.argmax(emo_sum)) if sum(emo_sum) > 1e-9 else 1
            col = EMO_COL.get(label, (1, 1, 1))
            ec_r.append((col[0], col[1], col[2], 0.15 + 0.85 * life))
            lw_r.append(0.8 + 2.2 * life)

        if xs_r:
            node_ring_scat.set_offsets(np.column_stack([xs_r, ys_r]))
            node_ring_scat.set_sizes(s_r)
            node_ring_scat.set_facecolors([(0, 0, 0, 0) for _ in xs_r])
            node_ring_scat.set_edgecolors(ec_r)
            node_ring_scat.set_linewidths(lw_r)
        else:
            node_ring_scat.set_offsets(np.zeros((0, 2)))
            node_ring_scat.set_sizes([])
            node_ring_scat.set_facecolors([])
            node_ring_scat.set_edgecolors([])

    def render_packets():
        xs, ys, ss, cols = [], [], [], []
        for p in packets:
            u, v, t = p["src"], p["dst"], p["t"]
            if u not in pos or v not in pos:
                continue
            x1, y1 = pos[u]; x2, y2 = pos[v]
            x = x1 * (1 - t) + x2 * t
            y = y1 * (1 - t) + y2 * t
            xs.append(x); ys.append(y)

            K = float(p["K"])
            k_norm = min(1.0, max(0.0, K / 2.0))
            ss.append(10 + 95 * k_norm)

            label = int(p["label"])
            col = EMO_COL.get(label, (1, 1, 1))
            cols.append((col[0], col[1], col[2], 0.9))

        if xs:
            packet_scat.set_offsets(np.column_stack([xs, ys]))
            packet_scat.set_sizes(ss)
            packet_scat.set_facecolors(cols)
            packet_scat.set_edgecolors([(0, 0, 0, 0.15) for _ in cols])
            packet_scat.set_linewidths(0.3)
        else:
            packet_scat.set_offsets(np.zeros((0, 2)))
            packet_scat.set_sizes([])
            packet_scat.set_facecolors([])

    # ---- 시간 기반 상태 ----
    last_t = time.perf_counter()
    tick_accum = 0.0

    interval_ms = int(1000 / max(10, target_fps))

    def update(_frame):
        nonlocal last_t, tick_accum, tick_i, result_vec, result_steps

        # 시간 측정
        now = time.perf_counter()
        dt = now - last_t
        last_t = now
        dt = min(dt, 0.2)  # 탭 전환 같은 경우 폭주 방지

        # 패킷은 dt 기반 이동(부드러움 핵심)
        for p in packets:
            p["t"] = min(1.0, p["t"] + dt * packet_speed_per_sec)

        # 이번 프레임에 처리할 tick 수 계산(=CPU를 더 쓰는 핵심)
        tick_accum += dt * sim_ticks_per_sec
        ticks_to_run = int(min(max_ticks_per_frame, tick_accum))
        tick_accum -= ticks_to_run

        # tick 여러 번 실행
        for _ in range(ticks_to_run):
            if tick_i >= max_ticks:
                break

            net.tick(global_chem=chem_turn)
            tick_i += 1

            # 잔상 age는 "tick마다" 올리는게 더 자연스러움
            age_trails()

            # tick에서 발생한 흐름 수집(_next_inbox)
            best_per_edge: Dict[tuple[str, str], Tuple[float, Vec4]] = {}
            active_neuron_count = 0

            for dst in net.neurons:
                if not dst._next_inbox:
                    continue
                active_neuron_count += 1
                for (box, edge) in list(dst._next_inbox):
                    key = (edge.src.name, edge.dst.name)
                    cur = best_per_edge.get(key)
                    if cur is None or box.K > cur[0]:
                        best_per_edge[key] = (box.K, box.V)

            if tick_i % 5 == 0:
                flow_ticks.append(tick_i)
                flow_actives.append(active_neuron_count)

            items = [(uv[0], uv[1], kv[0], kv[1]) for uv, kv in best_per_edge.items()]
            items.sort(key=lambda x: x[2], reverse=True)
            items = items[:tick_sample_limit]

            for (src, dst, K, V) in items:
                lbl = emo_argmax(V)
                packets.append({"src": src, "dst": dst, "t": 0.0, "K": K, "label": lbl})

                active_edge_age[(src, dst)] = 0
                active_edge_info[(src, dst)] = {"label": lbl, "K": K}

                active_node_age[src] = 0
                active_node_age[dst] = 0
                node_recent_emo_sum[src][lbl] += float(K) * 0.25
                node_recent_emo_sum[dst][lbl] += float(K) * 0.9

                node_cum_ema[src] += 0.20 + 0.8 * (K / K_MAX)
                node_cum_ema[dst] += 0.30 + 1.1 * (K / K_MAX)

            # 패킷 정리(너무 많으면 프레임 드랍)
            if len(packets) > 1800:
                packets[:] = packets[-1800:]
            if tick_i % 8 == 0:
                moving = [p for p in packets if p["t"] < 1.0]
                done = [p for p in packets if p["t"] >= 1.0]
                packets[:] = moving + done[-220:]

            # 도착 체크
            if net.arrived and net.arrival_box:
                result_steps = len(net.arrival_box.trace)
                result_vec = net.arrival_box.V
                result_vec = tuple(clamp(0.5 + (v - 0.5) * 0.5, 0.0, 1.0) for v in result_vec)  # type: ignore
                ani.event_source.stop()
                break
        ax.set_autoscale_on(False)

        # 렌더
        render_edges()
        render_nodes()
        render_packets()

        ax.set_title(
            f"LIVE FLOW (time-based) | tick={tick_i}/{max_ticks} | "
            f"ticks/sec={sim_ticks_per_sec} | packets={len(packets)} | arrived={net.arrived}"
        )

        if tick_i >= max_ticks and not net.arrived:
            try:
                ani.event_source.stop()
            except Exception:
                pass

        return (packet_scat, node_ring_scat, node_fill_scat, *edge_patches)

    ani = FuncAnimation(fig, update, interval=interval_ms, blit=False)
    plt.show()

    return result_vec, result_steps, flow_ticks, flow_actives


# ============================================================
# [PART 6] CSV/Plot (원래 코드 유지)
# ============================================================
def plot_mood_trajectories(mood_history: List[Vec4],
                           raw_history: List[Vec4],
                           brain_history: List[Vec4]):
    if not mood_history:
        print("⚠️ 시각화할 감정 데이터가 없습니다.")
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
    plt.plot(turns, D_m, marker='o', label='D (mood)')
    plt.plot(turns, S_m, marker='o', label='S (mood)')
    plt.plot(turns, NE_m, marker='o', label='NE (mood)')
    plt.plot(turns, M_m, marker='o', label='M (mood)')
    plt.ylim(0, 1)
    plt.ylabel("current_mood")
    plt.title("Emotional Trajectory (current_mood)")
    plt.legend(loc='best')

    plt.subplot(3, 1, 2)
    plt.plot(turns, D_r, marker='.', linestyle='--', label='D (raw)')
    plt.plot(turns, S_r, marker='.', linestyle='--', label='S (raw)')
    plt.plot(turns, NE_r, marker='.', linestyle='--', label='NE (raw)')
    plt.plot(turns, M_r, marker='.', linestyle='--', label='M (raw)')
    plt.ylim(0, 1)
    plt.ylabel("raw_vec")
    plt.title("Input Emotion (raw_vec)")
    plt.legend(loc='best')

    plt.subplot(3, 1, 3)
    plt.plot(turns, D_b, marker='.', linestyle='--', label='D (brain)')
    plt.plot(turns, S_b, marker='.', linestyle='--', label='S (brain)')
    plt.plot(turns, NE_b, marker='.', linestyle='--', label='NE (brain)')
    plt.plot(turns, M_b, marker='.', linestyle='--', label='M (brain)')
    plt.ylim(0, 1)
    plt.xlabel("turn")
    plt.ylabel("brain_vec")
    plt.title("SNN Output Emotion (brain_vec)")
    plt.legend(loc='best')

    plt.tight_layout()
    plt.show()

def plot_flow_over_ticks(flow_ticks: List[int],
                         flow_active_counts: List[int]):
    if not flow_ticks:
        print("⚠️ 시각화할 흐름 데이터가 없습니다.")
        return

    plt.figure(figsize=(8, 4))
    plt.plot(flow_ticks, flow_active_counts, marker='o')
    plt.xlabel("Tick")
    plt.ylabel("Active Neurons")
    plt.title("Network Activity Over Ticks (Last Turn)")
    plt.tight_layout()
    plt.show()

def export_logs_to_csv(filename: str,
                       mood_history: List[Vec4],
                       raw_history: List[Vec4],
                       brain_history: List[Vec4],
                       steps_history: List[int],
                       text_history: List[str]):
    if not mood_history:
        print("⚠️ 저장할 데이터가 없습니다.")
        return

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "turn",
            "user_text",
            "raw_D", "raw_S", "raw_NE", "raw_M",
            "brain_D", "brain_S", "brain_NE", "brain_M",
            "mood_D", "mood_S", "mood_NE", "mood_M",
            "steps"
        ])
        for i in range(len(mood_history)):
            rD, rS, rNE, rM = raw_history[i]
            bD, bS, bNE, bM = brain_history[i]
            mD, mS, mNE, mM = mood_history[i]
            writer.writerow([
                i + 1,
                text_history[i],
                f"{rD:.3f}", f"{rS:.3f}", f"{rNE:.3f}", f"{rM:.3f}",
                f"{bD:.3f}", f"{bS:.3f}", f"{bNE:.3f}", f"{bM:.3f}",
                f"{mD:.3f}", f"{mS:.3f}", f"{mNE:.3f}", f"{mM:.3f}",
                steps_history[i],
            ])

    print(f"✅ 로그가 '{filename}' 파일에 저장되었다.")


# ============================================================
# [PART 7] Main Loop (theta + live viz)
# ============================================================
def main():
    print(f"\n🧠 [Neuro-Chatbot: SPEED & MAZE EDITION + theta + LIVE VIZ(time-based)]")
    print("   - 160 Neurons / Sparse Connectivity (p=0.05).")
    print("   - K dynamics [0,2] + connection plasticity + positions + neuron memory.")
    print("   - LIVE VIZ: 노드/간선/박스 이동 + CPU 더 써서 더 빠르고 부드럽게.\n")

    # --- 라이브 viz 토글 ---
    VISUALIZE_LIVE = True

    # --- “CPU/속도 노브” (여기 조절하면 됨) ---
    # --- “느리고 부드럽게” 프리셋 ---
    SIM_TICKS_PER_SEC = 260        # (기존 1800)  -> 확실히 느리게
    PACKET_SPEED_PER_SEC = 0.85    # (기존 3.5)   -> 이동이 눈에 보이게
    TICK_SAMPLE_LIMIT = 90         # (기존 120)   -> 프레임 가벼움
    TRAIL_TICKS = 18               # 잔상 조금 더 길게


    net, s_node, t_node = setup_brain(n_neurons=500, seed=777)

    # 레이아웃 1회 고정(가소성 있어도 좌표는 그대로)
    _, pos = build_fixed_layout(net, seed=777)

    current_mood: Vec4 = (0.5, 0.5, 0.5, 0.5)

    mood_history: List[Vec4] = []
    raw_history: List[Vec4] = []
    brain_history: List[Vec4] = []
    steps_history: List[int] = []
    text_history: List[str] = []

    last_flow_ticks: List[int] = []
    last_flow_actives: List[int] = []

    while True:
        print(f"\n[Brain State] D:{current_mood[0]:.2f} S:{current_mood[1]:.2f} NE:{current_mood[2]:.2f} M:{current_mood[3]:.2f}")

        user_input = input("👤 You: ").strip()
        if user_input.lower() in ["quit", "exit"]:
            break
        if not user_input:
            continue

        raw_vec = get_manual_vector(user_input)
        chem_turn = mix_emotions(raw_vec, current_mood)

        K0 = clamp(K0_BASE + K0_NE_SCALE * chem_turn[2], K_MIN, K_MAX)
        box = DataBox(K=K0, V=chem_turn, trace=["Input"], IPT=user_input)
        net.inject(s_node, box)

        print("\n   🧠 Simulating...")

        if VISUALIZE_LIVE:
            brain_vec, steps_taken, flow_ticks, flow_actives = simulate_with_live_viz_timebased(
                net=net,
                chem_turn=chem_turn,
                pos=pos,
                max_ticks=200,
                trail_ticks=TRAIL_TICKS,
                tick_sample_limit=TICK_SAMPLE_LIMIT,
                sim_ticks_per_sec=SIM_TICKS_PER_SEC,
                packet_speed_per_sec=PACKET_SPEED_PER_SEC,
                target_fps=60,
                max_ticks_per_frame=10,
            )

            if net.arrived and net.arrival_box and brain_vec is not None:
                print(f"   >>> ✅ SIGNAL ARRIVED at Node {net.terminal.name} (Steps: {steps_taken}) <<<")
            else:
                print(f"   >>> ❌ SIGNAL LOST (Complex thought process) <<<")
                d, s, ne, m = current_mood
                brain_vec = (d * 0.95, s * 0.95, clamp(ne + 0.05), clamp(m + 0.05))
                steps_taken = 200

            last_flow_ticks = flow_ticks
            last_flow_actives = flow_actives

        else:
            # 라이브 꺼진 빠른 실행
            brain_vec = current_mood
            steps_taken = 0
            for i in range(200):
                net.tick(global_chem=chem_turn)
                if net.arrived and net.arrival_box:
                    steps_taken = len(net.arrival_box.trace)
                    brain_vec = net.arrival_box.V
                    brain_vec = tuple(clamp(0.5 + (v - 0.5) * 0.5, 0.0, 1.0) for v in brain_vec)  # type: ignore
                    break
            else:
                d, s, ne, m = current_mood
                brain_vec = (d * 0.95, s * 0.95, clamp(ne + 0.05), clamp(m + 0.05))
                steps_taken = 200

        # drama blend (원래 유지)
        pos_raw = (raw_vec[0] + raw_vec[1]) * 0.5
        neg_raw = (raw_vec[2] + raw_vec[3]) * 0.5
        emotion_strength = max(abs(pos_raw - neg_raw), 0.2)
        w_raw = clamp(0.7 + 0.2 * emotion_strength, 0.7, 0.9)
        w_brain = 1.0 - w_raw

        target_vec: Vec4 = tuple(w_raw * raw_vec[i] + w_brain * brain_vec[i] for i in range(4))  # type: ignore
        current_mood = mix_emotions(target_vec, current_mood)

        raw_history.append(raw_vec)
        brain_history.append(brain_vec)
        mood_history.append(current_mood)
        steps_history.append(steps_taken)
        text_history.append(user_input)

        print("\n" + "="*50)
        print(generate_prompt(user_input, current_mood, steps_taken))
        print("="*50 + "\n")

    # 종료 후 로그/그래프
    if mood_history:
        try:
            export_logs_to_csv("emotion_log.csv", mood_history, raw_history, brain_history, steps_history, text_history)
        except Exception as e:
            print("CSV 저장 중 오류:", e)

        try:
            plot_mood_trajectories(mood_history, raw_history, brain_history)
        except Exception as e:
            print("감정 그래프 생성 중 오류:", e)

        try:
            plot_flow_over_ticks(last_flow_ticks, last_flow_actives)
        except Exception as e:
            print("흐름 그래프 생성 중 오류:", e)

if __name__ == "__main__":
    main()
