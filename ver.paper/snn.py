# -*- coding: utf-8 -*-
"""Simple SNN-based emotion pipeline implementation.

Implements:
- Emotion vectorization (D, S, NE, M)
- Sparse spiking neural network with excitatory/inhibitory/modulatory neurons
- IPT stack memory
- Structural plasticity (connection strengthening/weakening)
- Emotion state inertia blending
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Sequence, Tuple
import math
import random
from collections import deque

Vec4 = Tuple[float, float, float, float]


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def clamp_vec(vec: Vec4, lo: float = 0.0, hi: float = 1.0) -> Vec4:
    return tuple(clamp(v, lo, hi) for v in vec)  # type: ignore


def lerp_vec(a: Vec4, b: Vec4, t: float) -> Vec4:
    return tuple(a[i] * (1.0 - t) + b[i] * t for i in range(4))  # type: ignore


def mean_abs_offset(vec: Vec4, center: float = 0.5) -> float:
    return sum(abs(v - center) for v in vec) / 4.0


@dataclass(frozen=True)
class EmotionRule:
    tokens: Sequence[str]
    vector: Vec4


class EmotionVectorizer:
    """Rule-based vectorizer for emotion signals.

    Defaults to a small keyword mapping to approximate the example table.
    """

    def __init__(self, rules: Iterable[EmotionRule] | None = None) -> None:
        if rules is None:
            rules = [
                EmotionRule(tokens=("좋아", "잘했", "훌륭"), vector=(0.8, 0.7, 0.1, 0.1)),
                EmotionRule(tokens=("싫어", "미워", "거부"), vector=(0.1, 0.1, 0.7, 0.8)),
                EmotionRule(tokens=("미안", "죄송"), vector=(0.3, 0.6, 0.2, 0.2)),
                EmotionRule(tokens=("왜", "답", "안해", "안 해"), vector=(0.1, 0.1, 0.6, 0.3)),
            ]
        self.rules = list(rules)

    def vectorize(self, text: str) -> Vec4:
        matches: List[Vec4] = []
        lowered = text.strip()
        for rule in self.rules:
            if any(token in lowered for token in rule.tokens):
                matches.append(rule.vector)
        if not matches:
            return (0.5, 0.5, 0.5, 0.5)
        avg = tuple(sum(v[i] for v in matches) / len(matches) for i in range(4))
        return clamp_vec(avg)


@dataclass
class Edge:
    src: "Neuron"
    dst: "Neuron"
    weight: float


@dataclass
class Signal:
    vector: Vec4
    weight: float


class Neuron:
    def __init__(self, name: str, kind: str, threshold: float, refractory: int) -> None:
        self.name = name
        self.kind = kind
        self.base_threshold = threshold
        self.threshold = threshold
        self.refractory = refractory
        self.refractory_left = 0
        self.outgoing: List[Edge] = []
        self.incoming: List[Edge] = []
        self.buffer: Deque[Signal] = deque()

    def reset(self) -> None:
        self.refractory_left = 0
        self.buffer.clear()

    def enqueue(self, signal: Signal) -> None:
        self.buffer.append(signal)

    def can_spike(self) -> bool:
        return self.refractory_left == 0

    def tick_refractory(self) -> None:
        if self.refractory_left > 0:
            self.refractory_left -= 1

    def set_refractory(self) -> None:
        self.refractory_left = self.refractory

    def integrate(self) -> Vec4 | None:
        if not self.buffer:
            return None
        total_weight = sum(signal.weight for signal in self.buffer)
        if total_weight <= 0.0:
            return None
        combined = tuple(
            sum(signal.vector[i] * signal.weight for signal in self.buffer) / total_weight
            for i in range(4)
        )
        self.buffer.clear()
        return clamp_vec(combined)

    def transform(self, vec: Vec4) -> Vec4:
        if self.kind == "exc":
            factor = 1.25
            return clamp_vec(tuple(0.5 + (v - 0.5) * factor for v in vec))
        if self.kind == "inh":
            factor = 0.75
            return clamp_vec(tuple(0.5 + (v - 0.5) * factor for v in vec))
        return vec

    def modulate(self, vec: Vec4) -> None:
        if self.kind != "mod":
            return
        d, s, ne, m = vec
        self.threshold = clamp(self.base_threshold + (s - 0.5) * 0.3 + (m - 0.5) * 0.3, 0.05, 0.9)
        if ne > 0.6:
            self.threshold = clamp(self.threshold - 0.1, 0.05, 0.9)


class SNN:
    def __init__(
        self,
        neuron_count: int = 160,
        exc_count: int = 100,
        inh_count: int = 30,
        mod_count: int = 30,
        connect_ratio: float = 0.05,
        ipt_max_len: int = 6,
        inertia: float = 0.7,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            random.seed(seed)
        if exc_count + inh_count + mod_count != neuron_count:
            raise ValueError("Neuron counts must sum to neuron_count.")

        self.neurons: List[Neuron] = []
        self.ipt: Deque[Vec4] = deque(maxlen=ipt_max_len)
        self.inertia = inertia
        self.state: Vec4 = (0.5, 0.5, 0.5, 0.5)

        self._build_neurons(exc_count, inh_count, mod_count)
        self._connect_sparse(connect_ratio)

    def _build_neurons(self, exc_count: int, inh_count: int, mod_count: int) -> None:
        for idx in range(exc_count):
            self.neurons.append(Neuron(f"E{idx}", "exc", threshold=0.25, refractory=1))
        for idx in range(inh_count):
            self.neurons.append(Neuron(f"I{idx}", "inh", threshold=0.2, refractory=2))
        for idx in range(mod_count):
            self.neurons.append(Neuron(f"M{idx}", "mod", threshold=0.3, refractory=1))

    def _connect_sparse(self, ratio: float) -> None:
        for src in self.neurons:
            for dst in self.neurons:
                if src is dst:
                    continue
                if random.random() <= ratio:
                    weight = random.uniform(0.4, 1.2)
                    edge = Edge(src=src, dst=dst, weight=weight)
                    src.outgoing.append(edge)
                    dst.incoming.append(edge)

    def reset(self) -> None:
        self.state = (0.5, 0.5, 0.5, 0.5)
        self.ipt.clear()
        for neuron in self.neurons:
            neuron.reset()

    def _ipt_blend(self, current: Vec4) -> Vec4:
        self.ipt.appendleft(current)
        weights = [math.exp(-0.6 * idx) for idx in range(len(self.ipt))]
        total = sum(weights)
        blended = tuple(
            sum(self.ipt[idx][i] * weights[idx] for idx in range(len(self.ipt))) / total
            for i in range(4)
        )
        return clamp_vec(blended)

    def _structural_plasticity(self, neuron: Neuron, delta: float) -> None:
        if not neuron.outgoing:
            return
        for edge in list(neuron.outgoing):
            edge.weight = clamp(edge.weight + (delta - 0.1) * 0.2, 0.05, 2.0)
            if edge.weight <= 0.08:
                neuron.outgoing.remove(edge)
                edge.dst.incoming.remove(edge)
        if delta > 0.3 and len(neuron.outgoing) < 20:
            candidates = [n for n in self.neurons if n is not neuron]
            if candidates:
                target = random.choice(candidates)
                edge = Edge(src=neuron, dst=target, weight=random.uniform(0.6, 1.2))
                neuron.outgoing.append(edge)
                target.incoming.append(edge)

    def step(self, input_vec: Vec4, ticks: int = 4) -> Vec4:
        blended_input = self._ipt_blend(input_vec)
        for neuron in self.neurons:
            neuron.enqueue(Signal(vector=blended_input, weight=1.0))

        last_outputs: List[Vec4] = []
        for _ in range(ticks):
            for neuron in self.neurons:
                neuron.tick_refractory()
                incoming = neuron.integrate()
                if incoming is None:
                    continue
                neuron.modulate(incoming)
                intensity = mean_abs_offset(incoming) * 2.0
                if neuron.can_spike() and intensity >= neuron.threshold:
                    output = neuron.transform(incoming)
                    neuron.set_refractory()
                    last_outputs.append(output)
                    delta = mean_abs_offset(output)
                    self._structural_plasticity(neuron, delta)
                    for edge in neuron.outgoing:
                        edge.dst.enqueue(Signal(vector=output, weight=edge.weight))

        if not last_outputs:
            current = blended_input
        else:
            current = tuple(sum(v[i] for v in last_outputs) / len(last_outputs) for i in range(4))
        self.state = lerp_vec(self.state, clamp_vec(current), 1.0 - self.inertia)
        return self.state


def run_pipeline(text: str, vectorizer: EmotionVectorizer, snn: SNN) -> Vec4:
    input_vec = vectorizer.vectorize(text)
    return snn.step(input_vec)
