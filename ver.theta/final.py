# -*- coding: utf-8 -*-
"""
Neuro-Chatbot with Live Brain Visualization (ver.theta/final)
"""
from __future__ import annotations

import os
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import networkx as nx
import requests
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtCore, QtGui, QtWidgets

matplotlib.use("QtAgg")

Vec4 = Tuple[float, float, float, float]


# ============================================================
# (B) LLM (Ollama)
# ============================================================
class LLMClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    def _post(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=60,
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def estimate_emotion(self, message: str) -> str:
        prompt = (
            "너는 인간과 대화 중인 인공 생명체다. "
            "사용자 메시지를 읽고, 너의 내부 감정 상태를 0.0~1.0 범위의 숫자로 추정해라. "
            "반드시 숫자 4개만 공백으로 출력한다. 설명 금지.\n\n"
            "형식: D S NE M\n"
            f"사용자 메시지: {message}\n"
        )
        return self._post(prompt).strip()

    def generate_reply(self, message: str, emotion: Vec4) -> str:
        d, s, ne, m = emotion
        prompt = (
            "너는 감정을 가진 인공 생명체다. 내부 구조나 시스템 설명은 하지 않는다. "
            "감정값을 참고해 말투와 길이를 조절하고, 자연스럽게 대화형 응답만 생성한다.\n\n"
            f"감정값: D={d:.2f}, S={s:.2f}, NE={ne:.2f}, M={m:.2f}\n"
            f"사용자 메시지: {message}\n"
        )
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


class LLMWorker(QtCore.QThread):
    emotion_ready = QtCore.Signal(tuple)
    reply_ready = QtCore.Signal(str)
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
            reply = self.client.generate_reply(self.message, emotion)
            self.reply_ready.emit(reply)
        except Exception as exc:  # noqa: BLE001
            self.error.emit(str(exc))


# ============================================================
# (C) Emotion -> SNN Simulation
# ============================================================
@dataclass
class DataBox:
    edge: Tuple[int, int]
    progress: float
    k: float
    emotion: Vec4


class SNNEngine:
    def __init__(self, node_count: int = 16) -> None:
        self.graph = nx.DiGraph()
        self.positions: Dict[int, Tuple[float, float]] = {}
        self.node_types: Dict[int, str] = {}
        self.node_activity: Dict[int, float] = {}
        self.data_boxes: List[DataBox] = []
        self.emotion: Vec4 = (0.5, 0.5, 0.5, 0.5)
        self._init_graph(node_count)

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

    def set_emotion(self, emotion: Vec4) -> None:
        self.emotion = emotion

    def inject(self, intensity: float = 1.0) -> None:
        src = random.choice(list(self.graph.nodes))
        for dst in self.graph.successors(src):
            self.data_boxes.append(
                DataBox(edge=(src, dst), progress=0.0, k=intensity, emotion=self.emotion)
            )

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


# ============================================================
# (D) Live Visualization
# ============================================================
class LiveVisualization(QtWidgets.QWidget):
    def __init__(self, engine: SNNEngine, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.figure = Figure(figsize=(5, 4))
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.canvas)
        self.axes = self.figure.add_subplot(111)
        self.axes.set_axis_off()
        self.axes.set_xlim(0, 1)
        self.axes.set_ylim(0, 1)
        self._bg = None
        self.node_scat = self._init_nodes()
        self.edge_lc = self._init_edges()
        self.packet_scat = self.axes.scatter([], [], s=[], c=[], alpha=0.9)
        self.canvas.draw()
        self._bg = self.canvas.copy_from_bbox(self.axes.bbox)
        self.canvas.mpl_connect("resize_event", self._on_resize)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.render)
        self.timer.start()

    def _init_nodes(self) -> matplotlib.collections.PathCollection:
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
        return nx.draw_networkx_nodes(
            self.engine.graph,
            pos,
            node_color=node_colors,
            node_size=node_sizes,
            ax=self.axes,
        )

    def _init_edges(self) -> matplotlib.collections.LineCollection:
        pos = self.engine.positions
        edge_colors = []
        for u, v in self.engine.graph.edges:
            weight = self.engine.graph[u][v]["weight"]
            intensity = max(0.2, min(1.0, weight / 1.5))
            edge_colors.append((0.2, 0.2, 0.2, intensity))
        return nx.draw_networkx_edges(
            self.engine.graph,
            pos,
            edge_color=edge_colors,
            arrows=False,
            ax=self.axes,
        )

    def _on_resize(self, _event: matplotlib.backend_bases.ResizeEvent) -> None:
        self._bg = None

    def _on_draw(self, event: matplotlib.backend_bases.DrawEvent) -> None:
        if event.canvas is self.canvas:
            self._bg = self.canvas.copy_from_bbox(self.axes.bbox)

    def render(self) -> None:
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
        self.node_scat.set_sizes(node_sizes)
        self.node_scat.set_facecolor(node_colors)
        packet_offsets = []
        packet_sizes = []
        packet_colors = []
        for box in self.engine.data_boxes:
            start = pos[box.edge[0]]
            end = pos[box.edge[1]]
            x = start[0] + (end[0] - start[0]) * box.progress
            y = start[1] + (end[1] - start[1]) * box.progress
            color = emotion_color(box.emotion)
            size = 30 + box.k * 40
            packet_offsets.append((x, y))
            packet_sizes.append(size)
            packet_colors.append(color)
        if packet_offsets:
            self.packet_scat.set_offsets(packet_offsets)
        else:
            self.packet_scat.set_offsets(np.empty((0, 2)))
        self.packet_scat.set_sizes(packet_sizes)
        if packet_colors:
            self.packet_scat.set_facecolor(packet_colors)
        if self._bg is None:
            self.canvas.draw()
            self._bg = self.canvas.copy_from_bbox(self.axes.bbox)
        self.canvas.restore_region(self._bg)
        self.axes.draw_artist(self.edge_lc)
        self.axes.draw_artist(self.node_scat)
        self.axes.draw_artist(self.packet_scat)
        self.canvas.blit(self.axes.bbox)


# ============================================================
# (A) GUI - Chat UI
# ============================================================
class ChatWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Neuro-Chatbot")
        self.resize(1100, 700)
        self.llm_client = LLMClient()
        self.snn = SNNEngine(node_count=18)
        self.snn_worker = SNNWorker(self.snn)
        self.snn_worker.start()
        self.current_worker: Optional[LLMWorker] = None
        self.thinking_block: Optional[int] = None
        self._build_ui()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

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

        slider_group = QtWidgets.QGroupBox("Emotion Vector")
        slider_layout = QtWidgets.QGridLayout(slider_group)
        self.sliders: Dict[str, QtWidgets.QSlider] = {}
        for idx, key in enumerate(["D", "S", "NE", "M"]):
            label = QtWidgets.QLabel(key)
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(50)
            slider.valueChanged.connect(self.on_slider_change)
            self.sliders[key] = slider
            slider_layout.addWidget(label, idx, 0)
            slider_layout.addWidget(slider, idx, 1)
        left_layout.addWidget(slider_group)

        layout.addWidget(left_panel, 2)
        layout.addWidget(LiveVisualization(self.snn), 3)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.snn_worker.stop()
        self.snn_worker.wait(2000)
        super().closeEvent(event)

    def on_send(self) -> None:
        message = self.input_box.text().strip()
        if not message or self.current_worker is not None:
            return
        self.input_box.clear()
        self.append_chat("User", message)
        self.append_thinking()
        self.current_worker = LLMWorker(self.llm_client, message)
        self.current_worker.emotion_ready.connect(self.on_emotion_ready)
        self.current_worker.reply_ready.connect(self.on_reply_ready)
        self.current_worker.error.connect(self.on_llm_error)
        self.current_worker.start()

    def on_emotion_ready(self, emotion: Vec4) -> None:
        for key, value in zip(["D", "S", "NE", "M"], emotion):
            slider = self.sliders[key]
            slider.blockSignals(True)
            slider.setValue(int(value * 100))
            slider.blockSignals(False)
        self.snn.set_emotion(emotion)
        self.snn.inject(intensity=1.0)
        self.clear_thinking()

    def on_reply_ready(self, reply: str) -> None:
        self.clear_thinking()
        self.append_chat("Neuro", reply)
        self.current_worker = None

    def on_llm_error(self, message: str) -> None:
        self.clear_thinking()
        self.append_chat("System", f"LLM 오류: {message}")
        self.current_worker = None

    def on_slider_change(self) -> None:
        emotion = tuple(self.sliders[key].value() / 100.0 for key in ["D", "S", "NE", "M"])  # type: ignore
        self.snn.set_emotion(emotion)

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


# ============================================================
# Utilities
# ============================================================
import math


def emotion_color(emotion: Vec4) -> str:
    labels = ["D", "S", "NE", "M"]
    max_index = max(range(4), key=lambda i: emotion[i])
    palette = {
        "D": "#ff8787",
        "S": "#69db7c",
        "NE": "#4dabf7",
        "M": "#b197fc",
    }
    return palette[labels[max_index]]


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    window = ChatWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
