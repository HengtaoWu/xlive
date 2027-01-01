from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort


SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
FRAME_MS = FRAME_SAMPLES / SAMPLE_RATE * 1_000


class ProbabilityModel(Protocol):
    def probability(self, frame: np.ndarray) -> float: ...


@dataclass(frozen=True, slots=True)
class BrowserVadConfig:
    positive_speech_threshold: float = 0.8
    negative_speech_threshold: float = 0.2
    pre_speech_pad_ms: int = 30
    redemption_ms: int = 1_000
    min_speech_ms: int = 250
    negative_frames_before_end: int = 50


class SileroV5:
    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Silero VAD model is missing: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._sample_rate = np.asarray(SAMPLE_RATE, dtype=np.int64)

    def probability(self, frame: np.ndarray) -> float:
        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError(f"Silero v5 requires {FRAME_SAMPLES} samples per frame")
        output, self._state = self._session.run(
            None,
            {
                "input": frame.reshape(1, -1).astype(np.float32, copy=False),
                "state": self._state,
                "sr": self._sample_rate,
            },
        )
        return float(output[0, 0])


class BrowserVad:
    def __init__(
        self,
        model: ProbabilityModel,
        config: BrowserVadConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or BrowserVadConfig()
        self._pcm = bytearray()
        self._speaking = False
        self._redemption_counter = 0
        self._speech_frame_count = 0
        self._negative_end_enabled = False
        self._negative_end_counter = 0
        self._redemption_frames = int(self.config.redemption_ms / FRAME_MS)
        self._min_speech_frames = int(self.config.min_speech_ms / FRAME_MS)

    @classmethod
    def from_model_path(cls, model_path: str | Path) -> "BrowserVad":
        return cls(SileroV5(model_path))

    def push_pcm16(self, pcm: bytes) -> list[str]:
        self._pcm.extend(pcm)
        frame_bytes = FRAME_SAMPLES * 2
        events: list[str] = []
        while len(self._pcm) >= frame_bytes:
            raw = bytes(self._pcm[:frame_bytes])
            del self._pcm[:frame_bytes]
            frame = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            events.extend(self._accept_probability(self.model.probability(frame)))
        return events

    def push_frame_pcm16(self, pcm: bytes) -> list[str]:
        if len(pcm) != FRAME_SAMPLES * 2:
            raise ValueError(
                f"Silero v5 requires {FRAME_SAMPLES * 2} PCM16 bytes per frame"
            )
        frame = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        return self._accept_probability(self.model.probability(frame))

    def _accept_probability(self, probability: float) -> list[str]:
        events: list[str] = []
        negative = probability < self.config.negative_speech_threshold

        # 保持浏览器 onFrameProcessed 与 FrameProcessor 的处理顺序。
        if self._negative_end_enabled:
            self._negative_end_counter = (
                self._negative_end_counter + 1 if negative else 0
            )
            if self._negative_end_counter > self.config.negative_frames_before_end:
                events.append("end")
                self._negative_end_enabled = False
                self._negative_end_counter = 0

        positive = probability >= self.config.positive_speech_threshold
        if positive:
            self._speech_frame_count += 1
            self._redemption_counter = 0

        if positive and not self._speaking:
            self._speaking = True
            events.append("start")
            self._negative_end_enabled = True
            self._negative_end_counter = 0

        if negative and self._speaking:
            self._redemption_counter += 1
            if self._redemption_counter >= self._redemption_frames:
                valid_speech = self._speech_frame_count >= self._min_speech_frames
                self._speaking = False
                self._redemption_counter = 0
                self._speech_frame_count = 0
                if valid_speech:
                    events.append("end")
                    self._negative_end_enabled = False
                    self._negative_end_counter = 0

        if not self._speaking:
            self._speech_frame_count = 0
        return events


def default_model_path() -> Path:
    configured = os.environ.get("ASYNCBENCH_VAD_MODEL")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "assets" / "silero_vad_v5.onnx"
