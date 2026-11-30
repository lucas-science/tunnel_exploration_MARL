from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.colors import ListedColormap

from src.tunnel_map import map_family, map_set

Signal = tuple[np.ndarray, np.ndarray] | None
Frame = tuple[np.ndarray, np.ndarray, np.ndarray, Signal]

CELL_COLORS = ListedColormap(["#d9d9d9", "#9fd8a0", "#2b2b2b"])
TAIL = 10
DPI = 100


def video_path(video_dir: Path, map_name: str, mode: str) -> Path:
    return video_dir / map_set(map_name) / map_family(map_name) / f"{Path(map_name).stem}_{mode}.mp4"


@dataclass
class Clip:
    frames: list[Frame]
    times: np.ndarray
    trails: np.ndarray
    coverage: np.ndarray

    @classmethod
    def cut(cls, frames: list[Frame], coverage: np.ndarray, max_frames: int) -> Clip:
        discoveries = np.flatnonzero(np.diff(coverage) > 0)
        last = discoveries[-1] + 1 if len(discoveries) else 0
        end = min(last + 1 + TAIL, len(frames))
        times = np.unique(np.linspace(0, end - 1, min(end, max_frames)).round().astype(int))
        trails = np.stack([frame[2] for frame in frames[:end]])
        return cls([frames[t] for t in times], times, trails, coverage[:end])


def render_video(clip: Clip, title: str, output: Path, fps: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    animate(clip, title).save(output, writer=writer, dpi=DPI)
    plt.close("all")


def signal_layer(signal: Signal, colors: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    layer = np.zeros((*shape, 4))
    if signal is None:
        return layer
    messages, reach = signal
    strength = np.where(reach, messages[:, None, None], -1.0)
    loudest = strength.argmax(0)
    value = strength.max(0)
    layer[..., :3] = colors[loudest, :3]
    layer[..., 3] = np.where(value >= 0, 0.1 + 0.5 * value, 0)
    return layer


def animate(clip: Clip, title: str) -> FuncAnimation:
    walls, _, first_positions, first_signal = clip.frames[0]
    colors = plt.get_cmap("tab10")(np.arange(len(first_positions)))
    trails, coverage = clip.trails, clip.coverage

    fig, (ax_map, ax_cov) = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.suptitle(title)
    image = ax_map.imshow(np.zeros(walls.shape), cmap=CELL_COLORS, vmin=0, vmax=2, interpolation="none")
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    signal = ax_map.imshow(signal_layer(first_signal, colors, walls.shape), interpolation="none")
    labels = [ax_map.text(0, 0, "", fontsize=7, fontweight="bold", color=color, zorder=4,
                          path_effects=[patheffects.withStroke(linewidth=2, foreground="white")])
              for color in colors] if first_signal is not None else []
    lines = [ax_map.plot([], [], color=color, alpha=0.5, lw=1.5)[0] for color in colors]
    drones = ax_map.scatter(first_positions[:, 1], first_positions[:, 0], c=colors, s=60,
                            edgecolors="black", zorder=3)

    ax_cov.plot(coverage * 100, color="#2b7bb9")
    ax_cov.set_xlim(0, max(len(coverage) - 1, 1))
    ax_cov.set_ylim(0, 100)
    ax_cov.set_xlabel("step")
    ax_cov.set_ylabel("couverture (%)")
    ax_cov.grid(alpha=0.3)
    marker = ax_cov.axvline(0, color="black", lw=1)

    def update(i: int):
        t = clip.times[i]
        walls, explored, positions, frame_signal = clip.frames[i]
        image.set_data(np.where(walls, 2, np.where(explored, 1, 0)))
        signal.set_data(signal_layer(frame_signal, colors, walls.shape))
        for a, label in enumerate(labels):
            label.set_position((positions[a, 1] + 0.5, positions[a, 0] - 0.5))
            label.set_text(f"{frame_signal[0][a]:.2f}")
        drones.set_offsets(positions[:, ::-1])
        for a, line in enumerate(lines):
            line.set_data(trails[: t + 1, a, 1], trails[: t + 1, a, 0])
        marker.set_xdata([t, t])
        ax_map.set_title(f"step {t}  —  couverture {coverage[t]:.0%}")
        return [image, signal, drones, marker, *lines, *labels]

    return FuncAnimation(fig, update, frames=len(clip.times), blit=False)
