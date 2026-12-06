"""Plot aligned GRPO, token-level PPO, and ARQ-PPO training curves.

Each input is a metrics JSONL stream emitted by the benchmark scripts.  The
plot uses only training rows; fixed-eval rows belong in the accompanying report
table and are deliberately not drawn as algorithm training curves.
"""

from __future__ import annotations
import argparse
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import json
from PIL import Image, ImageDraw, ImageFont

WIDTH = 1600
HEIGHT = 900
MARGIN_X = 110
MARGIN_TOP = 205
MARGIN_BOTTOM = 54
ROLLING_WINDOW = 5

COLORS = {
    "GRPO": (0, 122, 130),
    "Token-level PPO": (190, 82, 37),
    "ARQ-PPO": (45, 86, 170),
}

METRICS = (
    ("success_rate", "Training success rate", "success_rate", True, (0.0, 1.0)),
    ("mean_reward", "Training mean reward", "mean_reward", False, None),
    ("invalid_tool_rate", "Invalid tool-call rate", "invalid_tool_rate", True, (0.0, 1.0)),
    ("mean_turns", "Mean interaction turns", "mean_turns", False, (0.0, None)),
)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            rows.append(row)
    return rows


def _algorithm_label(rows: Iterable[dict[str, Any]], fallback: str) -> str:
    aliases = {
        "arq": "ARQ-PPO",
        "arq_ppo": "ARQ-PPO",
        "arq-ppo": "ARQ-PPO",
        "grpo": "GRPO",
        "ppo": "Token-level PPO",
        "token_ppo": "Token-level PPO",
        "token-level ppo": "Token-level PPO",
    }
    for row in rows:
        label = row.get("algorithm")
        if label:
            label = str(label)
            return aliases.get(label.lower(), label)
        estimator = row.get("estimator")
        if estimator == "GRPOAdvantage":
            return "GRPO"
        if estimator == "GAEAdvantage":
            return "Token-level PPO"
        if estimator in ("ARQPPOAdvantage", "ARQPPO"):
            return "ARQ-PPO"
    return fallback


def _training_series(rows: list[dict[str, Any]], metric: str) -> list[tuple[int, float]]:
    series = []
    for row in rows:
        if row.get("event") not in (None, "train"):
            continue
        if not isinstance(row.get("step"), int) or metric not in row:
            continue
        value = row[metric]
        if value is None:
            continue
        series.append((int(row["step"]) + 1, float(value)))
    series.sort()
    deduplicated = []
    for step, value in series:
        if deduplicated and deduplicated[-1][0] == step:
            deduplicated[-1] = (step, value)
        else:
            deduplicated.append((step, value))
    return deduplicated


def _rolling(series: list[tuple[int, float]], window: int) -> list[tuple[int, float]]:
    values = []
    smoothed = []
    for step, value in series:
        values.append(value)
        tail = values[-window:]
        smoothed.append((step, sum(tail) / len(tail)))
    return smoothed


def _bounds(
    metric: str,
    series_by_algorithm: dict[str, list[tuple[int, float]]],
    fixed: tuple[float | None, float | None] | None,
) -> tuple[float, float]:
    values = [value for series in series_by_algorithm.values() for _, value in series]
    low = min(values, default=0.0)
    high = max(values, default=1.0)
    if fixed:
        fixed_low, fixed_high = fixed
        if fixed_low is not None:
            low = min(low, fixed_low)
        if fixed_high is not None:
            high = max(high, fixed_high)
    if metric in ("success_rate", "invalid_tool_rate"):
        return 0.0, max(1.0, high)
    if metric == "mean_turns":
        return 0.0, max(8.0, high + 0.5)
    padding = max(0.15, (high - low) * 0.15)
    return low - padding, high + padding


def _map_x(step: int, max_step: int, left: int, right: int) -> float:
    if max_step <= 1:
        return (left + right) / 2
    return left + (step - 1) / (max_step - 1) * (right - left)


def _map_y(value: float, low: float, high: float, top: int, bottom: int) -> float:
    if high <= low:
        return (top + bottom) / 2
    return bottom - (value - low) / (high - low) * (bottom - top)


def _panel_axis_label(metric: str, value: float) -> str:
    if metric in ("success_rate", "invalid_tool_rate"):
        return f"{value * 100:.0f}%"
    if metric == "mean_turns":
        return f"{value:.1f}"
    return f"{value:+.2f}"


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    metric: str,
    fixed: tuple[float | None, float | None] | None,
    series_by_algorithm: dict[str, list[tuple[int, float]]],
    max_step: int,
    label_font: ImageFont.ImageFont,
    tick_font: ImageFont.ImageFont,
    note_font: ImageFont.ImageFont,
) -> None:
    left, top, right, bottom = box
    low, high = _bounds(metric, series_by_algorithm, fixed)
    draw.rounded_rectangle(box, radius=8, fill=(250, 251, 252), outline=(220, 224, 229), width=2)
    draw.text((left + 18, top + 14), title, fill=(31, 38, 46), font=label_font)

    plot_left = left + 96
    plot_right = right - 42
    plot_top = top + 62
    plot_bottom = bottom - 86
    for index in range(6):
        fraction = index / 5
        value = high - fraction * (high - low)
        y = plot_top + fraction * (plot_bottom - plot_top)
        draw.line((plot_left, y, plot_right, y), fill=(229, 232, 236), width=1)
        draw.text(
            (left + 12, y - 8),
            _panel_axis_label(metric, value),
            fill=(91, 99, 108),
            font=tick_font,
        )

    x_tick_count = 7
    for index in range(x_tick_count):
        step = 1 + round(index * (max_step - 1) / (x_tick_count - 1))
        x = _map_x(step, max_step, plot_left, plot_right)
        draw.line((x, plot_bottom, x, plot_bottom + 5), fill=(150, 157, 166), width=1)
        text = str(step)
        text_box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((x - (text_box[2] - text_box[0]) / 2, plot_bottom + 9), text, fill=(91, 99, 108), font=tick_font)

    draw.text(
        ((plot_left + plot_right) / 2 - 40, bottom - 51),
        "Rollout step",
        fill=(91, 99, 108),
        font=tick_font,
    )

    for algorithm, series in series_by_algorithm.items():
        if not series:
            continue
        color = COLORS.get(algorithm, (80, 80, 80))
        raw_points = [
            (_map_x(step, max_step, plot_left, plot_right), _map_y(value, low, high, plot_top, plot_bottom))
            for step, value in series
        ]
        for x, y in raw_points:
            draw.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=(*color, 105))
        smooth_points = [
            (_map_x(step, max_step, plot_left, plot_right), _map_y(value, low, high, plot_top, plot_bottom))
            for step, value in _rolling(series, ROLLING_WINDOW)
        ]
        if len(smooth_points) >= 2:
            draw.line(smooth_points, fill=color, width=5, joint="curve")
        if smooth_points:
            x, y = smooth_points[-1]
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline=(255, 255, 255), width=2)

    style_y = bottom - 24
    style_x = left + 18
    draw.ellipse((style_x + 13, style_y - 2.5, style_x + 18, style_y + 2.5), fill=(126, 134, 144, 130))
    draw.text((style_x + 28, style_y - 9), "raw step value", fill=(96, 103, 112), font=note_font)
    style_x += 200
    draw.line((style_x, style_y, style_x + 36, style_y), fill=(70, 78, 88), width=5)
    draw.text((style_x + 46, style_y - 9), "5-step trailing mean", fill=(96, 103, 112), font=note_font)
    style_x += 245
    draw.ellipse(
        (style_x + 12, style_y - 6, style_x + 24, style_y + 6), fill=(70, 78, 88), outline=(255, 255, 255), width=2
    )
    draw.text((style_x + 34, style_y - 9), "latest 5-step mean", fill=(96, 103, 112), font=note_font)


def _write_summary(
    path: Path,
    algorithms: list[tuple[str, list[dict[str, Any]]]],
) -> None:
    output = {}
    for algorithm, rows in algorithms:
        train_rows = [row for row in rows if row.get("event") in (None, "train") and isinstance(row.get("step"), int)]
        evaluations = {
            str(row.get("phase")): {
                key: row.get(key)
                for key in ("success_rate", "mean_reward", "mean_turns", "invalid_tool_rate", "rows")
                if key in row
            }
            for row in rows
            if row.get("event") == "eval"
        }
        output[algorithm] = {
            "training_steps": len(train_rows),
            "first_step": train_rows[0] if train_rows else None,
            "last_step": train_rows[-1] if train_rows else None,
            "rolling_5": {
                metric: _rolling(_training_series(rows, metric), ROLLING_WINDOW)[-1][1]
                if _training_series(rows, metric)
                else None
                for metric, *_ in METRICS
            },
            "eval": evaluations,
        }
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arq", type=Path, required=True, help="ARQ-PPO metrics JSONL")
    parser.add_argument("--grpo", type=Path, required=True, help="GRPO baseline metrics JSONL")
    parser.add_argument("--ppo", type=Path, required=True, help="Token-level PPO metrics JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the four metric PNGs")
    parser.add_argument("--output-prefix", default="arq_ppo_a3", help="Filename prefix for the four metric PNGs")
    parser.add_argument("--summary", type=Path, help="Optional JSON summary")
    args = parser.parse_args()

    inputs = (
        ("ARQ-PPO", args.arq),
        ("GRPO", args.grpo),
        ("Token-level PPO", args.ppo),
    )
    algorithms = [(fallback, _load_rows(path)) for fallback, path in inputs]
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fallback, rows in algorithms:
        grouped_rows[_algorithm_label(rows, fallback)].extend(rows)
    expected_algorithms = {"GRPO", "Token-level PPO", "ARQ-PPO"}
    if set(grouped_rows) != expected_algorithms:
        raise ValueError(
            f"expected exactly {sorted(expected_algorithms)} algorithm streams, got {sorted(grouped_rows)}"
        )

    series_by_metric = {
        metric: {algorithm: _training_series(rows, metric) for algorithm, rows in grouped_rows.items()}
        for metric, _title, _slug, _percent, _fixed in METRICS
    }
    max_step = max(
        (
            step
            for series_by_algorithm in series_by_metric.values()
            for series in series_by_algorithm.values()
            for step, _ in series
        ),
        default=1,
    )

    title_font = _font(34, bold=True)
    subtitle_font = _font(18)
    label_font = _font(20, bold=True)
    tick_font = _font(14)
    legend_font = _font(17)
    note_font = _font(14)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for metric, title, slug, _percent, fixed in METRICS:
        image = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
        draw = ImageDraw.Draw(image, "RGBA")
        draw.text(
            (MARGIN_X, 34),
            f"CountingEnv Agentic RL benchmark - {title}",
            fill=(24, 31, 39),
            font=title_font,
        )
        draw.text(
            (MARGIN_X, 82),
            "Qwen3-0.6B | 4 trajectories/update | 50 rollout steps | "
            "small markers are raw values, bold lines are 5-step trailing means",
            fill=(83, 91, 101),
            font=subtitle_font,
        )
        legend_x = 820
        legend_y = 132
        for algorithm in ("GRPO", "Token-level PPO", "ARQ-PPO"):
            color = COLORS[algorithm]
            draw.line((legend_x, legend_y, legend_x + 34, legend_y), fill=color, width=6)
            draw.text(
                (legend_x + 46, legend_y - 12),
                algorithm,
                fill=(35, 42, 50),
                font=legend_font,
            )
            legend_x += 245

        _draw_panel(
            draw,
            (MARGIN_X, MARGIN_TOP, WIDTH - MARGIN_X, HEIGHT - MARGIN_BOTTOM),
            title=title,
            metric=metric,
            fixed=fixed,
            series_by_algorithm=series_by_metric[metric],
            max_step=max_step,
            label_font=label_font,
            tick_font=tick_font,
            note_font=note_font,
        )
        output = args.output_dir / f"{args.output_prefix}_{slug}_50step.png"
        image.save(output)

    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        _write_summary(args.summary, algorithms)


if __name__ == "__main__":
    main()
