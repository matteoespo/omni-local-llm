"""Render a terminal transcript as an animated SVG, for the README demos (docs/assets/*.svg).

    uv run python scripts/terminal_svg.py docs/assets/pick-demo.txt docs/assets/pick-demo.svg

Paste real output into the transcript; this script only lays it out and animates it. Transcript lines:

    @title <text>      window title
    @size <cols> <rows>
    @wait <seconds>    pause before the next line appears
    @clear             clear the screen: the next lines start a new scene at the top
    $ <command>        typed out character by character
    #<style> <text>    one output line in a style: dim, green, bold, blue, yellow (e.g. "#green → best")
    <text>             an output line in the default color

Everything appears in order and stays until the next @clear, or for `@hold` seconds (default 6) after the last
line; then the loop restarts. With --static, the SVG shows the final frame (the last scene) without animation, e.g. to
screenshot it as a PNG:

    google-chrome --headless --screenshot=out.png --window-size=W,H --force-device-scale-factor=2 file://$PWD/out.svg
"""

import argparse
import html
from dataclasses import dataclass
from pathlib import Path

CHAR_W = 7.83  # monospace advance at 13px
LINE_H = 17.5
PAD_X, TOP = 18.0, 66.0
COLORS = {
    "default": ("#e6edf3", 400),
    "dim": ("#8b949e", 400),
    "green": ("#7ee787", 700),
    "bold": ("#e6edf3", 700),
    "blue": ("#79c0ff", 400),
    "yellow": ("#e3b341", 400),
    "prompt": ("#3fb950", 700),
}
TYPE_S = 0.045  # seconds per typed character
LINE_S = 0.06  # seconds between output lines printed together


@dataclass
class Item:
    at: float  # seconds into the loop when it appears
    row: int
    text: str
    style: str
    col: int = 0
    scene: int = 0


def parse(transcript: str) -> tuple[dict[str, str], list[Item], list[float]]:
    """Settings, the items in order, and when each scene ends (the last one is the loop's length)."""
    meta = {"title": "omnillm", "cols": "120", "rows": "30", "hold": "6"}
    items: list[Item] = []
    scene_ends: list[float] = []
    t, row = 0.6, 0
    for raw in transcript.splitlines():
        if raw.startswith("@"):
            key, _, value = raw[1:].partition(" ")
            if key == "wait":
                t += float(value)
            elif key == "clear":
                scene_ends.append(t)
                t, row = t + 0.4, 0
            elif key == "size":
                meta["cols"], meta["rows"] = value.split()
            else:
                meta[key] = value
            continue
        if raw.startswith("$ "):
            items.append(Item(t, row, "$", "prompt", scene=len(scene_ends)))
            for i, ch in enumerate(raw[2:]):
                items.append(Item(t + 0.3 + i * TYPE_S, row, ch, "default", col=2 + i, scene=len(scene_ends)))
            t += 0.3 + len(raw) * TYPE_S + 0.5
        else:
            style, text = "default", raw
            if raw.startswith("#") and " " in raw and raw[1:].split(" ", 1)[0] in COLORS:
                style, text = raw[1:].split(" ", 1)
            items.append(Item(t, row, text, style, scene=len(scene_ends)))
            t += LINE_S
        row += 1
    scene_ends.append(t + float(meta["hold"]))
    return meta, items, scene_ends


def render(transcript: str, *, static: bool = False) -> str:
    """The animated SVG, or with `static` its last frame (for a PNG screenshot)."""
    meta, items, scene_ends = parse(transcript)
    total = scene_ends[-1]
    if static:
        items = [item for item in items if item.scene == len(scene_ends) - 1]
    width = round(2 * PAD_X + int(meta["cols"]) * CHAR_W)
    height = round(TOP + int(meta["rows"]) * LINE_H)
    css, body = [], []
    for n, item in enumerate(items, start=1):
        on = item.at / total * 100
        end = (scene_ends[item.scene] - 0.3) / total * 100
        if not static:
            css.append(
                f"@keyframes k{n}{{0%,{on:.3f}%{{opacity:0}}{on + 0.01:.3f}%,{end:.3f}%{{opacity:1}}"
                f"{end + 0.01:.3f}%,100%{{opacity:0}}}}.a{n}{{animation:k{n} {total:.2f}s linear infinite}}"
            )
        color, weight = COLORS[item.style]
        x = PAD_X + item.col * CHAR_W
        y = TOP + item.row * LINE_H
        body.append(
            f'<text class="a{n}" x="{x:.1f}" y="{y:.1f}" fill="{color}" font-weight="{weight}">'
            f"{html.escape(item.text)}</text>"
        )
    title = html.escape(meta["title"])
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{title}">
<title>{title}</title>
<style>
text{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"DejaVu Sans Mono","Liberation Mono",monospace;font-size:13px;white-space:pre}}
{"".join(css)}
</style>
<rect width="{width}" height="{height}" rx="10" fill="#0d1117"/>
<rect width="{width}" height="34" rx="10" fill="#161b22"/><rect y="24" width="{width}" height="10" fill="#161b22"/>
<circle cx="20" cy="17" r="6" fill="#ff5f56"/><circle cx="40" cy="17" r="6" fill="#ffbd2e"/><circle cx="60" cy="17" r="6" fill="#27c93f"/>
<text x="{width / 2:.0f}" y="21" fill="#8b949e" text-anchor="middle">{title}</text>
{"".join(body)}
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--static", action="store_true", help="No animation: the final frame only")
    args = parser.parse_args()
    args.output.write_text(render(args.transcript.read_text(encoding="utf-8"), static=args.static), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
