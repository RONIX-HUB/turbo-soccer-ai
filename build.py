"""Puts src/*.lua into the one file people run: dist/Nightline_Research_TurboSoccer.lua

The weights are not inside it. The script downloads them once and keeps them.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADER = """--[[ Nightline Research: Turbo Soccer  (free, open source)
     Rocket League AIs flyguy, Nexto and Necto, rebuilt in pure Luau, driving your car in Free Play.
     Source, paper and weights: https://etherealhub.cc/research
     flyguy: adventure-gpt, https://github.com/adventure-gpt/flyguy (MIT; wiring: Janelia FlyEM male CNS, CC BY 4.0)
     Nexto and Necto: Rolv-Arild and contributors, https://github.com/Rolv-Arild/Necto
     License: CC BY-NC-SA 4.0. Free to use, change and share; no commercial use; keep this notice. ]]
"""


def build() -> str:
    source = lambda name: (ROOT / "src" / f"{name}.lua").read_text(encoding="utf8")
    parts = [HEADER, "local MODULES = {}\n"]
    for name in ("nexto", "necto", "flyguy", "chaser", "turbo"):
        parts.append(f"MODULES['{name}'] = function(...)\n{source(name)}\nend\n")
    parts.append("return (function(...)\n" + source("main") + "\nend)(MODULES)\n")
    return "".join(parts)


if __name__ == "__main__":
    out = ROOT / "dist" / "Nightline_Research_TurboSoccer.lua"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build(), encoding="utf8", newline="\n")
    print(out, out.stat().st_size, "bytes")
