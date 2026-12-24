"""Runs the three Luau networks on a saved input and compares them with the answers of the original models.

Needs only pytest and the `luau` command line tool (https://github.com/luau-lang/luau/releases) on PATH, or its full path
in the LUAU environment variable.

    python -m pytest tests
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LUAU = os.environ.get("LUAU") or shutil.which("luau")
FILES = {
    "nexto": ["nexto-v1.txt"],
    "necto": ["necto-v1.txt"],
    "flyguy": ["flyguy-v1.part1.txt", "flyguy-v1.part2.txt", "flyguy-v1.part3.txt"],
}

LUA = """
local Nexto = (function() %s end)()
local Net = %s
Net.load(table.concat({%s}))
local out = Net.forward(%s)
for i, v in out do out[i] = string.format("%%.12g", v) end
print(table.concat(out, " "))
"""


def lua(v):
    return "{" + ",".join(map(lua, v)) + "}" if isinstance(v, list) else repr(v)


@pytest.mark.skipif(not LUAU, reason="the luau command line tool is not installed")
@pytest.mark.parametrize("name", FILES)
def test_same_answer_as_the_original(name, tmp_path):
    case = json.loads((ROOT / "tests" / "data" / f"{name}_test.json").read_text())
    inputs = lua(case["x"]) if name == "flyguy" else lua(case["q"]) + ", " + lua(case["kv"])
    source = {n: (ROOT / "src" / f"{n}.lua").read_text(encoding="utf8") for n in ("nexto", name)}
    net = "Nexto" if name == "nexto" else f"(function() {source[name]} end)()(Nexto)"
    weights = ",".join('"' + (ROOT / "weights" / f).read_text().strip() + '"' for f in FILES[name])
    script = tmp_path / "check.lua"
    script.write_text(LUA % (source["nexto"], net, weights, inputs), encoding="utf8")
    done = subprocess.run([LUAU, str(script)], capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, (done.stderr or done.stdout)[-2000:]
    got, want = [float(x) for x in done.stdout.split()], case["logits"]
    assert len(got) == len(want)
    assert max(abs(a - b) for a, b in zip(got, want)) < 1e-4
    heads = [(0, 3), (3, 6), (6, 8), (8, 10), (10, 12)] if name == "necto" else [(0, 90)]
    for a, b in heads:
        assert got[a:b].index(max(got[a:b])) == want[a:b].index(max(want[a:b]))


@pytest.mark.skipif(not LUAU, reason="the luau command line tool is not installed")
def test_release_file_is_up_to_date_and_compiles(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT))
    from build import build

    text = (ROOT / "dist" / "Nightline_Research_TurboSoccer.lua").read_text(encoding="utf8")
    assert text == build(), "run python build.py"
    script = tmp_path / "compile.lua"  # wrapped in a function that is never called, so it is only compiled
    script.write_text("local _ = function(...)\n" + text + "\nend\nprint('ok')", encoding="utf8")
    done = subprocess.run([LUAU, str(script)], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "ok", done.stderr or done.stdout
