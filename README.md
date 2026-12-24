# Rocket League AIs in Luau

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Three real Rocket League bots, [flyguy](https://github.com/adventure-gpt/flyguy), [Nexto and Necto](https://github.com/Rolv-Arild/Necto), rebuilt in plain Luau. They drive your car in the Free Play mode of Turbo Soccer, a Roblox game.

By Nightline Research. We did not train these bots. Their authors did, and we ported them. [Write-up](https://etherealhub.cc/research/turbo-soccer)

![The AI's car on the field in Turbo Soccer](docs/images/turbo-soccer.png)

## Why it works

Turbo Soccer's Free Play runs a small copy of Rocket League's physics on your own computer, with the same tick rate, speeds, ball size and boost pads. So a Rocket League bot can read that world directly and drive in it, with no retraining.

## What might be useful to you

- **Transformers in plain Luau.** Attention, layer norm and an observation builder with no plugins, spread over several frames so the game stays smooth.
- **A sparse network that skips silent neurons.** flyguy's network copies the wiring of a fruit fly's brain, with 2,992,734 connections. Storing each connection by the neuron it leaves cuts a decision from 3.7 million steps to about 1.2 million.
- **Tests against the original models**, without needing Roblox.

## Results

| Bot | Goals a minute, game waits for each decision | Goals a minute, real time | Time per decision |
|---|---|---|---|
| flyguy | 11.2 | 1.6 | 76 ms |
| Nexto | 9.0 | 7.6 | 39 ms |
| Necto | not run | 6.3 | 23 ms |
| Ball chaser, written by hand | same as real time | 2.3 | under 0.1 ms |

These are short runs of 75 to 180 seconds each, on an empty field. Any bot that scores from kickoff looks about the same there, so this does not rank them. In real time flyguy only gets about 4 decisions a second instead of the 15 it was trained for, and that is why it drops so much.

## Used elsewhere

On 21 December 2026 we found another Turbo Soccer script using our exported nexto and flyguy weight files, byte for byte. Reuse is welcome under the [license](LICENSE), with credit.

## Run it

You need a Roblox script executor. Open [Turbo Soccer](https://www.roblox.com/games/101880234193261), start Free Play and run:

```lua
loadstring(game:HttpGet("https://etherealhub.cc/research/turbo-soccer/Nightline_Research_TurboSoccer.lua"))()
```

Pick a bot and press F to hand over the car. Press F again to take it back.

- It drives in Free Play and training. It can also play matches in a private server where everyone else is on your friends list. It turns itself off anywhere else.
- The first time you pick flyguy it downloads about 35 MB of weights and keeps them.
- Scripts are against Roblox's rules, so using one can put your account at risk.

## Test it

```
pip install pytest
python -m pytest tests
```

This needs the [`luau`](https://github.com/luau-lang/luau/releases) command line tool on your PATH. It loads each network, gives it a saved input, and compares the answer with the original model's.

## What is where

| Path | What it is |
|---|---|
| `src/nexto.lua`, `necto.lua`, `flyguy.lua` | The three networks and what they see |
| `src/turbo.lua` | Reads Free Play's physics and drives the car |
| `src/chaser.lua` | The hand-written bot we compare against |
| `src/main.lua` | The menu |
| `export/` | Turns the original model files into `weights/` |
| `weights/` | The weights the script downloads, as base64 text |
| `research/` | Raw numbers from the runs |
| `build.py` | Puts `src/` into one file in `dist/` |

To export the weights yourself, clone [Necto](https://github.com/Rolv-Arild/Necto) and [flyguy](https://github.com/adventure-gpt/flyguy) into `export/vendor/` and run the scripts in `export/`. They need torch and numpy.

## Credits and license

- **flyguy** by adventure-gpt, MIT license, see [LICENSES/flyguy-MIT.txt](LICENSES/flyguy-MIT.txt). Its wiring comes from the [Janelia FlyEM Male CNS Connectome v1.0](https://male-cns.janelia.org/), CC BY 4.0. We changed the layout of the connections, not their values.
- **Nexto and Necto** by Rolv-Arild and contributors, CC BY-NC-SA 4.0.

Because of Nexto's and Necto's license, this whole repository is [CC BY-NC-SA 4.0](LICENSE): free to use, change and share, with credit, under the same license, and **not for commercial use**.

Not affiliated with Turbo Soccer, Roblox, Psyonix or Epic Games.
