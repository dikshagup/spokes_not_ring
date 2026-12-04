# weekday-manifold

Code for **"Spokes, not a Ring: Testing Continuity of Representation Manifolds."**

Large language models place the seven weekdays on a closed loop in residual-stream space.
This repository asks whether that loop is a *continuum* — a coordinate whose intermediate
points mean something — or seven discrete states arranged in a circle. It measures two
things: how sensitively the readout responds as an activation is steered around the loop,
and what, if anything, occupies the arcs between the days.


## Quick start

```bash
git clone https://github.com/dikshagup/weekday-manifold.git
cd weekday-manifold
python -m venv .venv && . .venv/bin/activate     # Python >= 3.9
pip install -e '.[dev]'
pytest -q                                        # CPU only, no GPU, no weights

huggingface-cli login                            # Llama-3.1-8B is a gated repo
bash experiments/repro_fig3_arc_occupancy.sh     # the cheapest figure to try first
```

The scripts set `PYTHONPATH=src:experiments` themselves and `cd` to the repo root. They
default to a bare `python`; pass another with `PY=/path/to/python bash experiments/...`.



