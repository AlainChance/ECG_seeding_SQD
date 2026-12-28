#!/usr/bin/env python
"""PsH box ladder (manuscript section 3.1.1): in-basis FCI energy, norm capture W and Rayleigh quotient E_proj of the projected
ECG state for the five boxes below the largest one (phase_psh1c.py). Each box is built by the code of phase_psh1c.py itself, read
and executed with other exponent lists, so that the integrals, the projection and the coefficient gate are the same.
Boxes: 6-31G/6-31G (the benchmark box of the literature), + positron diffuse s, + electron diffuse s, s saturation, + first p.
Gate: E_FCI of the 6-31G/6-31G box = -0.572838 Ha (published). Writes data/phase_psh_boxes.json. Run from the psh/ folder."""
import contextlib
import io
import json
import numpy as np

src = io.open("phase_psh1c.py").read().split("# G-parity: odd p-orbital count must vanish", 1)[0]

def sub(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

src = sub(src, "0.0128, 0.00512]\nP_EXPS", "0.0128, 0.00512, 0.002048]\nP_EXPS")      # one more diffuse s for the saturation box
src = sub(src, 'assert wH[0] < -0.732285, "E must lie below the s+p box"\n', "")
src = sub(src, "        pax = [p_ao[k][ax] for k in p_keys]\n", "        pax = [p_ao[k][ax] for k in p_keys]\n        if not pax: continue\n")
i = src.index("E_S = [round("); j = src.index("def block_orth_idx")
S631 = "[round(float(sh[1][0]), 8) for sh in raw631]"
BOXES = [   # label, electron s, positron s (both added to 6-31G), electron p, positron p
    ("6-31G/6-31G", [], [], [], []),
    ("+ positron diffuse s", [], [0.08, 0.032, 0.0128, 0.00512], [], []),
    ("+ electron diffuse s", [0.05, 0.016], [], [], []),
    ("s saturation", [8.0, 0.05, 0.016, 0.00512], [0.35, 0.08, 0.032, 0.0128, 0.00512, 0.002048], [], []),
    ("+ first p shells", [8.0, 0.05, 0.016], [0.35, 0.08, 0.032, 0.0128, 0.00512], [1.0, 0.25], [0.15, 0.05]),
]
rows = []
for label, es, ps, ep, pp in BOXES:
    lists = f"E_S = {S631} + {es}\nP_S = {S631} + {ps}\nE_PP = {ep}\nP_PP = {pp}\nE_D = []\nP_D = []\n\n"
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src[:i] + lists + src[j:], ns)
    p = ns["p_cfg"]; W = float(p @ p); pn = p/np.sqrt(W)
    r = dict(box=label, dim=int(ns["dim"]), E_FCI=float(ns["wH"][0]), W=W, E_proj=float(pn @ ns["H"] @ pn))
    assert W <= 1.0 + 1e-9 and r["E_proj"] >= r["E_FCI"] - 1e-10, "norm / Rayleigh gate"
    rows.append(r)
    print(f"{label:22s} dim {r['dim']:5d}  E_FCI {r['E_FCI']:.6f}  W {W:.4f}  E_proj {r['E_proj']:.6f}", flush=True)
assert abs(rows[0]["E_FCI"] + 0.572838) < 1e-6, "published 6-31G/6-31G energy not reproduced"
json.dump(rows, open("data/phase_psh_boxes.json", "w"), indent=1)
print("saved phase_psh_boxes.json")
