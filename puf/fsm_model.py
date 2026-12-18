"""Session-authentication FSM for a PUF chip, with an on-chip key generator.

Two FSMs share one clock. Each call to a step function is one rising edge:
the current state performs its action, then returns the next state.

Orchestrator (``algo_fsm``): a chip already in the authed list within
SESSION_TTL takes a short re-auth; otherwise it takes a full challenge set.
A near-miss is treated as ageing and re-enrolled; a far miss is blacklisted.
Once auth passes, ``grant`` starts the chip's key generator and ``wait_key``
holds until the key arrives (or KEY_TIMEOUT cycles pass).

PUF key generator (``PufKeyFSM``): on ``start`` it latches a fresh challenge
and nonce, reads ADC_SAMPLES words from the photodetector ADC, hashes them
with SHA-256 into the session key, and raises ``key_valid`` for one cycle.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# --- SM state (what the orchestrator remembers) ---
SESSION_TTL = 60.0  # seconds a prior auth stays valid for short re-auth
MATCH_BITS = 4  # max hamming distance for a response to count as a match
DRIFT_BITS = 12  # max hamming distance to call it ageing/drift rather than an attacker
SHORT_N = 2  # challenges in a short re-auth
FULL_N = 8  # challenges in a full auth
RESP_WIDTH = 64

# --- PD readout, matching the modulator chain: 4 WDM channels, 4 samples, 4-bit Gray ---
ADC_BITS = 4
ADC_CHANNELS = 4  # one ADC code per WDM channel in each conversion
ADC_SAMPLES = 4  # conversions (clocks) per key
ADC_WORD_BITS = ADC_BITS * ADC_CHANNELS
KEY_TIMEOUT = 16  # cycles wait_key holds before giving up
assert ADC_WORD_BITS * ADC_SAMPLES <= RESP_WIDTH

enrolled: dict[str, dict[int, int]] = {}  # chip_id -> {challenge: reference response}
authed: dict[str, float] = {}  # chip_id -> time of last successful auth
blacklist: set[str] = set()
drift: dict[str, int] = {}  # chip_id -> running hamming distance
key_request: dict[str, tuple[int, int]] = {}  # chip_id -> (keygen challenge, nonce)
session_keys: dict[str, str] = {}  # chip_id -> last session key sent
CHIPS: dict[str, Callable[[int], int]] = {}
_nonces = itertools.count(1)

STATES = [
    "idle",
    "authed",
    "unauthed",
    "unknown_user_attacker",
    "drift_update",
    "grant",
    "wait_key",
    "attacker_detected",
]
PUF_STATES = ["idle", "sample", "hash", "done"]


@dataclass(frozen=True)
class Tick:
    """Both FSMs and their handshake signals during one clock cycle."""

    cycle: int
    state: str
    puf_state: str
    puf_start: bool
    adc_word: int | None
    key_valid: bool
    key: str | None


trace: list[Tick] = []


def reset_session() -> None:
    """Clear enrollment, session, and plot buffers so a demo can be re-run."""
    global _nonces
    enrolled.clear()
    authed.clear()
    blacklist.clear()
    drift.clear()
    key_request.clear()
    session_keys.clear()
    CHIPS.clear()
    PUF_KEYGEN.clear()
    trace.clear()
    _nonces = itertools.count(1)


# --- PUF comparison ---
def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def worst_distance(chip_id: str) -> int:
    """Worst Hamming distance between the chip and its enrolled references."""
    refs = enrolled[chip_id]
    return max(hamming(query_chip(chip_id, c), ref) for c, ref in refs.items())


def query_chip(chip_id: str, challenge: int) -> int:
    """Stub transport. Replace with the real control-plane call to the chiplet."""
    return CHIPS[chip_id](challenge)


def puf_query(chip_id: str, n: int) -> int:
    """Send n enrolled challenges, return worst-case hamming distance vs reference."""
    challenges = random.sample(list(enrolled[chip_id]), n)
    return max(hamming(query_chip(chip_id, c), enrolled[chip_id][c]) for c in challenges)


def short_puf_query(chip_id: str) -> bool:
    return puf_query(chip_id, SHORT_N) <= MATCH_BITS


def full_auth_query(chip_id: str) -> bool:
    return puf_query(chip_id, FULL_N) <= MATCH_BITS


def check_drift(chip_id: str) -> bool:
    """Failed auth: is it a noisy-but-close PUF (ageing) or a stranger?"""
    distance = puf_query(chip_id, FULL_N)
    drift[chip_id] = distance
    return distance <= DRIFT_BITS


def update_drift_coefficient(chip_id: str) -> None:
    """Re-enroll: refresh reference responses to the chip's current outputs."""
    for challenge in enrolled[chip_id]:
        enrolled[chip_id][challenge] = query_chip(chip_id, challenge)


# --- on-chip key generation ---
def read_adc(chip_id: str, challenge: int, k: int) -> int:
    """Conversion k of the PD readout: ADC_CHANNELS codes packed in one word.

    Stub: slices the chip's response. Replace with the modulator -> PUF -> PD
    readout (``modulator/send_to_puf.py``), one sample offset per conversion.
    """
    response = query_chip(chip_id, challenge)
    return (response >> (ADC_WORD_BITS * k)) & ((1 << ADC_WORD_BITS) - 1)


def derive_session_key(chip_id: str, nonce: int, codes: list[int]) -> str:
    """SHA-256 over chip id, nonce, and the ADC words."""
    h = hashlib.sha256()
    h.update(chip_id.encode())
    h.update(nonce.to_bytes(8, "big"))
    for word in codes:
        h.update(word.to_bytes(ADC_WORD_BITS // 8, "big"))
    return h.hexdigest()


class PufKeyFSM:
    """Key generator on the chiplet: idle -> sample x ADC_SAMPLES -> hash -> done."""

    def __init__(self, chip_id: str) -> None:
        self.chip_id = chip_id
        self.state = "idle"
        self.challenge = 0
        self.nonce = 0
        self.codes: list[int] = []
        self.key: str | None = None
        self.adc_word: int | None = None  # word converted this cycle

    @property
    def key_valid(self) -> bool:
        return self.state == "done"

    def step(self, start: bool) -> str:
        """Run the current state's action and return the next state."""
        self.adc_word = None
        if self.state == "idle":
            if not start:
                return "idle"
            self.challenge, self.nonce = key_request.pop(self.chip_id)
            self.codes = []
            self.key = None
            return "sample"
        if self.state == "sample":
            self.adc_word = read_adc(self.chip_id, self.challenge, len(self.codes))
            self.codes.append(self.adc_word)
            return "hash" if len(self.codes) == ADC_SAMPLES else "sample"
        if self.state == "hash":
            self.key = derive_session_key(self.chip_id, self.nonce, self.codes)
            return "done"
        if self.state == "done":
            return "idle"
        raise ValueError(self.state)


PUF_KEYGEN: dict[str, PufKeyFSM] = {}


# --- session bookkeeping ---
def auth_requested(req: str | None) -> bool:
    return req is not None and req not in blacklist


def check_authed_list(chip_id: str) -> bool:
    return chip_id in authed


def authed_before(chip_id: str) -> bool:
    return chip_id in authed and time.monotonic() - authed[chip_id] < SESSION_TTL


def add_to_authed_list(chip_id: str) -> None:
    authed[chip_id] = time.monotonic()


def add_to_blacklist(chip_id: str) -> None:
    blacklist.add(chip_id)
    authed.pop(chip_id, None)


def request_session_key(chip_id: str) -> None:
    """Hand the chip a fresh keygen challenge and nonce; puf_start goes high."""
    key_request[chip_id] = (random.getrandbits(32), next(_nonces))


def send_auth_message_to_requester(chip_id: str, key: str) -> None:
    session_keys[chip_id] = key
    print(f"session key -> {chip_id}: {key[:16]}...")


# --- FSM: one transition per call, like a Verilog always @(posedge clk) ---
# next = f(state, inputs); side effects are the Moore outputs of the current state.
def algo_fsm(
    state: str,
    req: str | None,
    key_valid: bool = False,
    key: str | None = None,
    waited: int = 0,
) -> str:
    if state == "idle":
        if not auth_requested(req):
            return "idle"
        return "authed" if check_authed_list(req) else "unauthed"
    if state == "authed":
        if not authed_before(req):
            return "unauthed"
        return "grant" if short_puf_query(req) else "unauthed"
    if state == "unauthed":
        return "grant" if full_auth_query(req) else "unknown_user_attacker"
    if state == "unknown_user_attacker":
        return "drift_update" if check_drift(req) else "attacker_detected"
    if state == "drift_update":
        update_drift_coefficient(req)
        return "grant"
    if state == "grant":
        request_session_key(req)
        return "wait_key"
    if state == "wait_key":
        if key_valid and key is not None:
            send_auth_message_to_requester(req, key)
            add_to_authed_list(req)
            return "idle"
        if waited >= KEY_TIMEOUT:
            print(f"key timeout -> {req}")
            return "idle"
        return "wait_key"
    if state == "attacker_detected":
        add_to_blacklist(req)
        return "idle"
    raise ValueError(state)


def run(req: str, cycle: int = 0) -> tuple[int, list[str]]:
    """Clock both FSMs from idle until the orchestrator is idle again."""
    puf = PUF_KEYGEN.setdefault(req, PufKeyFSM(req))
    state = "idle"
    waited = 0
    seen: list[str] = []
    while True:
        puf_start = state == "grant"
        key_valid, key = puf.key_valid, puf.key
        nxt = algo_fsm(state, req, key_valid, key, waited)
        puf_state = puf.state
        puf_next = puf.step(puf_start)

        adc = "" if puf.adc_word is None else f" adc={puf.adc_word:04x}"
        print(
            f"  cyc {cycle:2d} | {state:22s} -> {nxt:22s} | "
            f"puf {puf_state:6s} -> {puf_next:6s}{adc}"
        )
        trace.append(Tick(cycle, state, puf_state, puf_start, puf.adc_word, key_valid, key))
        seen.append(state)

        waited = waited + 1 if nxt == "wait_key" else 0
        cycle += 1
        state, puf.state = nxt, puf_next
        if state == "idle":
            return cycle, seen


@dataclass(frozen=True)
class RequestExample:
    """One session-key request and the clocks it took."""

    tag: str
    start: int
    end: int


def _draw_bus(ax, spans: list[tuple[int, int, str]], x_end: int, fontsize: float = 7) -> None:
    """Bus lane: a hexagon per valid span, a flat mid line where the bus is idle."""
    lo, hi, mid, s = 0.22, 0.78, 0.5, 0.15
    t = 0
    for a, b, label in sorted(spans):
        if a > t:
            ax.plot([t, a], [mid, mid], color="black", lw=1.0)
        ax.plot(
            [a, a + s, b - s, b, b - s, a + s, a],
            [mid, hi, hi, mid, lo, lo, mid],
            color="black",
            lw=1.0,
        )
        ax.text((a + b) / 2, mid, label, ha="center", va="center", fontsize=fontsize)
        t = b
    if t < x_end:
        ax.plot([t, x_end], [mid, mid], color="black", lw=1.0)
    ax.set_ylim(0, 1)
    ax.set_yticks([])


def plot_trace(path: str | Path, examples: list[RequestExample]) -> None:
    """Timing diagram: clk, req, both FSMs, the PUF handshake, and outputs."""
    import matplotlib.pyplot as plt

    if not trace or not examples:
        raise RuntimeError("trace is empty; run the FSM before plotting")

    end = examples[-1].end
    cyc = [t.cycle for t in trace] + [end]

    def steps(values: list[int]) -> list[int]:
        return values + [0]

    main_idx = [STATES.index(t.state) for t in trace] + [0]
    puf_idx = [PUF_STATES.index(t.puf_state) for t in trace] + [0]
    puf_start = steps([int(t.puf_start) for t in trace])
    key_valid = steps([int(t.key_valid) for t in trace])
    send_key = steps([int(t.state == "wait_key" and t.key_valid) for t in trace])
    reenroll = steps([int(t.state == "drift_update") for t in trace])
    blacklisted = steps([int(t.state == "attacker_detected") for t in trace])

    rows = [
        ("clk", 0.8),
        ("req", 0.9),
        ("state", 4.2),
        ("puf_start", 0.8),
        ("puf_state", 2.0),
        ("adc", 0.9),
        ("key_valid", 0.8),
        ("send_key", 0.8),
        ("reenroll", 0.8),
        ("blacklist", 0.8),
    ]
    fig, ax = plt.subplots(
        len(rows),
        1,
        sharex=True,
        figsize=(16, 11.5),
        gridspec_kw={"height_ratios": [h for _, h in rows]},
        layout="constrained",
    )
    axes = {name: a for (name, _), a in zip(rows, ax)}

    # Rising edge at each integer cycle; both FSMs sample their inputs on it.
    clk_x: list[float] = []
    clk_y: list[int] = []
    for n in range(end):
        clk_x += [n, n + 0.5]
        clk_y += [1, 0]
    clk_x.append(end)
    clk_y.append(0)
    axes["clk"].step(clk_x, clk_y, where="post", color="black", lw=1.0)
    axes["clk"].set_ylim(-0.3, 1.35)
    axes["clk"].set_yticks([])

    req_spans = [
        (ex.start, ex.end, ex.tag if ex.end - ex.start >= 3 else ex.tag.split()[0])
        for ex in examples
    ]
    _draw_bus(axes["req"], req_spans, end)

    band = ("#eef4ff", "#fff6eb")
    for i, ex in enumerate(examples):
        for name in ("state", "puf_state"):
            axes[name].axvspan(ex.start, ex.end, color=band[i % 2], lw=0)
    axes["state"].step(cyc, main_idx, where="post", color="#1d4ed8", lw=1.35)
    axes["state"].set_yticks(range(len(STATES)), STATES)
    axes["state"].set_ylim(-0.4, len(STATES) - 0.6)
    axes["state"].grid(axis="x", alpha=0.35)

    axes["puf_state"].step(cyc, puf_idx, where="post", color="#b45309", lw=1.35)
    axes["puf_state"].set_yticks(range(len(PUF_STATES)), PUF_STATES)
    axes["puf_state"].set_ylim(-0.4, len(PUF_STATES) - 0.6)
    axes["puf_state"].grid(axis="x", alpha=0.35)

    adc_spans = [(t.cycle, t.cycle + 1, f"{t.adc_word:04x}") for t in trace if t.adc_word is not None]
    _draw_bus(axes["adc"], adc_spans, end, fontsize=6)

    for name, values, color in (
        ("puf_start", puf_start, "#b45309"),
        ("key_valid", key_valid, "#b45309"),
        ("send_key", send_key, "#1d4ed8"),
        ("reenroll", reenroll, "#1d4ed8"),
        ("blacklist", blacklisted, "#1d4ed8"),
    ):
        axes[name].step(cyc, values, where="post", color=color, lw=1.25)
        axes[name].set_ylim(-0.25, 1.35)
        axes[name].set_yticks([0, 1])
    for t in trace:
        if t.key_valid and t.key:
            axes["key_valid"].text(
                t.cycle + 1.15, 0.5, f"key {t.key[:8]}...", fontsize=6.5, va="center"
            )

    for name, a in axes.items():
        a.set_ylabel(name, rotation=0, ha="right", va="center")
        for ex in examples:
            a.axvline(ex.start, color="0.45", ls=":", lw=0.8)

    ax[0].set_title(
        "Orchestrator FSM (blue) and on-chip PUF key FSM (orange) on one clock",
        loc="left",
        fontsize=11,
    )
    ax[-1].set_xlabel("clock cycle")
    ax[-1].set_xlim(0, end)
    ax[-1].set_xticks(range(end + 1))
    ax[-1].tick_params(axis="x", labelsize=7)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


# (src, dst, event, curvature, label side)
# curvature: arc3 rad (bulges to the right of travel for +)
# side: +1 label left of travel, -1 right
EDGES = [
    ("idle", "idle", "!req_valid | blacklisted", 0, +1),
    ("idle", "authed", "req_valid & in_authed_list", 0.25, +1),
    ("idle", "unauthed", "req_valid & !in_authed_list", -0.25, -1),
    ("authed", "grant", "session_valid & short_match", 0, +1),
    ("authed", "unauthed", "!session_valid | !short_match", 0, -1),
    ("unauthed", "grant", "full_match", 0, +1),
    ("unauthed", "unknown_user_attacker", "!full_match", 0, -1),
    ("unknown_user_attacker", "drift_update", "drift_ok", 0, -1),
    ("unknown_user_attacker", "attacker_detected", "!drift_ok", 0, -1),
    ("drift_update", "grant", "always (reenroll)", 0, -1),
    ("grant", "wait_key", "always (puf_start)", 0, -1),
    ("wait_key", "wait_key", "!key_valid", 0, +1),
    ("wait_key", "idle", "key_valid (send_key) | timeout", 0.3, -1),
    ("attacker_detected", "idle", "always (add_blacklist)", -0.5, +1),
]
POS = {
    "idle": (0, 0),
    "authed": (3, 2.2),
    "unauthed": (3, -2.2),
    "grant": (9, 2.2),
    "wait_key": (9, 5.4),
    "unknown_user_attacker": (6, -2.2),
    "drift_update": (9, -2.2),
    "attacker_detected": (6, -5),
}
LOOP_DIR = {"idle": 180.0, "wait_key": 0.0}

PUF_EDGES = [
    ("idle", "idle", "!puf_start", 0, +1),
    ("idle", "sample", "puf_start (latch challenge, nonce)", 0, +1),
    ("sample", "sample", f"k < {ADC_SAMPLES - 1} (read ADC word k)", 0, +1),
    ("sample", "hash", f"k = {ADC_SAMPLES - 1}", 0, +1),
    ("hash", "done", "always (SHA-256)", 0, +1),
    ("done", "idle", "always (key_valid)", -0.45, +1),
]
PUF_POS = {"idle": (0, 0), "sample": (3.4, 0), "hash": (6.8, 0), "done": (10.2, 0)}
PUF_LOOP_DIR = {"idle": 180.0, "sample": 90.0}
R = 0.5


def _draw_fsm(ax, pos, edges, loop_dir, home: str) -> None:
    from math import cos, radians, sin

    from matplotlib.patches import Arc, Circle

    for name, (x, y) in pos.items():
        face = "#fff2cc" if name == home else "#e8f0fe"
        ax.add_patch(Circle((x, y), R, fc=face, ec="k", lw=1.5, zorder=3))
        ax.text(x, y, name.replace("_", "\n"), ha="center", va="center", fontsize=8, zorder=4)
    label_style = dict(
        fontsize=7.5,
        color="#333",
        bbox=dict(fc="white", ec="none", pad=0.6),
        zorder=5,
    )
    for src, dst, label, rad, side in edges:
        (x0, y0), (x1, y1) = pos[src], pos[dst]
        if src == dst:
            theta = loop_dir[src]
            d = 0.45
            cx, cy = x0 + (R + 0.25) * cos(radians(theta)), y0 + (R + 0.25) * sin(radians(theta))

            def on_loop(deg: float) -> tuple[float, float]:
                return (cx + d * cos(radians(deg)), cy + d * sin(radians(deg)))

            ax.add_patch(Arc((cx, cy), 2 * d, 2 * d, theta1=theta - 120, theta2=theta + 120, lw=1.2))
            ax.annotate(
                "",
                on_loop(theta - 120),
                on_loop(theta - 105),
                arrowprops=dict(arrowstyle="->", lw=1.2),
            )
            lx, ly = on_loop(theta)
            ux, uy = cos(radians(theta)), sin(radians(theta))
            ha = "center" if abs(ux) < 0.5 else ("left" if ux > 0 else "right")
            va = "center" if abs(uy) < 0.5 else ("bottom" if uy > 0 else "top")
            ax.text(lx + 0.12 * ux, ly + 0.12 * uy, label, ha=ha, va=va, **label_style)
            continue
        dx, dy = x1 - x0, y1 - y0
        n = (dx**2 + dy**2) ** 0.5
        ux, uy = dx / n, dy / n
        nx, ny = -uy, ux
        start = (x0 + ux * R, y0 + uy * R)
        end = (x1 - ux * R, y1 - uy * R)
        ax.annotate(
            "",
            end,
            start,
            arrowprops=dict(arrowstyle="->", lw=1.2, connectionstyle=f"arc3,rad={rad}"),
        )
        # arc3 is a quadratic bezier: midpoint = chord midpoint + 0.5 * rad * (dy, -dx)
        (sx, sy), (ex, ey) = start, end
        mx = (sx + ex) / 2 + 0.5 * rad * (ey - sy)
        my = (sy + ey) / 2 - 0.5 * rad * (ex - sx)
        ax.text(mx + side * nx * 0.3, my + side * ny * 0.3, label, ha="center", va="center", **label_style)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_fsm(path: str | Path) -> None:
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(13, 13),
        gridspec_kw={"height_ratios": [3.3, 1.2]},
    )
    _draw_fsm(top, POS, EDGES, LOOP_DIR, home="idle")
    top.set_xlim(-3.4, 12.6)
    top.set_ylim(-6.0, 6.8)
    top.set_title("Orchestrator FSM (one transition per clock; arrow label = event that fires it)")

    _draw_fsm(bottom, PUF_POS, PUF_EDGES, PUF_LOOP_DIR, home="idle")
    bottom.set_xlim(-2.6, 11.4)
    bottom.set_ylim(-2.0, 2.0)
    bottom.set_title("On-chip PUF key FSM (started by puf_start in grant)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def fake_puf(seed: int, noise_bits: int = 0):
    """Deterministic PUF. noise_bits flips that many distinct response bits."""

    def puf(challenge: int) -> int:
        response = random.Random(seed ^ challenge).getrandbits(RESP_WIDTH)
        if noise_bits <= 0:
            return response
        rng = random.Random((seed + 0x9E3779B9) ^ challenge)
        for bit in rng.sample(range(RESP_WIDTH), min(noise_bits, RESP_WIDTH)):
            response ^= 1 << bit
        return response

    return puf


def demo(out_dir: Path | None = None) -> None:
    """Six scripted requests: full auth, re-auth, expiry, drift, impersonator, blacklist."""
    reset_session()
    random.seed(1)

    legit = fake_puf(0xA11CE)
    CHIPS["legit"] = legit
    challenges = [random.getrandbits(32) for _ in range(FULL_N)]
    enrolled["legit"] = {c: legit(c) for c in challenges}

    wait = ["wait_key"] * (ADC_SAMPLES + 2)
    examples: list[RequestExample] = []
    keys: list[str] = []
    cycle = 0

    print("T1: first request -> full auth, then the PUF generates the key")
    start = cycle
    cycle, seen = run("legit", cycle)
    assert seen == ["idle", "unauthed", "grant"] + wait
    assert "legit" in authed
    keys.append(session_keys["legit"])
    examples.append(RequestExample("T1 first request", start, cycle))

    print("T2: request again inside SESSION_TTL -> short re-auth")
    start = cycle
    cycle, seen = run("legit", cycle)
    assert seen == ["idle", "authed", "grant"] + wait
    keys.append(session_keys["legit"])
    examples.append(RequestExample("T2 session still fresh", start, cycle))

    print("T3: session expired -> back to full auth")
    authed["legit"] -= SESSION_TTL + 1
    start = cycle
    cycle, seen = run("legit", cycle)
    assert seen == ["idle", "authed", "unauthed", "grant"] + wait
    keys.append(session_keys["legit"])
    examples.append(RequestExample("T3 session expired", start, cycle))

    print("T4: aged PUF (8 noisy bits) -> drift path, re-enroll, still granted")
    CHIPS["legit"] = fake_puf(0xA11CE, noise_bits=8)
    authed.clear()
    start = cycle
    cycle, seen = run("legit", cycle)
    assert seen == ["idle", "unauthed", "unknown_user_attacker", "drift_update", "grant"] + wait
    assert "legit" in authed and "legit" not in blacklist
    keys.append(session_keys["legit"])
    examples.append(RequestExample("T4 aged PUF", start, cycle))

    print("T5: impersonator claiming to be 'legit' -> blacklisted")
    CHIPS["legit"] = fake_puf(0xBAD)
    authed.clear()
    start = cycle
    cycle, seen = run("legit", cycle)
    assert seen == ["idle", "unauthed", "unknown_user_attacker", "attacker_detected"]
    assert "legit" in blacklist
    examples.append(RequestExample("T5 impersonator", start, cycle))

    print("T6: blacklisted chip requests again -> ignored")
    start = cycle
    cycle, seen = run("legit", cycle)
    assert seen == ["idle"]
    assert "legit" not in authed
    examples.append(RequestExample("T6 blacklisted", start, cycle))

    assert len(set(keys)) == len(keys), "every granted session needs a fresh key"
    assert session_keys["legit"] == keys[-1], "no key may be sent to the impersonator"
    print("ok")

    out = out_dir or Path(__file__).resolve().parent / "out"
    out.mkdir(exist_ok=True)
    plot_trace(out / "algo_fsm_trace.png", examples)
    plot_fsm(out / "algo_fsm_states.png")


if __name__ == "__main__":
    demo()
