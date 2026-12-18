"""
Disordered Clements MZI mesh (rectangular N x N interferometer).

Layout follows Clements et al., Optica 3, 1460 (2016): N columns, column c
holds MZIs on port pairs (m, m+1) with m = c mod 2, so N(N-1)/2 MZIs total.

Each MZI (top arm carries both phase shifters):

    T = DC(a2) . diag(e^{j theta}, 1) . DC(a1) . diag(e^{j phi}, 1)
    DC(a) = [[cos a, j sin a], [j sin a, cos a]],   a = pi/4 + coupler error

theta and phi are the programmed (challenge) phases. On top of them the chip
adds fabrication disorder, which is the secret of this layer:

- coupler splitting-angle errors (two per MZI)
- static phase offsets on each shifter, uniform in [0, 2 pi): the mesh is
  deliberately *not* calibrated, so the offsets stay secret
- arm length mismatch dL per shifter: wavelength- and temperature-dependent
  phase 2 pi dL [n_g (f - f_ref) + f_ref dn/dT dT] / c
- input routing from the PUF ports: static phase plus route length, same
  dispersion / thermal rule. Unbalanced routes are the main thermal hazard.

Disorder magnitudes are assumptions for a first model, not PDK numbers.
Units are SI. Field in sqrt(W). The mesh is lossless (unitary at every f).
"""

from __future__ import annotations

import numpy as np

C_LIGHT = 299792458.0
DN_DT = 1.8e-4  # silicon thermo-optic coefficient /K (same as puf_model)


def clements_pairs(n_ports: int) -> list[tuple[int, int]]:
    """MZI port pairs in light-propagation order for a rectangular mesh."""
    pairs = []
    for col in range(n_ports):
        for m in range(col % 2, n_ports - 1, 2):
            pairs.append((m, m + 1))
    return pairs


def clements_columns(n_ports: int) -> list[int]:
    """Column index of each MZI, same order as clements_pairs()."""
    return [col for col in range(n_ports) for _ in range(col % 2, n_ports - 1, 2)]


class ClementsMesh:
    """N x N disordered MZI mesh, vectorized over configs and frequency."""

    def __init__(
        self,
        n_ports: int = 4,
        device_id: int = 0,
        f_ref: float = C_LIGHT / 1550e-9,
        n_g: float = 4.2,
        sigma_split_rad: float = 0.03,
        sigma_arm_dL: float = 2e-6,
        route_lengths: np.ndarray | None = None,
        sigma_route_dL: float = 5e-6,
        disorder: bool = True,
    ):
        self.n_ports = int(n_ports)
        if self.n_ports < 2:
            raise ValueError("n_ports must be >= 2")
        self.pairs = clements_pairs(self.n_ports)
        self.n_mzi = len(self.pairs)
        self.columns = np.array(clements_columns(self.n_ports))  # column of each MZI
        self.n_cols = self.n_ports
        self.device_id = int(device_id)
        self.f_ref = float(f_ref)
        self.n_g = float(n_g)
        self.disorder = bool(disorder)

        # Independent stream from the contra-DC: same device_id must not
        # imply correlated disorder between the two layers.
        rng = np.random.default_rng([self.device_id, 0x4D455348])
        s = 1.0 if self.disorder else 0.0
        self.split_err = s * rng.normal(0.0, sigma_split_rad, size=(self.n_mzi, 2))
        self.phase_fab = s * rng.uniform(0.0, 2 * np.pi, size=(self.n_mzi, 2))
        self.arm_dL = s * rng.normal(0.0, sigma_arm_dL, size=(self.n_mzi, 2))

        if route_lengths is None:
            route_lengths = np.zeros(self.n_ports)
        route_lengths = np.asarray(route_lengths, dtype=float)
        if route_lengths.shape != (self.n_ports,):
            raise ValueError("route_lengths must have shape (n_ports,)")
        self.route_L = route_lengths + s * rng.normal(
            0.0, sigma_route_dL, size=self.n_ports
        )
        self.route_phase = s * rng.uniform(0.0, 2 * np.pi, size=self.n_ports)

    # -- phase helpers -------------------------------------------------------

    def _path_phase(self, length: np.ndarray, f_abs: np.ndarray, dT: float) -> np.ndarray:
        """Excess phase of a path of `length` relative to f_ref and dT = 0."""
        df = np.asarray(f_abs, dtype=float)[..., None] - self.f_ref
        return 2 * np.pi * length * (self.n_g * df + self.f_ref * DN_DT * dT) / C_LIGHT

    def input_phasors(self, f_abs: np.ndarray, dT: float = 0.0) -> np.ndarray:
        """Routing phasors for each input port; shape (n_f, n_ports)."""
        ph = self.route_phase + self._path_phase(self.route_L, f_abs, dT)
        return np.exp(1j * ph)

    # -- per-MZI view ----------------------------------------------------------

    def effective_phases(
        self,
        f_abs: np.ndarray,
        theta: np.ndarray,
        phi: np.ndarray,
        dT: float = 0.0,
        phase_noise: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Phases the light actually sees in each MZI: programmed value + static
        fab offset + arm-mismatch dispersion/thermal term (+ optional noise).

        f_abs : (n_f,) Hz
        theta, phi : (n_cfg, n_mzi) programmed phases, rad
        phase_noise : optional (n_cfg, n_mzi, 2) additive shifter noise, rad
        Returns (theta_eff, phi_eff), each (n_cfg, n_f, n_mzi), not wrapped.
        """
        f_abs = np.atleast_1d(np.asarray(f_abs, dtype=float))
        theta = np.atleast_2d(theta)
        phi = np.atleast_2d(phi)
        n_cfg = theta.shape[0]
        if theta.shape != (n_cfg, self.n_mzi) or phi.shape != theta.shape:
            raise ValueError(f"theta/phi must be (n_cfg, {self.n_mzi})")

        # (n_f, n_mzi, 2) dispersive + thermal part of the fab offsets
        arm = self.phase_fab[None] + self._path_phase(self.arm_dL[None], f_abs[:, None], dT)
        th = theta[:, None, :] + arm[None, :, :, 0]
        ph = phi[:, None, :] + arm[None, :, :, 1]
        if phase_noise is not None:
            th = th + phase_noise[:, None, :, 0]
            ph = ph + phase_noise[:, None, :, 1]
        return th, ph

    def mzi_matrices(
        self,
        f_abs: np.ndarray,
        theta: np.ndarray,
        phi: np.ndarray,
        dT: float = 0.0,
        phase_noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """2x2 transfer of every MZI; shape (n_cfg, n_f, n_mzi, 2, 2)."""
        th, ph = self.effective_phases(f_abs, theta, phi, dT, phase_noise)
        et = np.exp(1j * th)
        ep = np.exp(1j * ph)
        c1, s1 = np.cos(np.pi / 4 + self.split_err[:, 0]), np.sin(np.pi / 4 + self.split_err[:, 0])
        c2, s2 = np.cos(np.pi / 4 + self.split_err[:, 1]), np.sin(np.pi / 4 + self.split_err[:, 1])
        # T = DC2 . diag(et,1) . DC1 . diag(ep,1), written out per element
        T = np.empty(th.shape + (2, 2), dtype=complex)
        T[..., 0, 0] = (c2 * et * c1 - s2 * s1) * ep
        T[..., 0, 1] = 1j * (c2 * et * s1 + s2 * c1)
        T[..., 1, 0] = 1j * (s2 * et * c1 + c2 * s1) * ep
        T[..., 1, 1] = -s2 * et * s1 + c2 * c1
        return T

    # -- transfer ------------------------------------------------------------

    def transfer(
        self,
        f_abs: np.ndarray,
        theta: np.ndarray,
        phi: np.ndarray,
        dT: float = 0.0,
        phase_noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Mesh unitary for every (config, frequency).

        f_abs : (n_f,) Hz
        theta, phi : (n_cfg, n_mzi) programmed phases, rad
        phase_noise : optional (n_cfg, n_mzi, 2) additive shifter noise, rad
        Returns U with shape (n_cfg, n_f, N, N); output = U @ input.
        Input routing (input_phasors) is not included.
        """
        T = self.mzi_matrices(f_abs, theta, phi, dT, phase_noise)
        N = self.n_ports
        U = np.broadcast_to(np.eye(N, dtype=complex), T.shape[:2] + (N, N)).copy()
        for k, (m, n) in enumerate(self.pairs):
            rm = U[..., m, :].copy()
            rn = U[..., n, :]
            U[..., m, :] = T[..., k, 0, 0, None] * rm + T[..., k, 0, 1, None] * rn
            U[..., n, :] = T[..., k, 1, 0, None] * rm + T[..., k, 1, 1, None] * rn
        return U

    def propagate(
        self,
        f_abs: np.ndarray,
        theta: np.ndarray,
        phi: np.ndarray,
        a_in: np.ndarray,
        dT: float = 0.0,
        phase_noise: np.ndarray | None = None,
        routing: bool = False,
    ) -> np.ndarray:
        """
        Field on every waveguide between columns.

        a_in : input field, broadcastable to (n_cfg, n_f, N), sqrt(W)
        routing : apply input_phasors() first (the PUF-port routing)
        Returns (n_cfg, n_f, n_cols + 1, N): stage 0 is the mesh input,
        stage c + 1 is the field right after column c. The last stage equals
        transfer() @ a_in.
        """
        T = self.mzi_matrices(f_abs, theta, phi, dT, phase_noise)
        a = np.broadcast_to(np.asarray(a_in, dtype=complex), T.shape[:2] + (self.n_ports,)).copy()
        if routing:
            a = a * self.input_phasors(f_abs, dT)[None]
        stages = [a.copy()]
        for col in range(self.n_cols):
            for k in np.flatnonzero(self.columns == col):
                m, n = self.pairs[k]
                am, an = a[..., m].copy(), a[..., n].copy()
                a[..., m] = T[..., k, 0, 0] * am + T[..., k, 0, 1] * an
                a[..., n] = T[..., k, 1, 0] * am + T[..., k, 1, 1] * an
            stages.append(a.copy())
        return np.stack(stages, axis=-2)


# ---------------------------------------------------------------------------
# Plotting helpers for notebooks. matplotlib is imported inside the methods so
# the model itself does not depend on it.
# ---------------------------------------------------------------------------

_INK = "#0b0b0b"
_INK2 = "#52514e"
_MUTED = "#c3c2b7"
_GRID = "#e6e5e0"
_SURFACE = "#fcfcfb"
_THETA_C = "#2a78d6"  # categorical slot 1
_PHI_C = "#eb6834"  # categorical slot 2
# One-hue blue ramp, light -> dark. Lines start at step 250 so they stay
# visible on a white background; heatmap cells may use the lighter steps.
_RAMP_LINE = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
_RAMP_FILL = ["#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


class PlottingTools:
    """
    Look inside a ClementsMesh: layout, phases, light flow, unitary.

    Every method takes ONE configuration: theta and phi with n_mzi values each
    (rad). f is the optical frequency in Hz (default mesh.f_ref, 1550 nm).
    a_in is the input field: an int k means 1 sqrt(W) into port k only,
    otherwise an array of N complex amplitudes.

        pt = PlottingTools()
        pt.show_mesh(mesh)                            # layout only
        pt.show_mesh(mesh, theta, phi)                # phases on each MZI
        pt.show_weights(mesh, theta, phi)             # bar charts of phases
        pt.show_propagation(mesh, theta, phi, a_in=0) # power at every stage
        pt.show_unitary(mesh, theta, phi)             # |U|^2 and arg U

    The numbers behind the plots: get_weights(), get_stage_powers().
    Each show_* method takes save="file.png" to write the figure to disk.
    """

    box_half_width = 0.3

    # -- data ------------------------------------------------------------------

    @staticmethod
    def _cfg(mesh: ClementsMesh, theta, phi) -> tuple[np.ndarray, np.ndarray]:
        theta = np.asarray(theta, dtype=float).reshape(-1)
        phi = np.asarray(phi, dtype=float).reshape(-1)
        if theta.shape != (mesh.n_mzi,) or phi.shape != (mesh.n_mzi,):
            raise ValueError(f"theta and phi must each hold {mesh.n_mzi} values (one config)")
        return theta[None], phi[None]

    @staticmethod
    def _freq(mesh: ClementsMesh, f) -> np.ndarray:
        return np.array([mesh.f_ref if f is None else float(f)])

    @staticmethod
    def _input(mesh: ClementsMesh, a_in) -> np.ndarray:
        if np.isscalar(a_in) and float(a_in).is_integer():
            a = np.zeros(mesh.n_ports, dtype=complex)
            a[int(a_in)] = 1.0
            return a
        a = np.asarray(a_in, dtype=complex).reshape(-1)
        if a.shape != (mesh.n_ports,):
            raise ValueError(f"a_in must be a port index or {mesh.n_ports} amplitudes")
        return a

    def get_weights(self, mesh: ClementsMesh, theta, phi, f=None, dT: float = 0.0) -> list[dict]:
        """
        One dict per MZI, in mesh.pairs order:
        mzi, column, ports, theta, phi (programmed, rad),
        theta_eff, phi_eff (what the light sees, wrapped to [0, 2 pi)),
        cross (fraction of power that changes waveguide).
        """
        th, ph = self._cfg(mesh, theta, phi)
        fa = self._freq(mesh, f)
        th_eff, ph_eff = mesh.effective_phases(fa, th, ph, dT)
        T = mesh.mzi_matrices(fa, th, ph, dT)[0, 0]
        return [
            dict(
                mzi=k,
                column=int(mesh.columns[k]),
                ports=(m, n),
                theta=float(th[0, k]),
                phi=float(ph[0, k]),
                theta_eff=float(np.mod(th_eff[0, 0, k], 2 * np.pi)),
                phi_eff=float(np.mod(ph_eff[0, 0, k], 2 * np.pi)),
                cross=float(abs(T[k, 0, 1]) ** 2),
            )
            for k, (m, n) in enumerate(mesh.pairs)
        ]

    def get_stage_powers(
        self, mesh: ClementsMesh, theta, phi, a_in, f=None, dT: float = 0.0, routing: bool = False
    ) -> np.ndarray:
        """Power on each waveguide at each stage, / total input power; (n_cols + 1, N)."""
        th, ph = self._cfg(mesh, theta, phi)
        a = self._input(mesh, a_in)
        P = np.abs(mesh.propagate(self._freq(mesh, f), th, ph, a, dT, routing=routing)[0, 0]) ** 2
        return P / P[0].sum()

    # -- drawing primitives ------------------------------------------------------

    def _figsize(self, mesh: ClementsMesh) -> tuple[float, float]:
        return (1.55 * (mesh.n_cols + 2.4), 0.95 * mesh.n_ports + 1.2)

    @staticmethod
    def _finish(fig, save):
        import matplotlib.pyplot as plt

        if save:
            fig.savefig(save, dpi=150, bbox_inches="tight")
        plt.show()

    def _wg(self, ax, x0, x1, y, p=None, cmap=None):
        """One waveguide segment; colored and thickened by power p in [0, 1]."""
        if p is None:
            ax.plot([x0, x1], [y, y], color=_INK2, lw=1.4, solid_capstyle="butt", zorder=2)
        elif p < 1e-3:
            ax.plot([x0, x1], [y, y], color=_MUTED, lw=1.0, ls=(0, (2, 2)), zorder=2)
        else:
            ax.plot([x0, x1], [y, y], color=cmap(p), lw=1.2 + 5.0 * p,
                    solid_capstyle="butt", zorder=2)

    def _draw_layout(self, ax, mesh: ClementsMesh, labels=None, P=None, cmap=None,
                     in_text=None, out_text=None):
        """Waveguides, MZI boxes, port and column labels. P: (n_cols+1, N) or None."""
        from matplotlib.patches import FancyBboxPatch

        N, C, w = mesh.n_ports, mesh.n_cols, self.box_half_width
        pw = (lambda s, q: None) if P is None else (lambda s, q: float(P[s, q]))

        # Segments between columns: stage s runs from column s-1 to column s.
        for s in range(C + 1):
            x0 = 0.0 if s == 0 else s + w
            x1 = C + 1.0 if s == C else s + 1 - w
            for q in range(N):
                self._wg(ax, x0, x1, q, pw(s, q), cmap)
        # Ports that skip a column pass straight through it.
        for c in range(C):
            covered = {q for k in np.flatnonzero(mesh.columns == c) for q in mesh.pairs[k]}
            for q in set(range(N)) - covered:
                self._wg(ax, c + 1 - w, c + 1 + w, q, pw(c, q), cmap)

        for k, (m, n) in enumerate(mesh.pairs):
            x = mesh.columns[k] + 1
            ax.add_patch(FancyBboxPatch(
                (x - w, m - 0.2), 2 * w, (n - m) + 0.4,
                boxstyle="round,pad=0,rounding_size=0.06",
                fc=_SURFACE, ec=_INK2, lw=1.0, zorder=3,
            ))
            ax.text(x, (m + n) / 2, labels[k] if labels else f"MZI {k}",
                    ha="center", va="center", fontsize=8, color=_INK, zorder=4,
                    linespacing=1.25)

        for q in range(N):
            ax.text(-0.08, q, in_text[q] if in_text else f"in {q}",
                    ha="right", va="center", fontsize=9, color=_INK2)
            ax.text(C + 1.08, q, out_text[q] if out_text else f"out {q}",
                    ha="left", va="center", fontsize=9, color=_INK2)
        for c in range(C):
            ax.text(c + 1, -0.62, f"col {c}", ha="center", va="bottom", fontsize=8, color=_INK2)

        ax.set_xlim(-0.95, C + 1.95)
        ax.set_ylim(N - 0.5, -0.85)
        ax.set_axis_off()

    @staticmethod
    def _pi_label(x: float) -> str:
        return f"{x / np.pi:.2f}π"

    def _style_axes(self, ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_MUTED)
        ax.tick_params(colors=_INK2, labelsize=8)
        ax.yaxis.grid(True, color=_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # -- public plots ------------------------------------------------------------

    def show_mesh(self, mesh: ClementsMesh, theta=None, phi=None, f=None, dT: float = 0.0,
                  effective: bool = False, save: str | None = None):
        """
        Mesh layout. With theta/phi, each MZI shows its phases and how much
        power it sends across. effective=True shows the phases including the
        fab offsets (what the light actually sees) instead of the programmed ones.
        """
        import matplotlib.pyplot as plt

        if theta is None:
            labels = [f"MZI {k}\n({m},{n})" for k, (m, n) in enumerate(mesh.pairs)]
        else:
            th_key, ph_key = ("theta_eff", "phi_eff") if effective else ("theta", "phi")
            labels = [
                f"MZI {r['mzi']}\nθ {self._pi_label(r[th_key])}\nφ {self._pi_label(r[ph_key])}"
                f"\ncross {100 * r['cross']:.0f}%"
                for r in self.get_weights(mesh, theta, phi, f, dT)
            ]
        fig, ax = plt.subplots(figsize=self._figsize(mesh), layout="constrained")
        self._draw_layout(ax, mesh, labels)
        title = f"{mesh.n_ports}×{mesh.n_ports} Clements mesh: {mesh.n_mzi} MZIs, " \
                f"{2 * mesh.n_mzi} phase shifters"
        if theta is not None:
            title += " (effective phases)" if effective else " (programmed phases)"
        title += f", disorder {'on' if mesh.disorder else 'off'}"
        ax.set_title(title, fontsize=10, color=_INK, loc="left")
        self._finish(fig, save)

    def show_weights(self, mesh: ClementsMesh, theta, phi, f=None, dT: float = 0.0,
                     save: str | None = None):
        """Programmed phases, effective phases, and cross power of every MZI."""
        import matplotlib.pyplot as plt

        rows = self.get_weights(mesh, theta, phi, f, dT)
        x = np.arange(mesh.n_mzi)
        bw = 0.36
        fig, axes = plt.subplots(3, 1, figsize=(max(6.0, 0.9 * mesh.n_mzi + 2), 7.2),
                                 sharex=True, layout="constrained")
        panels = [
            ("Programmed phases (the challenge)", "theta", "phi"),
            ("Effective phases (programmed + fab offset, mod 2π)", "theta_eff", "phi_eff"),
        ]
        for ax, (title, tk, pk) in zip(axes[:2], panels):
            ax.bar(x - bw / 2 - 0.01, [np.mod(r[tk], 2 * np.pi) / np.pi for r in rows], bw,
                   color=_THETA_C, label="θ (internal: sets the split)")
            ax.bar(x + bw / 2 + 0.01, [np.mod(r[pk], 2 * np.pi) / np.pi for r in rows], bw,
                   color=_PHI_C, label="φ (external: input phase)")
            ax.set_ylim(0, 2)
            ax.set_yticks([0, 0.5, 1, 1.5, 2], ["0", "π/2", "π", "3π/2", "2π"])
            ax.set_title(title, fontsize=10, color=_INK, loc="left")
            self._style_axes(ax)
        if not mesh.disorder:
            axes[1].set_title(panels[1][0] + ": same as programmed, disorder off",
                              fontsize=10, color=_INK, loc="left")
        axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)

        cross = [100 * r["cross"] for r in rows]
        axes[2].bar(x, cross, 2 * bw, color=_THETA_C)
        if mesh.n_mzi <= 16:
            for xi, c in zip(x, cross):
                axes[2].text(xi, c + 2, f"{c:.0f}%", ha="center", va="bottom",
                             fontsize=8, color=_INK2)
        axes[2].set_ylim(0, 112)
        axes[2].set_yticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
        axes[2].set_title("Cross power: share of light that switches waveguide",
                          fontsize=10, color=_INK, loc="left")
        self._style_axes(axes[2])
        axes[2].set_xticks(x, [f"MZI {r['mzi']}\n{r['ports']}" for r in rows])
        self._finish(fig, save)

    def show_propagation(self, mesh: ClementsMesh, theta, phi, a_in=0, f=None,
                         dT: float = 0.0, routing: bool = False, save: str | None = None):
        """
        Where the light goes. Top: the layout with each waveguide colored and
        thickened by its power. Bottom: the same powers as a stage x port table.
        Powers are fractions of the total input power (the mesh is lossless,
        so every stage sums to 1).
        """
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LinearSegmentedColormap, Normalize

        P = self.get_stage_powers(mesh, theta, phi, a_in, f, dT, routing)
        rows = self.get_weights(mesh, theta, phi, f, dT)
        line_cmap = LinearSegmentedColormap.from_list("power_line", _RAMP_LINE)
        fill_cmap = LinearSegmentedColormap.from_list("power_fill", _RAMP_FILL)
        N, C = mesh.n_ports, mesh.n_cols

        w, h = self._figsize(mesh)
        fig, (ax0, ax1) = plt.subplots(
            2, 1, figsize=(w, 2 * h - 0.6), layout="constrained",
            gridspec_kw={"height_ratios": [1.0, 0.75]},
        )
        labels = [f"MZI {r['mzi']}\ncross {100 * r['cross']:.0f}%" for r in rows]
        self._draw_layout(
            ax0, mesh, labels, P, line_cmap,
            in_text=[f"in {q}  {P[0, q]:.2f}" for q in range(N)],
            out_text=[f"{P[-1, q]:.2f}  out {q}" for q in range(N)],
        )
        fig.colorbar(ScalarMappable(Normalize(0, 1), line_cmap), ax=ax0, shrink=0.8,
                     pad=0.01, label="power / total input")
        a = self._input(mesh, a_in)
        src = f"light into port {int(a_in)}" if np.isscalar(a_in) else \
            "input field " + np.array2string(np.round(a, 2), separator=", ")
        ax0.set_title(f"Light flow, {src}" + (", with input routing" if routing else ""),
                      fontsize=10, color=_INK, loc="left")

        ax1.imshow(P.T, cmap=fill_cmap, vmin=0, vmax=1, aspect="auto")
        if N <= 12:
            for s in range(C + 1):
                for q in range(N):
                    ax1.text(s, q, f"{P[s, q]:.2f}", ha="center", va="center", fontsize=8,
                             color="white" if P[s, q] > 0.55 else _INK)
        ax1.set_xticks(range(C + 1), ["input"] + [f"after col {c}" for c in range(C)])
        ax1.set_yticks(range(N), [f"port {q}" for q in range(N)])
        ax1.tick_params(colors=_INK2, labelsize=8, length=0)
        for sp in ax1.spines.values():
            sp.set_visible(False)
        tot = P.sum(axis=1)
        ax1.set_title(f"Power per stage (each column sums to {tot.min():.3f})",
                      fontsize=10, color=_INK, loc="left")
        self._finish(fig, save)

    def show_unitary(self, mesh: ClementsMesh, theta, phi, f=None, dT: float = 0.0,
                     save: str | None = None):
        """|U|^2 (power from input j to output i) and arg U (phase, cyclic map)."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap

        th, ph = self._cfg(mesh, theta, phi)
        U = mesh.transfer(self._freq(mesh, f), th, ph, dT)[0, 0]
        N = mesh.n_ports
        fill_cmap = LinearSegmentedColormap.from_list("power_fill", _RAMP_FILL)
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(2.0 * N + 3.5, 0.9 * N + 1.6),
                                       layout="constrained")
        P = np.abs(U) ** 2
        dark = P < 1e-6  # no light on this path: its phase is meaningless
        phase_cmap = plt.get_cmap("twilight").with_extremes(bad=_GRID)
        im0 = ax0.imshow(P, cmap=fill_cmap, vmin=0, vmax=1)
        im1 = ax1.imshow(np.ma.masked_where(dark, np.angle(U)), cmap=phase_cmap,
                         vmin=-np.pi, vmax=np.pi)
        for i in range(N):
            for j in range(N):
                if N <= 10:
                    ax0.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=8,
                             color="white" if P[i, j] > 0.55 else _INK)
                    if dark[i, j]:
                        ax1.text(j, i, "–", ha="center", va="center", fontsize=9, color=_INK2)
                    else:
                        ax1.text(j, i, f"{np.angle(U[i, j]) / np.pi:+.2f}π", ha="center",
                                 va="center", fontsize=7, color=_INK,
                                 bbox=dict(fc=_SURFACE, ec="none", pad=0.6, alpha=0.75))
        for ax, title in ((ax0, "|U|²: power from input j to output i"),
                          (ax1, "arg U: phase from input j to output i")):
            ax.set_xticks(range(N))
            ax.set_yticks(range(N))
            ax.set_xlabel("input port j", fontsize=9, color=_INK2)
            ax.set_ylabel("output port i", fontsize=9, color=_INK2)
            ax.tick_params(colors=_INK2, labelsize=8, length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(title, fontsize=10, color=_INK, loc="left")
        fig.colorbar(im0, ax=ax0, shrink=0.8, label="power")
        cb = fig.colorbar(im1, ax=ax1, shrink=0.8, label="phase")
        cb.set_ticks([-np.pi, 0, np.pi], labels=["−π", "0", "π"])
        self._finish(fig, save)

    # -- PUF (contra-DC) response -------------------------------------------------

    # Port keys of ContraDCPUF.port_amplitudes() that feed the mesh, with names.
    PUF_PORTS = (("B2_0", "drop B2"), ("F1_L", "thru F1"), ("F2_L", "cross F2"))
    _PORT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")  # categorical slots 1-3

    @staticmethod
    def _puf_ports(puf, f_abs: np.ndarray, dT: float) -> dict:
        """port_amplitudes() at a temperature offset; restores the PUF afterwards."""
        t0 = puf.temperature_offset_K
        try:
            puf.temperature_offset_K = float(dT)
            return puf.port_amplitudes(f_abs)
        finally:
            puf.temperature_offset_K = t0

    @staticmethod
    def _span(carriers, wl_nm) -> tuple[float, float]:
        if wl_nm is not None:
            return float(wl_nm[0]), float(wl_nm[1])
        if carriers is not None:
            wl_c = C_LIGHT / np.atleast_1d(np.asarray(carriers, dtype=float)) * 1e9
            return wl_c.min() - 3.0, wl_c.max() + 3.0
        return 1545.0, 1555.0

    def get_puf_response(self, puf, wl_nm=None, n_pts: int = 600, carriers=None,
                         dT: float = 0.0) -> dict:
        """
        Complex port fields of a ContraDCPUF over a wavelength span, for unit
        launch into F1. These are exactly the fields the mesh receives.

        wl_nm : (start, stop) in nm. Default: carriers +/- 3 nm, else 1545-1555 nm.
        carriers : optional carrier frequencies, Hz (e.g. WDMGrid().frequencies()).
        dT : contra-DC temperature / heater offset, K.
        Returns dict with wl_nm, f (n_pts,) and complex B1, B2, F1, F2 (n_pts,).
        If carriers are given, also carrier_wl_nm and carrier_B2/F1/F2 at them.
        Cost: about 10 ms per point for n_sect = 2000.
        """
        lo, hi = self._span(carriers, wl_nm)
        wl = np.linspace(lo, hi, int(n_pts))
        f = C_LIGHT / (wl * 1e-9)
        p = self._puf_ports(puf, f, dT)
        out = dict(wl_nm=wl, f=f, B1=p["B1_0"], B2=p["B2_0"], F1=p["F1_L"], F2=p["F2_L"])
        if carriers is not None:
            fc = np.atleast_1d(np.asarray(carriers, dtype=float))
            pc = self._puf_ports(puf, fc, dT)
            out["carrier_wl_nm"] = C_LIGHT / fc * 1e9
            for key, name in self.PUF_PORTS:
                out[f"carrier_{name.split()[1]}"] = pc[key]
        return out

    def show_puf_response(self, puf, carriers=None, wl_nm=None, n_pts: int = 600,
                          dT: float = 0.0, dT_sweep=None, save: str | None = None):
        """
        What the PUF sends to the mesh.

        Panel 1: power at drop B2, thru F1 and cross F2 (dB, unit launch) versus
          wavelength, with the WDM carriers marked.
        Panel 2 (needs carriers): the phase of each port at each carrier. The
          mesh interferes these phases; a plain photodiode never sees them.
        Panel 3 (needs dT_sweep, a list of K offsets): drop power versus
          wavelength at each temperature / heater setting. One extra spectrum
          per value, so it multiplies the run time.
        """
        import matplotlib.pyplot as plt

        r = self.get_puf_response(puf, wl_nm, n_pts, carriers, dT)
        wl = r["wl_nm"]
        n_panels = 1 + (carriers is not None) + (dT_sweep is not None)
        heights = [1.0] + [0.7] * (n_panels - 1)
        fig, axes = plt.subplots(n_panels, 1, figsize=(9.0, 3.2 + 2.4 * (n_panels - 1)),
                                 layout="constrained", gridspec_kw={"height_ratios": heights})
        axes = np.atleast_1d(axes)

        def db(x):
            return 10 * np.log10(np.maximum(np.abs(x) ** 2, 1e-6))

        def mark_carriers(ax, label: bool):
            if carriers is None:
                return
            for i, wc in enumerate(r["carrier_wl_nm"]):
                ax.axvline(wc, color=_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
                if label:
                    ax.text(wc, 1.0, f"λ{i}", transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=8, color=_INK2)

        # Panel 1: port powers.
        ax = axes[0]
        floor = 0.0
        for (key, name), color in zip(self.PUF_PORTS, self._PORT_COLORS):
            y = db(r[name.split()[1]])
            floor = min(floor, np.percentile(y, 2))
            ax.plot(wl, y, color=color, lw=1.6, label=name, zorder=3)
            if carriers is not None:
                ax.plot(r["carrier_wl_nm"], db(r[f"carrier_{name.split()[1]}"]), "o", ms=6,
                        color=color, mec=_SURFACE, mew=1.5, zorder=4)
        mark_carriers(ax, label=True)
        ax.set_ylim(max(floor - 3, -60), 3)
        ax.set_xlim(wl[0], wl[-1])
        ax.set_ylabel("power (dB, unit launch)", fontsize=9, color=_INK2)
        title = "PUF port power"
        title += f", dT = {dT:g} K" if dT else ""
        ax.set_title(title, fontsize=10, color=_INK, loc="left", pad=14)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
        self._style_axes(ax)

        k = 1
        # Panel 2: phases at the carriers.
        if carriers is not None:
            ax = axes[k]
            k += 1
            n_c = len(r["carrier_wl_nm"])
            x = np.arange(n_c)
            for j, ((key, name), color) in enumerate(zip(self.PUF_PORTS, self._PORT_COLORS)):
                ph = np.angle(r[f"carrier_{name.split()[1]}"])
                ax.plot(x + (j - 1) * 0.12, ph / np.pi, "o", ms=8, color=color,
                        mec=_SURFACE, mew=1.5, label=name, zorder=3)
            ax.axhline(0, color=_MUTED, lw=0.8, zorder=1)
            ax.set_ylim(-1.1, 1.1)
            ax.set_yticks([-1, -0.5, 0, 0.5, 1], ["−π", "−π/2", "0", "π/2", "π"])
            ax.set_xlim(-0.5, n_c - 0.5)
            ax.set_xticks(x, [f"λ{i}\n{w:.2f} nm" for i, w in enumerate(r["carrier_wl_nm"])])
            ax.set_ylabel("phase", fontsize=9, color=_INK2)
            ax.set_title("Port phase at each carrier (what the mesh interferes)",
                         fontsize=10, color=_INK, loc="left")
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
            self._style_axes(ax)

        # Panel 3: drop spectrum versus temperature.
        if dT_sweep is not None:
            from matplotlib.colors import LinearSegmentedColormap

            ax = axes[k]
            temps = np.asarray(dT_sweep, dtype=float)
            ramp = LinearSegmentedColormap.from_list("temp", _RAMP_LINE)
            for i, t in enumerate(temps):
                y = db(self._puf_ports(puf, r["f"], t)["B2_0"])
                ax.plot(wl, y, lw=1.4, color=ramp(i / max(len(temps) - 1, 1)),
                        label=f"dT = {t:g} K", zorder=3)
            mark_carriers(ax, label=False)
            ax.set_xlim(wl[0], wl[-1])
            ax.set_ylim(max(floor - 3, -60), 3)
            ax.set_ylabel("drop B2 (dB)", fontsize=9, color=_INK2)
            ax.set_title("Drop port versus temperature / heater (light to dark = cold to hot)",
                         fontsize=10, color=_INK, loc="left")
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
            self._style_axes(ax)

        axes[-1].set_xlabel("wavelength (nm)", fontsize=9, color=_INK2)
        self._finish(fig, save)


if __name__ == "__main__":
    mesh = ClementsMesh(device_id=1)
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, (3, mesh.n_mzi))
    ph = rng.uniform(0, 2 * np.pi, (3, mesh.n_mzi))
    f = C_LIGHT / np.array([1548e-9, 1550e-9])
    U = mesh.transfer(f, th, ph)
    eye = np.einsum("cfij,cfkj->cfik", U, U.conj())
    print(f"{mesh.n_mzi} MZIs, pairs={mesh.pairs}")
    print(f"max |U U^H - I| = {np.abs(eye - np.eye(4)).max():.2e}")
