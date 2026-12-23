"""Plots of the parameters, the port modes and the fields."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence
if TYPE_CHECKING:
    from typing import Dict, List, Optional, Tuple, Literal
    import matplotlib.pyplot as plt
import numpy as np
from ngsolve import HCurl, GridFunction, curl, BoundaryFromVolumeCF, Norm
from ngsolve.webgui import Draw
from cavsim3d.core.constants import mu0
import cavsim3d.utils.printing as pr
from cavsim3d.utils.views import caption, modes_text
from cavsim3d.geometry.base import _display_webgui_fallback


class PlotsMixin:
    """Plots of the parameters, the port modes and the fields."""

    # === Method comparison ===

    def plot_s_parameters_comparison(
            self,
            results: Dict = None,
            params: List[str] = None,
            db_scale: bool = True,
            show_phase: bool = True,
            figsize: Tuple[float, float] = None,
            title: str = None
    ) -> Tuple['plt.Figure', np.ndarray]:
        """
        Plot S-parameters from comparison results or current solution.

        Parameters
        ----------
        results : dict, optional
            {'frequencies', 'methods', 'S_<method>'} dict to plot. If None,
            uses the current solution.
        params : list of str, optional
            S-parameters to plot. Default: ['S11', 'S21'] for 2-port.
        db_scale : bool
            Plot magnitude in dB
        show_phase : bool
            Include phase subplot
        figsize : tuple, optional
            Figure size
        title : str, optional
            Figure title

        Returns
        -------
        fig, axes
        """
        import matplotlib.pyplot as plt

        if results is None:
            # Use current solution
            if self._S_matrix is None:
                raise self._no_results("No S-parameters yet")

            results = {
                'frequencies': self.frequencies,
                f'S_{self._current_global_method or "solution"}': self._S_matrix,
                'methods': [self._current_global_method or 'solution']
            }

        methods = results.get('methods', ['solution'])
        frequencies = results['frequencies'] / 1e9

        # Get first available S-matrix to determine size
        S_first = None
        for m in methods:
            S_first = results.get(f'S_{m}')
            if S_first is not None:
                break

        if S_first is None:
            raise ValueError("No S-parameters in results")

        n_ports = S_first.shape[1]

        # Default parameters
        if params is None:
            if n_ports == 2:
                params = ['S11', 'S21']
            else:
                params = [f'S{i + 1}{j + 1}' for i in range(min(2, n_ports)) for j in range(min(2, n_ports))]

        # Parse parameters
        param_list = []
        for p in params:
            try:
                i = int(p[1]) - 1
                j = int(p[2]) - 1
                if 0 <= i < n_ports and 0 <= j < n_ports:
                    param_list.append((p.upper(), i, j))
            except (ValueError, IndexError):
                pass

        n_params = len(param_list)
        n_cols = min(2, n_params)
        n_rows = (n_params + n_cols - 1) // n_cols
        if show_phase:
            n_rows *= 2

        if figsize is None:
            figsize = (6 * n_cols, 3 * n_rows)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)

        if title:
            fig.suptitle(title, fontsize=14, fontweight='bold')

        colors = plt.cm.tab10.colors

        for idx, (pname, i, j) in enumerate(param_list):
            if show_phase:
                ax_mag = axes[2 * (idx // n_cols), idx % n_cols]
                ax_ph = axes[2 * (idx // n_cols) + 1, idx % n_cols]
            else:
                ax_mag = axes[idx // n_cols, idx % n_cols]
                ax_ph = None

            for m_idx, method in enumerate(methods):
                S_m = results.get(f'S_{method}')
                if S_m is None:
                    continue

                s_data = S_m[:, i, j]
                color = colors[m_idx % len(colors)]
                label = method.capitalize() if len(methods) > 1 else None

                # Magnitude
                if db_scale:
                    mag = 20 * np.log10(np.abs(s_data) + 1e-12)
                    ylabel = f'|{pname}| (dB)'
                else:
                    mag = np.abs(s_data)
                    ylabel = f'|{pname}|'

                ax_mag.plot(frequencies, mag, color=color, linewidth=1.5, label=label)

                # Phase
                if ax_ph is not None:
                    phase = np.angle(s_data, deg=True)
                    ax_ph.plot(frequencies, phase, color=color, linewidth=1.5)

            ax_mag.set_ylabel(ylabel)
            ax_mag.set_title(pname)
            ax_mag.grid(True, alpha=0.3)
            if len(methods) > 1:
                ax_mag.legend(fontsize=8)

            if ax_ph is not None:
                ax_ph.set_xlabel('Frequency (GHz)')
                ax_ph.set_ylabel(f'∠{pname} (°)')
                ax_ph.grid(True, alpha=0.3)
            else:
                ax_mag.set_xlabel('Frequency (GHz)')

        # Hide unused
        total_axes = n_rows * n_cols
        used = n_params * (2 if show_phase else 1)
        for idx in range(used, total_axes):
            axes.flat[idx].set_visible(False)

        fig.tight_layout()
        return fig, axes

    # === Visualization methods ===

    def plot_port_mode(
        self,
        port: str,
        mode: int = 0,
        component: Literal['real', 'imag', 'abs', 'all'] = None,
        **kwargs
    ) -> None:
        """Visualize port eigenmode pattern."""
        if self.port_modes is None:
            raise self._no_port_modes()

        if port not in self.port_modes:
            raise ValueError(f"Port '{port}' not found. Available: {list(self.port_modes.keys())}")

        if mode not in self.port_modes[port]:
            raise ValueError(f"Mode {mode} not found for port '{port}'")

        mode_cf = self.port_modes[port][mode]

        fc_dict = self.port_solver.get_cutoff_frequencies_dict()
        fc = fc_dict.get(port, {}).get(mode, 0)

        role = "external" if port in self._external_ports else "between domains"
        caption(f"Mode {self.port_solver.short_mode_name(port, mode)}", port, role,
                f"cutoff {fc / 1e9:.4f} GHz", component if component != 'all' else '')

        if component == 'abs':
            cf_plot = Norm(mode_cf)
        elif component == 'real':
            cf_plot = mode_cf.real
        elif component == 'imag':
            cf_plot = mode_cf.imag
        elif component == 'all':
            pr.echo("Real part")
            _display_webgui_fallback(Draw(mode_cf.real, self.mesh, **kwargs))
            pr.echo("Imaginary part")
            _display_webgui_fallback(Draw(mode_cf.imag, self.mesh, **kwargs))
            pr.echo("Magnitude")
            _display_webgui_fallback(Draw(Norm(mode_cf), self.mesh, **kwargs))
            return
        else:
            cf_plot = mode_cf

        _display_webgui_fallback(Draw(cf_plot, self.mesh, **kwargs))
    def plot_field(
        self,
        freq_idx: int = 0,
        excitation_port: Optional[str] = None,
        excitation_mode: int = 0,
        domain: Optional[str] = None,
        component: Literal['real', 'imag', 'abs'] = None,
        field_type: Literal['E', 'H'] = 'E',
        clipping: Optional[Dict] = None,
        euler_angles: Optional[Sequence[float]] = (45, -45, 0),
        **kwargs
    ) -> None:
        """
        Visualize computed field at a specific frequency.

        Parameters
        ----------
        freq_idx : int
            Frequency index
        excitation_port : str, optional
            Port used for excitation. If None, uses first available port.
        excitation_mode : int
            Mode index for excitation
        domain : str, optional
            Domain to visualize. Required for per-domain snapshots in
            compound structures. Use 'global' for coupled solve snapshots.
        component : {'real', 'imag', 'abs'}
            Field component to plot
        field_type : {'E', 'H'}
            Electric or magnetic field
        clipping : dict, optional
            Clipping plane specification
        **kwargs
            Additional arguments passed to Draw()
            :param euler_angles:
        """
        if self.frequencies is None:
            raise self._no_results("No fields yet")

        if freq_idx >= len(self.frequencies):
            raise ValueError(f"freq_idx {freq_idx} out of range [0, {len(self.frequencies) - 1}]")

        freq = self.frequencies[freq_idx]
        omega = 2 * np.pi * freq

        # Determine which snapshots to use
        snapshot_key, fes, available_ports = self._get_snapshot_context(domain)

        if excitation_port is None:
            excitation_port = available_ports[0]

        if excitation_port not in available_ports:
            raise ValueError(
                f"Port '{excitation_port}' not available for {snapshot_key}. "
                f"Available: {available_ports}"
            )

        # Reconstruct field from snapshots
        E_gf = self._reconstruct_field(
            freq_idx, excitation_port, excitation_mode,
            snapshot_key, fes, available_ports
        )

        # Select field type
        if field_type == 'E':
            field_cf = E_gf
            field_label = "E"
        elif field_type == 'H':
            # Faraday, e^{+jwt}: curl E = -j w mu H  =>  H = j curl(E) / (w mu)
            _eps_r_cf, mu_r_cf = self._build_material_cfs()
            field_cf = (1j / (omega * mu0 * mu_r_cf)) * curl(E_gf)
            field_label = "H"
        else:
            raise ValueError(f"Invalid field_type: {field_type}")

        # Select component
        if component == 'abs':
            cf_plot = Norm(field_cf)
        elif component == 'real':
            cf_plot = field_cf.real
        elif component == 'imag':
            cf_plot = field_cf.imag
        else:
            cf_plot = field_cf

        caption(f"{field_label} field", self._subject(), f"{freq / 1e9:.4f} GHz",
                f"excited at {excitation_port}, mode {excitation_mode}",
                '' if snapshot_key == 'global' else snapshot_key, component or '')

        draw_kwargs = kwargs.copy()
        if clipping:
            draw_kwargs['clipping'] = clipping

        if euler_angles:
            draw_kwargs['euler_angles'] = list(euler_angles)

        _display_webgui_fallback(Draw(BoundaryFromVolumeCF(cf_plot), self.mesh, **draw_kwargs))
    def _get_snapshot_context(
        self,
        domain: Optional[str]
    ) -> Tuple[str, HCurl, List[str]]:
        """
        Determine snapshot context based on domain specification.

        Returns
        -------
        tuple
            (snapshot_key, fes, available_ports)
        """
        # An explicit domain wins; 'global' is only the default when none is given.
        if domain == 'global' or (domain is None and 'global' in self.snapshots):
            if 'global' not in self.snapshots:
                raise ValueError("Global snapshots not available.")
            return (
                'global',
                self._fes_global,
                self._external_ports if self.is_compound else self._ports
            )

        if domain is not None:
            if domain not in self.snapshots:
                raise ValueError(
                    f"Snapshots for domain '{domain}' not available. "
                    f"Available: {list(self.snapshots.keys())}"
                )
            return (
                domain,
                self._fes[domain],
                self.domain_port_map[domain]
            )

        # Auto-detect
        if self.n_domains == 1:
            d = self.domains[0]
            if d in self.snapshots:
                return d, self._fes[d], self._ports
            elif 'global' in self.snapshots:
                return 'global', self._fes_global, self._ports

        # For compound structures, require explicit specification
        raise ValueError(
            "For compound structures, specify 'domain' parameter. "
            f"Available snapshots: {list(self.snapshots.keys())}"
        )

    def _reconstruct_field(
        self,
        freq_idx: int,
        excitation_port: str,
        excitation_mode: int,
        snapshot_key: str,
        fes: HCurl,
        available_ports: List[str]
    ) -> GridFunction:
        """Reconstruct GridFunction from stored snapshot."""
        snapshots = self.snapshots.get(snapshot_key)
        if snapshots is None:
            raise ValueError(
                f"No snapshots for '{snapshot_key}'. "
                "Use store_snapshots=True in solve()."
            )

        # Snapshot columns are stored per frequency in excitation order: the
        # ports in order, each with its (sorted) modes -- ports may carry
        # different numbers of modes.
        excitations = [(p, m) for p in available_ports
                       if self.port_modes and p in self.port_modes
                       for m in sorted(self.port_modes[p])]
        if not excitations:  # no port-mode data (e.g. after a partial load)
            n_modes = self._n_modes_per_port or 1
            excitations = [(p, m) for p in available_ports for m in range(n_modes)]
        if (excitation_port, excitation_mode) not in excitations:
            raise ValueError(
                f"No excitation ({excitation_port!r}, mode {excitation_mode}). "
                f"Available: {excitations}")
        snapshot_idx = (freq_idx * len(excitations)
                        + excitations.index((excitation_port, excitation_mode)))

        if snapshot_idx >= snapshots.shape[1]:
            raise ValueError(
                f"Snapshot index {snapshot_idx} out of range "
                f"(max {snapshots.shape[1] - 1})"
            )

        E_gf = GridFunction(fes)
        E_gf.vec.FV().NumPy()[:] = snapshots[:, snapshot_idx]

        return E_gf

    def plot_s_parameters(
        self,
        db: bool = True,
        show_phase: bool = False,
        params: Optional[List[str]] = None,
        figsize: Tuple[float, float] = (10, 6),
        title: Optional[str] = None,
        source: Literal['global', 'coupled'] = 'global',
        **kwargs
    ) -> None:
        """
        Plot S-parameters.

        Parameters
        ----------
        db : bool
            Plot magnitude in dB
        show_phase : bool
            Include phase plot
        params : list, optional
            Specific parameters to plot, e.g., ['S11', 'S21'].
            If None, plots all.
        figsize : tuple
            Figure size
        title : str, optional
            Plot title
        source : {'global', 'coupled'}
            Which results to plot:
            - 'global': Current global results
            - 'coupled': Cached coupled results
        **kwargs
            Additional arguments passed to plot functions
        """
        import matplotlib.pyplot as plt

        # Get appropriate S-matrix
        if source == 'coupled' and self._S_global_coupled is not None:
            S = self._S_global_coupled
            method_label = "Coupled"
        else:
            S = self._S_matrix
            method_label = self._current_global_method or "Global"

        if S is None:
            raise self._no_results("No S-parameters yet")

        freqs_ghz = self.frequencies / 1e9
        n_ports = S.shape[1]

        # Determine which parameters to plot
        if params is None:
            params = [f'S{i+1}{j+1}' for i in range(n_ports) for j in range(n_ports)]

        # Setup figure
        if show_phase:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=figsize)

        # Plot each parameter
        for param in params:
            # Parse parameter name (e.g., 'S11', 'S21')
            i = int(param[1]) - 1
            j = int(param[2]) - 1

            if i >= n_ports or j >= n_ports:
                pr.warning(f"There is no {param}: it is left out of the plot",
                           context=(self._subject(), modes_text(n_ports)))
                continue

            s_val = S[:, i, j]

            if db:
                mag = 20 * np.log10(np.abs(s_val) + 1e-12)
                ax1.plot(freqs_ghz, mag, label=param, **kwargs)
            else:
                ax1.plot(freqs_ghz, np.abs(s_val), label=param, **kwargs)

            if show_phase:
                phase = np.angle(s_val, deg=True)
                ax2.plot(freqs_ghz, phase, label=param, **kwargs)

        # Format magnitude plot
        ax1.set_ylabel('Magnitude (dB)' if db else 'Magnitude')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        if title:
            ax1.set_title(title)
        else:
            ax1.set_title(f'S-Parameters ({method_label} Method)')

        # Format phase plot
        if show_phase:
            ax2.set_xlabel('Frequency (GHz)')
            ax2.set_ylabel('Phase (degrees)')
            ax2.legend(loc='best')
            ax2.grid(True, alpha=0.3)
        else:
            ax1.set_xlabel('Frequency (GHz)')

        plt.tight_layout()
        plt.show()

    def plot_z_parameters(
        self,
        params: Optional[List[str]] = None,
        show_imag: bool = True,
        figsize: Tuple[float, float] = (10, 6),
        title: Optional[str] = None,
        source: Literal['global', 'coupled'] = 'global',
        **kwargs
    ) -> None:
        """
        Plot Z-parameters.

        Parameters
        ----------
        params : list, optional
            Specific parameters to plot, e.g., ['Z11', 'Z21'].
            If None, plots all.
        show_imag : bool
            Plot imaginary part (reactance)
        figsize : tuple
            Figure size
        title : str, optional
            Plot title
        source : {'global', 'coupled'}
            Which results to plot
        **kwargs
            Additional arguments passed to plot functions
        """
        import matplotlib.pyplot as plt

        # Get appropriate Z-matrix
        if source == 'coupled' and self._Z_global_coupled is not None:
            Z = self._Z_global_coupled
            method_label = "Coupled"
        else:
            Z = self._Z_matrix
            method_label = self._current_global_method or "Global"

        if Z is None:
            raise self._no_results("No Z-parameters yet")

        freqs_ghz = self.frequencies / 1e9
        n_ports = Z.shape[1]

        # Determine which parameters to plot
        if params is None:
            params = [f'Z{i+1}{j+1}' for i in range(n_ports) for j in range(n_ports)]

        # Setup figure
        if show_imag:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=figsize)

        # Plot each parameter
        for param in params:
            i = int(param[1]) - 1
            j = int(param[2]) - 1

            if i >= n_ports or j >= n_ports:
                pr.warning(f"There is no {param}: it is left out of the plot",
                           context=(self._subject(), modes_text(n_ports)))
                continue

            z_val = Z[:, i, j]

            ax1.plot(freqs_ghz, np.real(z_val), label=f'Re({param})', **kwargs)

            if show_imag:
                ax2.plot(freqs_ghz, np.imag(z_val), label=f'Im({param})', **kwargs)

        # Format real part plot
        ax1.set_ylabel('Resistance (Ω)')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        if title:
            ax1.set_title(title)
        else:
            ax1.set_title(f'Z-Parameters ({method_label} Method)')

        # Format imaginary part plot
        if show_imag:
            ax2.set_xlabel('Frequency (GHz)')
            ax2.set_ylabel('Reactance (Ω)')
            ax2.legend(loc='best')
            ax2.grid(True, alpha=0.3)
        else:
            ax1.set_xlabel('Frequency (GHz)')

        plt.tight_layout()
        plt.show()

    def plot_domain_s_parameters(
        self,
        domain: str,
        db: bool = True,
        show_phase: bool = False,
        figsize: Tuple[float, float] = (10, 6),
        **kwargs
    ) -> None:
        """
        Plot S-parameters for a specific domain.

        Parameters
        ----------
        domain : str
            Domain name
        db : bool
            Plot magnitude in dB
        show_phase : bool
            Include phase plot
        figsize : tuple
            Figure size
        **kwargs
            Additional arguments passed to plot functions
        """
        import matplotlib.pyplot as plt

        if domain not in self._S_per_domain:
            raise ValueError(
                f"S-parameters for domain '{domain}' not available. "
                "Solve with per_domain=True and compute_s_params=True."
            )

        S = self.get_domain_s_matrix(domain)
        freqs_ghz = self.frequencies / 1e9
        n_ports = S.shape[1]
        domain_ports = self.domain_port_map[domain]

        # Setup figure
        if show_phase:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=figsize)

        # Plot all parameters
        for i in range(n_ports):
            for j in range(n_ports):
                label = f'S{i+1}{j+1}'
                s_val = S[:, i, j]

                if db:
                    mag = 20 * np.log10(np.abs(s_val) + 1e-12)
                    ax1.plot(freqs_ghz, mag, label=label, **kwargs)
                else:
                    ax1.plot(freqs_ghz, np.abs(s_val), label=label, **kwargs)

                if show_phase:
                    phase = np.angle(s_val, deg=True)
                    ax2.plot(freqs_ghz, phase, label=label, **kwargs)

        ax1.set_ylabel('Magnitude (dB)' if db else 'Magnitude')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_title(f'S-Parameters: Domain "{domain}"\nPorts: {domain_ports}')

        if show_phase:
            ax2.set_xlabel('Frequency (GHz)')
            ax2.set_ylabel('Phase (degrees)')
            ax2.legend(loc='best')
            ax2.grid(True, alpha=0.3)
        else:
            ax1.set_xlabel('Frequency (GHz)')

        plt.tight_layout()
        plt.show()
