"""Z- and S-parameters of the solve, per domain and as a whole, and their export."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, Optional, Union, Literal
from pathlib import Path
import numpy as np
from cavsim3d.solvers.base import ParameterConverter
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import plural
from cavsim3d.utils.views import SweepResults, sweep_text


class ResultsMixin:
    """Z- and S-parameters of the solve, per domain and as a whole, and their export."""

    def _compute_per_domain_s_from_z(self) -> None:
        """Compute per-domain S-matrices from per-domain Z data."""
        n_freqs = len(self.frequencies)

        for domain in self.domains:
            if domain not in self._Z_per_domain:
                continue

            order = self._domain_port_mode_order(domain)

            # Build Z-matrix for this domain in the port-mode order.
            Z_d = self._domain_dict_to_matrix(domain, self._Z_per_domain[domain])

            self._S_per_domain[domain] = {}
            # The FOM normalises its port modes to the WAVE impedance, so the
            # raw Z is in that normalisation. When the reported reference is
            # the line impedance (CST's convention for TEM), Z has to be
            # rescaled with it: z_to_s(a*Z, a*Z0) == z_to_s(Z, Z0), so scaling
            # Z and Z0 by the same per-port factor leaves S untouched while
            # turning Z into physical line-referenced ohms.
            scale = np.ones(len(order))
            for ri, (_pi, pn, m) in enumerate(order):
                zt = self._get_port_impedance(pn, m, self.frequencies[0])
                zw = self._port_wave_impedance(pn, m, self.frequencies[0])
                if zw is not None and abs(zw) > 1e-12:
                    scale[ri] = abs(zt) / abs(zw)
            scale_mat = np.sqrt(np.outer(scale, scale))
            if not np.allclose(scale_mat, 1.0):
                Z_d = Z_d * scale_mat[None, :, :]

            for k in range(n_freqs):
                freq = self.frequencies[k]
                Z0_d = np.diag([
                    self._get_port_impedance(pn, m, freq) for (_pi, pn, m) in order
                ])
                S_d = ParameterConverter.z_to_s(Z_d[k], Z0_d)
                for ri, (pi, _pn, mi) in enumerate(order):
                    for ci, (pj, _pm, mj) in enumerate(order):
                        key = f'{pi + 1}({mi + 1}){pj + 1}({mj + 1})'
                        if key not in self._S_per_domain[domain]:
                            self._S_per_domain[domain][key] = np.zeros(n_freqs, dtype=complex)
                        self._S_per_domain[domain][key][k] = S_d[ri, ci]

    def _build_results_dict(
        self,
        compute_s_params: bool,
        per_domain: bool,
        global_method: Optional[str]
    ) -> Dict:
        """Build comprehensive results dictionary."""
        results = {
            'frequencies': self.frequencies,
            'method': global_method,
            'is_compound': self.is_compound,
            'n_domains': self.n_domains,
            'domains': self.domains,
            'all_ports': self._ports,
            'external_ports': self._external_ports,
            'internal_ports': self._internal_ports,
        }

        # Global results (None in the results of the domains, whatever else is stored)
        whole = not per_domain
        if whole or global_method is not None:
            results['Z'] = self._Z_matrix if whole else None
            results['S'] = self._S_matrix if whole and compute_s_params else None
            results['Z_dict'] = self.Z_dict if whole else None
            results['S_dict'] = self.S_dict if whole and compute_s_params else None
            # External ports for compounds
            results['ports'] = self.ports if whole else self.all_ports

        # Per-domain results
        if per_domain:
            results['Z_per_domain'] = self._Z_per_domain.copy()
            results['S_per_domain'] = self._S_per_domain.copy() if compute_s_params else None
            results['domain_port_map'] = self.domain_port_map.copy()

        # Beam: generalised matrices (with labels) per system
        if self._beam_tilde:
            from cavsim3d.solvers import beam as bm
            if 'global' in self._beam_tilde and whole:
                results.update(bm.results_entries(self._beam_tilde['global']))
            if per_domain:
                results['Z_tilde_per_domain'] = {
                    d: t['Z_tilde'] for d, t in self._beam_tilde.items() if d != 'global'}
                results['S_csc_per_domain'] = {
                    d: t['S_csc'] for d, t in self._beam_tilde.items() if d != 'global'}

        # Snapshots
        results['snapshots'] = self.snapshots.copy()

        # Residuals
        results['residuals'] = self._residuals.copy()

        return SweepResults(results)._label(
            'Sweep results', (self._subject(), sweep_text(self.frequencies)))

    def get_coupled_results(self) -> Optional[Dict]:
        """Get cached coupled results if available."""
        if self._Z_global_coupled is None:
            return None

        return {
            'Z': self._Z_global_coupled,
            'S': self._S_global_coupled,
            'frequencies': self.frequencies,
            'method': 'coupled'
        }

    # === Per-domain access methods ===

    def get_domain_z_matrix(
        self,
        domain: str,
        freq_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Get Z-matrix for a specific domain.

        Parameters
        ----------
        domain : str
            Domain name
        freq_idx : int, optional
            Frequency index. If None, returns all frequencies.

        Returns
        -------
        Z : ndarray
            Z-parameter matrix. Shape (n_ports, n_ports) if freq_idx given,
            otherwise (n_freqs, n_ports, n_ports).
        """
        if domain not in self._Z_per_domain:
            raise KeyError(
                f"Domain '{domain}' not found. "
                f"Available: {list(self._Z_per_domain.keys())}"
            )

        Z_full = self._domain_dict_to_matrix(domain, self._Z_per_domain[domain])
        if freq_idx is not None:
            return Z_full[freq_idx]
        return Z_full

    def _domain_dict_to_matrix(self, domain: str, data: Dict[str, np.ndarray]) -> np.ndarray:
        """Per-domain ``{'i(m)j(n)': values}`` dict -> (n_freq, N, N) matrix.

        Rows/columns follow :meth:`_domain_port_mode_order`, so ports may carry
        different numbers of modes.  Per-domain keys are row-first
        (``'<row port>(<row mode>)<col port>(<col mode>)'``).
        """
        order = self._domain_port_mode_order(domain)
        n = len(order)
        out = np.zeros((len(self.frequencies), n, n), dtype=complex)
        for ri, (pi, _pn, mi) in enumerate(order):
            for ci, (pj, _pm, mj) in enumerate(order):
                key = f'{pi + 1}({mi + 1}){pj + 1}({mj + 1})'
                if key in data:
                    out[:, ri, ci] = data[key]
        return out

    def get_domain_s_matrix(
        self,
        domain: str,
        freq_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Get S-matrix for a specific domain.

        Parameters
        ----------
        domain : str
            Domain name
        freq_idx : int, optional
            Frequency index. If None, returns all frequencies.

        Returns
        -------
        S : ndarray
            S-parameter matrix. Shape (n_ports, n_ports) if freq_idx given,
            otherwise (n_freqs, n_ports, n_ports).
        """
        if domain not in self._S_per_domain:
            raise KeyError(
                f"Domain '{domain}' S-parameters not computed. "
                f"Call solve() with per_domain=True and compute_s_params=True."
            )

        S_full = self._domain_dict_to_matrix(domain, self._S_per_domain[domain])
        if freq_idx is not None:
            return S_full[freq_idx]
        return S_full

    def get_domain_results(self, domain: str) -> Dict:
        """
        Get all results for a specific domain.

        Parameters
        ----------
        domain : str
            Domain name

        Returns
        -------
        dict
            Dictionary with Z, S, frequencies, ports for the domain
        """
        if domain not in self._Z_per_domain:
            raise KeyError(
                f"Domain '{domain}' not found. "
                f"Available: {list(self._Z_per_domain.keys())}"
            )

        domain_ports = self.domain_port_map[domain]

        return {
            'frequencies': self.frequencies,
            'Z': self.get_domain_z_matrix(domain),
            'S': self.get_domain_s_matrix(domain) if domain in self._S_per_domain else None,
            'Z_dict': self._Z_per_domain[domain].copy(),
            'S_dict': self._S_per_domain.get(domain, {}).copy(),
            'ports': domain_ports,
            'n_ports': len(domain_ports),
            'snapshots': self.snapshots.get(domain)
        }

    def get_all_domain_results(self) -> Dict[str, Dict]:
        """Get results for all domains."""
        return {d: self.get_domain_results(d) for d in self.domains if d in self._Z_per_domain}

    # === ROM interface ===

    def get_rom_data(self, domain: Optional[str] = None) -> Dict:
        """
        Get data needed for reduced order modeling.

        Parameters
        ----------
        domain : str, optional
            Specific domain to get data for.
            'global' for global coupled system.
            If None, returns data for all domains and global.

        Returns
        -------
        dict
            Dictionary with M, K, B, W (snapshots), fes for requested domain(s)
        """
        if domain == 'global':
            return {
                'M': self.M_global,
                'K': self.K_global,
                'B': self.B_global,
                'C': self.C_global,
                'D': self.D_global,
                'W': self.snapshots.get('global'),
                'fes': self._fes_global,
                'ports': self._external_ports if self.is_compound else self._ports,
                'n_ports': len(self._external_ports) if self.is_compound else self._n_ports
            }

        if domain is not None:
            if domain != 'global' and domain not in self.domains:
                raise KeyError(f"Domain '{domain}' not found. Available: {self.domains}")
            
            if domain == 'global':
                # Already handled above, but for completeness
                return {
                    'M': self.M_global,
                    'K': self.K_global,
                    'B': self.B_global,
                    'W': self.snapshots.get('global'),
                    'fes': self._fes_global,
                    'ports': self._external_ports if self.is_compound else self._ports,
                    'n_ports': len(self._external_ports) if self.is_compound else self._n_ports
                }

            # For specific domain, check if we have per-domain matrices
            M = self.M.get(domain)
            K = self.K.get(domain)
            B = self.B.get(domain)
            C = self.C.get(domain)
            D = self.D.get(domain)
            W = self.snapshots.get(domain)
            fes = self._fes.get(domain)
            
            # Fallback for single-domain projects
            if not self.is_compound:
                if M is None: M = self.M_global
                if K is None: K = self.K_global
                if B is None: B = self.B_global
                if C is None: C = self.C_global
                if D is None: D = self.D_global
                if W is None: W = self.snapshots.get('global')
                if fes is None: fes = self._fes_global

            return {
                'M': M,
                'K': K,
                'B': B,
                'C': C,
                'D': D,
                'W': W,
                'fes': fes,
                'ports': self.domain_port_map.get(domain, []),
                'n_ports': len(self.domain_port_map.get(domain, []))
            }

        # Return all
        results = {}

        for d in self.domains:
            M = self.M.get(d)
            K = self.K.get(d)
            B = self.B.get(d)
            W = self.snapshots.get(d)
            fes = self._fes.get(d)
            
            if not self.is_compound:
                if M is None: M = self.M_global
                if K is None: K = self.K_global
                if B is None: B = self.B_global
                if W is None: W = self.snapshots.get('global')
                if fes is None: fes = self._fes_global

            results[d] = {
                'M': M,
                'K': K,
                'B': B,
                'W': W,
                'fes': fes,
                'ports': self.domain_port_map.get(d, [])
            }

        if self.M_global is not None:
            results['global'] = {
                'M': self.M_global,
                'K': self.K_global,
                'B': self.B_global,
                'C': self.C_global,
                'D': self.D_global,
                'W': self.snapshots.get('global'),
                'fes': self._fes_global,
                'ports': self._external_ports if self.is_compound else self._ports
            }

        return results

    # === Utility methods ===

    def get_frequency_index(self, freq_ghz: float) -> int:
        """
        Get the closest frequency index for a given frequency in GHz.

        Parameters
        ----------
        freq_ghz : float
            Frequency in GHz

        Returns
        -------
        int
            Index of closest frequency sample
        """
        if self.frequencies is None:
            raise self._no_results()

        freq_hz = freq_ghz * 1e9
        idx = np.argmin(np.abs(self.frequencies - freq_hz))
        return idx

    def get_s_at_frequency(
        self,
        freq_ghz: float,
        source: Literal['global', 'coupled'] = 'global'
    ) -> np.ndarray:
        """
        Get S-matrix at a specific frequency.

        Parameters
        ----------
        freq_ghz : float
            Frequency in GHz
        source : {'global', 'coupled'}
            Which results to use

        Returns
        -------
        S : ndarray
            S-parameter matrix at the specified frequency
        """
        idx = self.get_frequency_index(freq_ghz)

        if source == 'coupled' and self._S_global_coupled is not None:
            return self._S_global_coupled[idx]
        else:
            if self._S_matrix is None:
                raise self._no_results("No S-parameters yet")
            return self._S_matrix[idx]

    def get_z_at_frequency(
        self,
        freq_ghz: float,
        source: Literal['global', 'coupled'] = 'global'
    ) -> np.ndarray:
        """
        Get Z-matrix at a specific frequency.

        Parameters
        ----------
        freq_ghz : float
            Frequency in GHz
        source : {'global', 'coupled'}
            Which results to use

        Returns
        -------
        Z : ndarray
            Z-parameter matrix at the specified frequency
        """
        idx = self.get_frequency_index(freq_ghz)

        if source == 'coupled' and self._Z_global_coupled is not None:
            return self._Z_global_coupled[idx]
        else:
            if self._Z_matrix is None:
                raise self._no_results("No Z-parameters yet")
            return self._Z_matrix[idx]

    def export_touchstone(
        self,
        filename: Union[str, Path],
        source: Literal['global', 'coupled'] = 'global',
        format: Literal['MA', 'DB', 'RI'] = 'MA',
        z0: Optional[float] = 50.0
    ) -> str:
        """
        Export S-parameters to a Touchstone v1 (``.sNp``) file.

        Parameters
        ----------
        filename : str or Path
            Output filename (``.sNp`` is appended if missing)
        source : {'global', 'coupled'}
            Which results to export
        format : {'MA', 'DB', 'RI'}
            Data format (Magnitude-Angle, dB-Angle, Real-Imaginary)
        z0 : float or None
            Reference impedance in ohm (default 50).  Every port is
            renormalised to it (via Z), so the file's ``R <z0>`` option line
            is exact and any circuit simulator reads the data correctly.
            ``None``: write S exactly as solved, each port referenced to its
            own impedance (modal wave impedance for TE/TM, line impedance for
            TEM) -- the values ``fom.plot_s`` shows.  Touchstone has no way
            to state those (frequency-dependent) references: the option line
            then says ``R 50`` only nominally, the true references are listed
            in the header comments, and a warning says so.

        Returns
        -------
        str
            The path written.
        """
        if source == 'coupled' and self._S_global_coupled is not None:
            S, Z = self._S_global_coupled, self._Z_global_coupled
        else:
            S, Z = self._S_matrix, self._Z_matrix

        if S is None:
            raise self._no_results("No S-parameters yet")
        if format not in ('MA', 'DB', 'RI'):
            raise ValueError(f"format must be 'MA', 'DB' or 'RI', got {format!r}")

        if z0 is not None:
            if Z is None:
                raise ValueError("Renormalising to z0 needs the Z-parameters.")
            z0 = float(z0)
            if not (np.isfinite(z0) and z0 > 0):
                raise ValueError(f"z0 must be a positive impedance in ohm, got {z0!r}")
            S = ParameterConverter.z_to_s(Z, z0)
        else:
            pr.warning(
                "The file says R 50, but S is referenced to each port's own impedance",
                context=(self._subject(), "export_touchstone(z0=None)"),
                note="A program that reads the file takes its data as 50 Ohm S-parameters.",
                hint="Leave out `z0`, or set it to 50, for a file that is right as written.")

        n_ports = S.shape[1]
        n_freqs = len(self.frequencies)

        # Construct filename with proper extension
        filename = str(filename)
        if not filename.endswith(f'.s{n_ports}p'):
            filename = f"{filename}.s{n_ports}p"

        def pair(v):
            if format == 'MA':
                return f"{np.abs(v):.9e} {np.angle(v, deg=True):.6f}"
            if format == 'DB':
                return f"{20 * np.log10(np.abs(v) + 1e-300):.9e} {np.angle(v, deg=True):.6f}"
            return f"{v.real:.9e} {v.imag:.9e}"

        with open(filename, 'w') as f:
            f.write("! Touchstone file exported from cavsim3d FrequencyDomainSolver\n")
            f.write(f"! Method: {source}\n")
            f.write(f"! Ports: {n_ports}\n")
            if z0 is None:
                f.write("! S is referenced to each port's own impedance (not to R):\n")
                try:
                    zref = np.diag(self._get_impedance_matrix(self.frequencies[0]))
                    for i, zr in enumerate(zref, 1):
                        f.write(f"!   port-mode {i}: Z_ref = {zr:.6g} ohm at "
                                f"{self.frequencies[0] / 1e9:.6g} GHz\n")
                except Exception:
                    pass
            else:
                f.write(f"! Every port-mode renormalised to {z0:g} ohm\n")
            f.write(f"# GHz S {format} R {50.0 if z0 is None else float(z0)}\n")

            for k in range(n_freqs):
                Sk = S[k]
                if n_ports == 2:
                    # Touchstone v1 2-port order is S11 S21 S12 S22
                    rows = [[Sk[0, 0], Sk[1, 0], Sk[0, 1], Sk[1, 1]]]
                else:
                    rows = [list(Sk[i, :]) for i in range(n_ports)]
                lines = []
                for row in rows:
                    # at most 4 pairs per line
                    for c in range(0, len(row), 4):
                        lines.append("  ".join(pair(v) for v in row[c:c + 4]))
                f.write(f"{self.frequencies[k] / 1e9:.9e}  {lines[0]}\n")
                for ln in lines[1:]:
                    f.write(f"  {ln}\n")

        live.line("Touchstone file", filename, plural(n_freqs, "frequency", "frequencies"),
                  "each port's own impedance" if z0 is None else f"{z0:g} Ohm")
        return filename
