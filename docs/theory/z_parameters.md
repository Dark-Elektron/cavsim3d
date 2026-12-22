# 4. Z-Parameter Extraction

Every port mode has a modal voltage and a modal current. The port condition in the weak form
fixes one of them, or a combination of the two, and the solution gives the other. Which one is
fixed decides the matrix that the solve produces:

| Formulation | Given | Computed | A port mode that is not driven | Matrix |
|-------------|-------|----------|--------------------------------|--------|
| Impedance ([§4.2](#42-impedance-matrix)), the default | currents $\mathbf{I}$ | voltages $\mathbf{V}$ | open, $I_m = 0$ | $\mathbf{Z}$, in $\Omega$ |
| Admittance ([§4.3](#43-alternative-admittance-matrix)) | voltages $\mathbf{V}$ | currents $\mathbf{I}$ | short-circuited, $V_m = 0$ | $\mathbf{Y}$, in S |
| Scattering ([§4.4](#44-alternative-scattering-matrix)) | incoming waves $\mathbf{a}$ | outgoing waves $\mathbf{b}$ | matched, $a_m = 0$ | $\mathbf{S}$, dimensionless |

The code solves the impedance formulation and obtains the others from $\mathbf{Z}$
([§4.5](#45-comparison)).

## 4.1 Modal Voltage and Current

With the port fields expanded in the normalised modes, every port-mode $m$ carries a
**modal voltage** and a **modal current**[^marks]:

$$
V_m = \int_{\partial\Omega_\text{port}} \mathbf{E}\cdot\mathbf{e}_m\,\mathrm{d}S ,
\qquad
\mathbf{n}\times\mathbf{H}\big|_\text{port} = \sum_m I_m\,\mathbf{e}_m .
$$

With $\mathbf{v} = \mathbf{N}_j$, the port term of the weak form ([§2](variational.md)) is
$-j\omega\sum_m b_{j,m}\,I_m$. A field with the coefficients $\mathbf{x}$ has the voltages
$\mathbf{V} = \mathbf{B}^T\mathbf{x}$, since $\int \mathbf{N}_i\cdot\mathbf{e}_m\,\mathrm{d}S = b_{i,m}$.
The three formulations share these two relations and differ only in what they substitute for
$I_m$. Below, $\mathbf{A}(\omega) = \mathbf{K} + j\omega\,\mathbf{C} - \omega^2(\mathbf{M} - j\mathbf{D})$.

## 4.2 Impedance Matrix

**Boundary condition.** The currents are given: $\mathbf{n}\times\mathbf{H} = \sum_m I_m\,\mathbf{e}_m$
with $\mathbf{I}$ prescribed, a natural condition ([§2](variational.md)). A port mode that is not
driven has $I_m = 0$. It is open-circuited, and the port face is a magnetic wall for it.

**System.** The port term is known and moves to the right-hand side:

$$
\mathbf{A}(\omega)\,\mathbf{x} = j\omega\,\mathbf{B}\,\mathbf{I} .
$$

**Outputs.** For a unit current in each port mode in turn, the field coefficients are $j\mathbf{X}$,
with $\mathbf{A}\mathbf{X} = \omega\mathbf{B}$ (one column per excitation). The voltages
$\mathbf{V} = \mathbf{B}^T\mathbf{x}$ then give the impedance matrix as a single matrix product:

$$
\mathbf{V} = \mathbf{Z}\,\mathbf{I}, \qquad
\mathbf{Z}(\omega) = j\omega\,\mathbf{B}^T\mathbf{A}^{-1}\mathbf{B} = j \, \mathbf{B}^T \mathbf{X}(\omega) .
$$

$\mathbf{B}$ is real. Because the system matrix is symmetric -- complex symmetric with losses --
$\mathbf{Z}$ is symmetric: the structure is reciprocal[^pozar]. For a lossless structure
$\mathbf{Z}$ is purely imaginary. $\mathbf{A}$ is singular at the resonances of the structure with
every port face a magnetic wall, which are the eigenmodes of [§8](resonances.md). A lossless
$\mathbf{Z}$ has its poles there.

## 4.3 Alternative: Admittance Matrix

**Boundary condition.** The modal voltages are given,

$$
\int_{\Gamma_p}\mathbf{E}\cdot\mathbf{e}_m\,\mathrm{d}S = V_m ,
$$

for every carried mode. This constrains the field's component along $\mathbf{e}_m$, not the whole
tangential field. The currents are unknown, and $\mathbf{n}\times\mathbf{H} = \sum_m I_m\,\mathbf{e}_m$
still holds, so a mode that is not carried in $\mathbf{B}$ still sees a magnetic wall. A carried mode
that is not driven has $V_m = 0$: it is short-circuited.

**System.** The port term keeps its form, but the currents are unknowns and stay on the left. Each
voltage adds one row:

$$
\begin{bmatrix}\mathbf{A} & -j\omega\,\mathbf{B}\\ \mathbf{B}^T & \mathbf{0}\end{bmatrix}
\begin{bmatrix}\mathbf{x}\\ \mathbf{I}\end{bmatrix}
= \begin{bmatrix}\mathbf{0}\\ \mathbf{V}\end{bmatrix} .
$$

The currents are the Lagrange multipliers of the voltage constraints.

**Outputs.** For a unit voltage in each port mode in turn, the currents are the columns of

$$
\mathbf{I} = \mathbf{Y}\,\mathbf{V}, \qquad \mathbf{Y} = \mathbf{Z}^{-1} ,
$$

in siemens. The first row gives $\mathbf{x} = j\omega\mathbf{A}^{-1}\mathbf{B}\,\mathbf{I}$, which turns
the second row into $\mathbf{V} = \mathbf{Z}\,\mathbf{I}$. The direct solve and the inverse of
$\mathbf{Z}$ therefore give the same matrix, also after discretisation. The direct route avoids the
inverse, at the cost of a larger and indefinite system. $\mathbf{Y}$ has its poles where
$\mathbf{Z}$ is singular, at the resonances with the carried modes short-circuited.

## 4.4 Alternative: Scattering Matrix

**Waves.** The voltage and current of mode $m$ split into a wave $a_m$ that enters the structure and
a wave $b_m$ that leaves it. These are the pseudo-waves of Marks and Williams[^marks]:

$$
\mathbf{a} = \tfrac12\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}\bigl(\mathbf{V} + \mathbf{Z}_{\mathrm{ref}}\mathbf{I}\bigr), \qquad
\mathbf{b} = \tfrac12\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}\bigl(\mathbf{V} - \mathbf{Z}_{\mathrm{ref}}\mathbf{I}\bigr),
$$

or $\mathbf{V} = \mathbf{Z}_{\mathrm{ref}}^{1/2}(\mathbf{a} + \mathbf{b})$ and
$\mathbf{I} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbf{a} - \mathbf{b})$. With the modes normalised as
in [§3.2](ports.md#32-building-the-right-hand-side-b), $Z_{\mathrm{ref},m}$ is the wave impedance of
[§5.1](s_parameters.md#51-characteristic-wave-impedance). The line reference of
[§5.2](s_parameters.md#52-reference-impedance-wave-versus-line) rescales $\mathbf{V}$ and
$\mathbf{I}$ and leaves $\mathbf{S}$ unchanged.

**Boundary condition.** The incoming waves are given and the outgoing waves are unknown. Eliminating
$\mathbf{b}$ with the field's own voltage gives
$\mathbf{I} = 2\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{a} - \mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{V}$,
so that

$$
\mathbf{n}\times\mathbf{H} = \sum_m\Bigl(2Z_{\mathrm{ref},m}^{-1/2}\,a_m
- Z_{\mathrm{ref},m}^{-1}\int_{\Gamma_p}\mathbf{E}\cdot\mathbf{e}_m\,\mathrm{d}S\Bigr)\mathbf{e}_m .
$$

This is a modal **Robin** condition: it ties $\mathbf{n}\times\mathbf{H}$ to $\mathbf{E}$ on the face
instead of prescribing it. With $a_m = 0$ the mode is terminated in its reference impedance,
$I_m = -V_m/Z_{\mathrm{ref},m}$. A propagating mode (real $Z_{\mathrm{ref},m}$) leaves through the
port without reflection, and an evanescent mode (reactive $Z_{\mathrm{ref},m}$) decays as it would in
an infinitely long guide. Only the carried modes are terminated, and a mode not in $\mathbf{B}$ still
sees a magnetic wall. The port absorbs the outgoing field only where the carried modes describe
it.

**System.** In the port term $-j\omega\,\mathbf{B}\mathbf{I}$, the part with $\mathbf{x}$ stays on
the left:

$$
\bigl(\mathbf{A} + j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{B}^T\bigr)\,\mathbf{x}
= 2j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1/2}\,\mathbf{a} .
$$

Two things change with respect to [§4.2](#42-impedance-matrix). The system matrix carries the
reference load $j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{B}^T$, which for a
propagating mode is a loss term like $j\omega\,\mathbf{C}$. The right-hand side is driven by the
incoming waves.

**Outputs.** The outgoing waves are
$\mathbf{b} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{B}^T\mathbf{x} - \mathbf{a}$. For a unit
incoming wave in each port mode in turn, they are the columns of

$$
\mathbf{b} = \mathbf{S}\,\mathbf{a}, \qquad
\mathbf{S} = 2j\omega\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{B}^T
\bigl(\mathbf{A} + j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{B}^T\bigr)^{-1}
\mathbf{B}\,\mathbf{Z}_{\mathrm{ref}}^{-1/2} - \mathbb{1} ,
$$

dimensionless. This is the conversion of $\mathbf{Z}$ in [§5.3](s_parameters.md#53-z-to-s-conversion),
also after discretisation.

## 4.5 Comparison

| | Impedance | Admittance | Scattering |
|---|---|---|---|
| System matrix | $\mathbf{A}$ | $\begin{bmatrix}\mathbf{A} & -j\omega\mathbf{B}\\ \mathbf{B}^T & \mathbf{0}\end{bmatrix}$ | $\mathbf{A} + j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{B}^T$ |
| Unknowns | $\mathbf{x}$ | $\mathbf{x}$, $\mathbf{I}$ | $\mathbf{x}$ |
| Right-hand side | $j\omega\,\mathbf{B}\mathbf{I}$ | $\mathbf{0}$, $\mathbf{V}$ | $2j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{a}$ |
| Outputs | $\mathbf{V} = \mathbf{B}^T\mathbf{x}$ | $\mathbf{I}$ | $\mathbf{b} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{B}^T\mathbf{x} - \mathbf{a}$ |
| Depends on $\mathbf{Z}_{\mathrm{ref}}$ | no | no | yes |

All three describe the same structure: $\mathbf{Y} = \mathbf{Z}^{-1}$, and $\mathbf{S}$ follows from
$\mathbf{Z}$ by [§5.3](s_parameters.md#53-z-to-s-conversion). The fields follow from the impedance
solutions too: the matched ports of [§4.4](#44-alternative-scattering-matrix) drive the currents
$\mathbf{I} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbb{1} - \mathbf{S})\,\mathbf{a}$, so their field is
$\mathbf{x} = j\mathbf{X}\mathbf{I}$. All port modes must be solved for, because every column of
$\mathbf{Z}$ enters $\mathbf{S}$.

The code solves the impedance formulation. Its system matrix combines the frequency-independent
$\mathbf{K}$, $\mathbf{M}$, $\mathbf{C}$ and $\mathbf{D}$ with powers of $\omega$, and its excitation
$\mathbf{B}$ does not depend on frequency. The reduced models ([§6](reduction.md)) and the eigenmode
analysis ([§8](resonances.md)) work on exactly these matrices. The reference load of the scattering
formulation would break this structure. $\mathbf{Z}_{\mathrm{ref}}$ depends on frequency through
$\gamma_m$ and on the convention of [§5.2](s_parameters.md#52-reference-impedance-wave-versus-line),
so solving for $\mathbf{Z}$ keeps both out of the solve.

## References

///Footnotes Go Here///

[^marks]: R. B. Marks and D. F. Williams, "A general waveguide circuit theory," *J. Res.
    Natl. Inst. Stand. Technol.* **97**(5), 533–562 (1992).
    [doi:10.6028/jres.097.024](https://doi.org/10.6028/jres.097.024)
[^pozar]: D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, Hoboken, NJ, 2012), ch. 4.

---

**Next:** [5. Reference impedances and S-parameters](s_parameters.md)
