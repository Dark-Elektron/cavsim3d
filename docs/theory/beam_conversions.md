# 11. Conversions Between the Generalised Matrices

The formulations of [§10](generalised_matrices.md) derive each matrix from the weak form with its
own port condition. The matrices describe one linear relation between the voltages and currents of
the port modes and those of the beam, and differ only in which of these quantities are inputs, so any
one of them gives the others. The solve assembles $\tilde{\mathbf{Z}}$ (the impedance formulation), whose inputs are
the currents that the weak form takes as they are, and the other matrices are converted from it.

| Matrix | Port modes | Inputs | Outputs | Units | Reference impedances |
|--------|------------|--------|---------|-------|----------------------|
| $\tilde{\mathbf{Z}}$ ([§10.2](generalised_matrices.md#102-impedance-matrix)) | open | $\mathbf{I}$, $i$ | $\mathbf{V}$, $v$ | $\Omega$ | none |
| $\tilde{\mathbf{Y}}$ ([§10.3](generalised_matrices.md#103-alternative-admittance-matrices)) | short-circuited | $\mathbf{V}$, $v$ | $\mathbf{I}$, $i$ | S | none |
| $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ ([§10.4](generalised_matrices.md#104-alternative-scattering-matrices)) | matched | $\mathbf{a}$, $i$ | $\mathbf{b}$, $v$ | $\mathbf{S}$: 1; $\mathbf{k}$, $\mathbf{h}$: $\sqrt{\Omega}$; $z_b$: $\Omega$ | $\mathbf{Z}_{\mathrm{ref}}$ |
| $\tilde{\mathbf{S}}$ ([§10.4](generalised_matrices.md#104-alternative-scattering-matrices)) | matched | $\mathbf{a}$, $a_b$ | $\mathbf{b}$, $b_b$ | 1 | $\mathbf{Z}_{\mathrm{ref}}$, $R_b$ |

!!! note "What the code implements"
    The solve assembles `z_tilde` ($\tilde{\mathbf{Z}}$) and converts it to `s_csc`
    ($\tilde{\mathbf{S}}_{\mathrm{CSC}}$, [§11.5](#115-impedance-and-the-csc-beam-matrix)) with the
    reference impedances of the port modes; both are saved with the results. `s_tilde`
    ($\tilde{\mathbf{S}}$, [§11.6](#116-the-csc-beam-matrix-and-the-generalised-scattering-matrix))
    and `y_tilde` ($\tilde{\mathbf{Y}}$, [§11.2](#112-impedance-and-admittance)) are converted from
    them when they are read. `s_tilde` uses $R_b = \eta_0 = 376.73\ \Omega$, or the `beam_zref` set
    on the result. A joined model joins $\tilde{\mathbf{S}}_{\mathrm{CSC}}$
    ([§10.6](generalised_matrices.md#106-concatenation-of-segments)) and obtains its $\tilde{\mathbf{Z}}$ by
    [§11.5](#115-impedance-and-the-csc-beam-matrix). A voltage path without current
    (`proj.add_beam_path`) adds a row to $\tilde{\mathbf{Z}}$ and $\tilde{\mathbf{S}}_{\mathrm{CSC}}$;
    $\tilde{\mathbf{S}}$ and $\tilde{\mathbf{Y}}$ are square and hold the port modes and the beams
    only. The conversions of §11.2, §11.3, §11.5 and §11.6 are functions of
    `cavsim3d.solvers.beam`, both ways.

## 11.1 Variables

With $P$ port modes, the port side has $\mathbf{V}$, $\mathbf{I}$, $\mathbf{a}$ and $\mathbf{b}$, and
the diagonal reference impedance $\mathbf{Z}_{\mathrm{ref}}$. The beam side has its voltage $v$,
oriented like the port voltages ([§10.1](generalised_matrices.md#101-the-beam-as-a-port)), the
current $i$, and the waves $a_b$ and $b_b$ with the reference impedance $R_b$. With several beams
these are vectors, and $z_{oc}$, $z_b$ and $z_{sc}$ are matrices. The reference impedances form the
diagonal matrix

$$
\tilde{\mathbf{R}} = \begin{bmatrix}\mathbf{Z}_{\mathrm{ref}} & \mathbf{0}\\ \mathbf{0} & R_b\mathbb{1}\end{bmatrix} .
$$

With $\tilde{\mathbf{a}} = [\mathbf{a}; a_b]$ and $\tilde{\mathbf{b}} = [\mathbf{b}; b_b]$, every port,
the beam included, has

$$
\begin{bmatrix}\mathbf{V}\\ v\end{bmatrix} = \tilde{\mathbf{R}}^{1/2}(\tilde{\mathbf{a}} + \tilde{\mathbf{b}}), \qquad
\begin{bmatrix}\mathbf{I}\\ i\end{bmatrix} = \tilde{\mathbf{R}}^{-1/2}(\tilde{\mathbf{a}} - \tilde{\mathbf{b}}) .
$$

The normalised impedance and admittance matrices are

$$
\mathbf{z} = \tilde{\mathbf{R}}^{-1/2}\,\tilde{\mathbf{Z}}\,\tilde{\mathbf{R}}^{-1/2}, \qquad
\mathbf{y} = \tilde{\mathbf{R}}^{1/2}\,\tilde{\mathbf{Y}}\,\tilde{\mathbf{R}}^{1/2} = \mathbf{z}^{-1} .
$$

The square roots are taken on the principal branch. Any branch works, provided the same one is used
in both directions. Below cut-off $\mathbf{Z}_{\mathrm{ref}}$ is imaginary, as in
[§5.3](s_parameters.md#53-z-to-s-conversion).

## 11.2 Impedance and Admittance

From $[\mathbf{V}; v] = \tilde{\mathbf{Z}}\,[\mathbf{I}; i]$ and
$[\mathbf{I}; i] = \tilde{\mathbf{Y}}\,[\mathbf{V}; v]$,

$$
\tilde{\mathbf{Y}} = \tilde{\mathbf{Z}}^{-1}, \qquad
\tilde{\mathbf{Z}} = \tilde{\mathbf{Y}}^{-1} .
$$

Neither direction needs a reference impedance. $\tilde{\mathbf{Y}}$ does not exist where
$\tilde{\mathbf{Z}}$ is singular, and the code returns NaN there.

The rigid-beam quantities of [§10.3](generalised_matrices.md#103-alternative-admittance-matrices) follow from the first
relation of [§10.2](generalised_matrices.md#102-impedance-matrix) with
$\mathbf{V}$ given: $\mathbf{I} = \mathbf{Z}^{-1}(\mathbf{V} - \mathbf{k}_Z\, i)$, so

$$
\mathbf{Y} = \mathbf{Z}^{-1}, \qquad
\mathbf{k}_Y = -\mathbf{Z}^{-1}\mathbf{k}_Z, \qquad
\mathbf{h}_Y = \mathbf{h}_Z\,\mathbf{Z}^{-1}, \qquad
z_{sc} = z_{oc} - \mathbf{h}_Z\,\mathbf{Z}^{-1}\mathbf{k}_Z ,
$$

with $z_{sc}$ the Schur complement of $\mathbf{Z}$ in $\tilde{\mathbf{Z}}$. With the beam row
$v = \mathbf{h}_Y\mathbf{V} + z_{sc}\, i$ solved for the current,
$i = z_{sc}^{-1}(v - \mathbf{h}_Y\mathbf{V})$, the blocks of $\tilde{\mathbf{Y}}$ are

$$
\begin{aligned}
\tilde{\mathbf{Y}} &= \begin{bmatrix}\mathbf{Y} - \mathbf{k}_Y\,z_{sc}^{-1}\,\mathbf{h}_Y & \mathbf{k}_Y\,z_{sc}^{-1}\\
-z_{sc}^{-1}\,\mathbf{h}_Y & z_{sc}^{-1}\end{bmatrix} \\
&= \begin{bmatrix}
\mathbf{Z}^{-1} + \mathbf{Z}^{-1}\mathbf{k}_Z\, z_{sc}^{-1}\,\mathbf{h}_Z\mathbf{Z}^{-1} & -\mathbf{Z}^{-1}\mathbf{k}_Z\, z_{sc}^{-1}\\
-z_{sc}^{-1}\,\mathbf{h}_Z\mathbf{Z}^{-1} & z_{sc}^{-1}
\end{bmatrix} .
\end{aligned}
$$

## 11.3 Impedance and Scattering

Inserted into $[\mathbf{V}; v] = \tilde{\mathbf{Z}}\,[\mathbf{I}; i]$, the waves give
$\tilde{\mathbf{a}} + \tilde{\mathbf{b}} = \mathbf{z}(\tilde{\mathbf{a}} - \tilde{\mathbf{b}})$, so
$(\mathbf{z} + \mathbb{1})\,\tilde{\mathbf{b}} = (\mathbf{z} - \mathbb{1})\,\tilde{\mathbf{a}}$ and

$$
\begin{aligned}
\tilde{\mathbf{S}} &= (\mathbf{z} - \mathbb{1})(\mathbf{z} + \mathbb{1})^{-1}
= \tilde{\mathbf{R}}^{-1/2}(\tilde{\mathbf{Z}} - \tilde{\mathbf{R}})(\tilde{\mathbf{Z}} + \tilde{\mathbf{R}})^{-1}\tilde{\mathbf{R}}^{1/2} \\
&= \mathbb{1} - 2\,\tilde{\mathbf{R}}^{1/2}(\tilde{\mathbf{Z}} + \tilde{\mathbf{R}})^{-1}\tilde{\mathbf{R}}^{1/2} ,
\end{aligned}
$$

since $\mathbf{z} - \mathbb{1}$ and $(\mathbf{z} + \mathbb{1})^{-1}$ commute. In the other direction,

$$
\tilde{\mathbf{Z}} = \tilde{\mathbf{R}}^{1/2}(\mathbb{1} + \tilde{\mathbf{S}})(\mathbb{1} - \tilde{\mathbf{S}})^{-1}\tilde{\mathbf{R}}^{1/2} .
$$

These are the conversions of [§5.3](s_parameters.md#53-z-to-s-conversion) and
[§5.4](s_parameters.md#54-the-impedance-matrix-recovery), with the beam as one more port.

The orientation of the beam matters here. For a beam alone, the beam block of
$\tilde{\mathbf{Z}} + \tilde{\mathbf{R}}$ is $R_b + Z_\parallel$, with $Z_\parallel = z_{oc}$ the
longitudinal impedance with open ports, and it does not vanish while $\mathrm{Re}\,Z_\parallel \ge 0$.
With the opposite sign of $v$ it would be $R_b - Z_\parallel$, which is singular wherever the beam
impedance reaches $R_b$.

## 11.4 Admittance and Scattering

With $\mathbf{y} = \mathbf{z}^{-1}$ in [§11.3](#113-impedance-and-scattering),

$$
\tilde{\mathbf{S}} = (\mathbb{1} - \mathbf{y})(\mathbb{1} + \mathbf{y})^{-1}, \qquad
\tilde{\mathbf{Y}} = \tilde{\mathbf{R}}^{-1/2}(\mathbb{1} - \tilde{\mathbf{S}})(\mathbb{1} + \tilde{\mathbf{S}})^{-1}\tilde{\mathbf{R}}^{-1/2} .
$$

## 11.5 Impedance and the CSC-BEAM Matrix

$\tilde{\mathbf{S}}_{\mathrm{CSC}}$ changes the variables of the port modes only. They get waves, and the
beam keeps its current and its voltage, so $R_b$ does not enter. With
$\mathbf{V} = \mathbf{Z}_{\mathrm{ref}}^{1/2}(\mathbf{a} + \mathbf{b})$ and
$\mathbf{I} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbf{a} - \mathbf{b})$ in the first relation of
[§10.2](generalised_matrices.md#102-impedance-matrix),

$$
\begin{aligned}
\mathbf{b} &= \mathbf{S}\,\mathbf{a} + \mathbf{k}\, i, \\
\mathbf{S} &= \mathbf{Z}_{\mathrm{ref}}^{1/2}(\mathbf{Z} + \mathbf{Z}_{\mathrm{ref}})^{-1}(\mathbf{Z} - \mathbf{Z}_{\mathrm{ref}})\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}, \\
\mathbf{k} &= \mathbf{Z}_{\mathrm{ref}}^{1/2}(\mathbf{Z} + \mathbf{Z}_{\mathrm{ref}})^{-1}\mathbf{k}_Z .
\end{aligned}
$$

$\mathbf{S}$ is the matrix of [§5.3](s_parameters.md#53-z-to-s-conversion): both forms equal
$\mathbb{1} - 2\,\mathbf{Z}_{\mathrm{ref}}^{1/2}(\mathbf{Z} + \mathbf{Z}_{\mathrm{ref}})^{-1}\mathbf{Z}_{\mathrm{ref}}^{1/2}$.
In the second relation,
$\mathbf{I} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}\bigl[(\mathbb{1} - \mathbf{S})\,\mathbf{a} - \mathbf{k}\, i\bigr]$ and
$\mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbb{1} - \mathbf{S}) = 2\,(\mathbf{Z} + \mathbf{Z}_{\mathrm{ref}})^{-1}\mathbf{Z}_{\mathrm{ref}}^{1/2}$,
hence

$$
\begin{aligned}
v &= \mathbf{h}\,\mathbf{a} + z_b\, i, \\
\mathbf{h} &= 2\,\mathbf{h}_Z\,(\mathbf{Z} + \mathbf{Z}_{\mathrm{ref}})^{-1}\mathbf{Z}_{\mathrm{ref}}^{1/2}, \\
z_b &= z_{oc} - \mathbf{h}_Z\,(\mathbf{Z} + \mathbf{Z}_{\mathrm{ref}})^{-1}\mathbf{k}_Z .
\end{aligned}
$$

In the other direction, $\mathbf{Z}$ follows from $\mathbf{S}$ as in
[§5.4](s_parameters.md#54-the-impedance-matrix-recovery), and with
$\mathbf{Z}_+ = \mathbf{Z} + \mathbf{Z}_{\mathrm{ref}}$,

$$
\mathbf{k}_Z = \mathbf{Z}_+\mathbf{Z}_{\mathrm{ref}}^{-1/2}\,\mathbf{k}, \qquad
\mathbf{h}_Z = \tfrac12\,\mathbf{h}\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{Z}_+, \qquad
z_{oc} = z_b + \tfrac12\,\mathbf{h}\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{Z}_+\mathbf{Z}_{\mathrm{ref}}^{-1/2}\,\mathbf{k} .
$$

## 11.6 The CSC-BEAM Matrix and the Generalised Scattering Matrix

$\tilde{\mathbf{S}}_{\mathrm{CSC}}$ and $\tilde{\mathbf{S}}$ share the waves of the port modes. Only the
beam changes, from $(i, v)$ to $(a_b, b_b)$, so no reference impedance of a port mode enters. With
$i = R_b^{-1/2}(a_b - b_b)$ and $v = R_b^{1/2}(a_b + b_b)$, the beam row
$v = \mathbf{h}\,\mathbf{a} + z_b\, i$ is solved for $b_b$ and inserted into
$\mathbf{b} = \mathbf{S}\,\mathbf{a} + \mathbf{k}\, i$. With $\mathbf{Q} = (R_b\mathbb{1} + z_b)^{-1}$,

$$
\tilde{\mathbf{S}} = \begin{bmatrix}
\mathbf{S} - \mathbf{k}\,\mathbf{Q}\,\mathbf{h} & 2R_b^{1/2}\,\mathbf{k}\,\mathbf{Q}\\
R_b^{1/2}\,\mathbf{Q}\,\mathbf{h} & \mathbf{Q}\,(z_b - R_b\mathbb{1})
\end{bmatrix} .
$$

In the other direction, with the blocks of [§10.4](generalised_matrices.md#104-alternative-scattering-matrices) and
$\mathbf{W} = (\mathbb{1} - \tilde{s}_{bb})^{-1}$,

$$
\begin{aligned}
\mathbf{S} &= \tilde{\mathbf{S}}_{pp} + \tilde{\mathbf{s}}_{pb}\,\mathbf{W}\,\tilde{\mathbf{s}}_{bp}, &
\mathbf{k} &= R_b^{1/2}\,\tilde{\mathbf{s}}_{pb}\,\mathbf{W}, \\
\mathbf{h} &= 2R_b^{1/2}\,\mathbf{W}\,\tilde{\mathbf{s}}_{bp}, &
z_b &= R_b\,\mathbf{W}(\mathbb{1} + \tilde{s}_{bb}) .
\end{aligned}
$$

$\mathbf{Q}$ exists wherever $R_b\mathbb{1} + Z_\parallel$ is invertible, with $Z_\parallel = z_b$;
for a single beam, whenever $\mathrm{Re}\,Z_\parallel \ge 0$. The port blocks of the two matrices
differ by $\mathbf{k}\,\mathbf{Q}\,\mathbf{h}$: the coupling of the port modes through the beam port
terminated in $R_b$ ([§10.4](generalised_matrices.md#104-alternative-scattering-matrices)). For a single beam the beam
entry is $\tilde{s}_{bb} = (z_b - R_b)/(z_b + R_b) = (Z_\parallel - R_b)/(Z_\parallel + R_b)$.

## 11.7 Summary

In the normalised matrices of [§11.1](#111-variables), with
$\tilde{\mathbf{Z}} = \tilde{\mathbf{R}}^{1/2}\mathbf{z}\,\tilde{\mathbf{R}}^{1/2}$ and
$\tilde{\mathbf{Y}} = \tilde{\mathbf{R}}^{-1/2}\mathbf{y}\,\tilde{\mathbf{R}}^{-1/2}$:

| From | To $\tilde{\mathbf{Z}}$ | To $\tilde{\mathbf{Y}}$ | To $\tilde{\mathbf{S}}$ | To $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ |
|------|------|------|------|------|
| $\tilde{\mathbf{Z}}$ | | $\tilde{\mathbf{Z}}^{-1}$ | $(\mathbf{z} - \mathbb{1})(\mathbf{z} + \mathbb{1})^{-1}$ | [§11.5](#115-impedance-and-the-csc-beam-matrix) |
| $\tilde{\mathbf{Y}}$ | $\tilde{\mathbf{Y}}^{-1}$ | | $(\mathbb{1} - \mathbf{y})(\mathbb{1} + \mathbf{y})^{-1}$ | through $\tilde{\mathbf{Z}}$ |
| $\tilde{\mathbf{S}}$ | $\mathbf{z} = (\mathbb{1} + \tilde{\mathbf{S}})(\mathbb{1} - \tilde{\mathbf{S}})^{-1}$ | $\mathbf{y} = (\mathbb{1} - \tilde{\mathbf{S}})(\mathbb{1} + \tilde{\mathbf{S}})^{-1}$ | | [§11.6](#116-the-csc-beam-matrix-and-the-generalised-scattering-matrix) |
| $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ | [§11.5](#115-impedance-and-the-csc-beam-matrix) | through $\tilde{\mathbf{Z}}$ | [§11.6](#116-the-csc-beam-matrix-and-the-generalised-scattering-matrix) | |

## Symbols

| Symbol | Meaning |
|--------|---------|
| $P$ | number of port modes |
| $\tilde{\mathbf{R}}$ | reference impedances: $\mathbf{Z}_{\mathrm{ref}}$ for the port modes, $R_b$ for the beams |
| $\tilde{\mathbf{a}}$, $\tilde{\mathbf{b}}$ | entering and leaving waves of every port, the beams included |
| $\mathbf{z}$, $\mathbf{y}$ | normalised impedance and admittance matrices |
| $\mathbf{Z}_+$ | $\mathbf{Z} + \mathbf{Z}_{\mathrm{ref}}$ |
| $\mathbf{Q}$, $\mathbf{W}$ | $(R_b\mathbb{1} + z_b)^{-1}$ and $(\mathbb{1} - \tilde{s}_{bb})^{-1}$ |

The other symbols are those of [§9](beam.md#symbols) and [§10](generalised_matrices.md#symbols).

---

**Next:** [12. Model order reduction with the beam](beam_reduction.md)
