# 10. Generalised Matrices

With the beam, the structure is a linear multiport. Every port mode is a port with a modal voltage
and current ([§4](z_parameters.md)), and the beam of [§9](beam.md) is one more, with its current $i$
and its voltage $v$. As for the port modes alone, the port condition fixes one quantity of each
pair, or a combination of the two, and the solution gives the other:

| Formulation | Given | Computed | A port mode that is not driven | Matrix | Units |
|-------------|-------|----------|--------------------------------|--------|-------|
| Impedance ([§10.2](#102-impedance-matrix)), the default | $\mathbf{I}$, $i$ | $\mathbf{V}$, $v$ | open, $I_m = 0$ | $\tilde{\mathbf{Z}}$ | $\Omega$ |
| Admittance, rigid beam ([§10.3](#103-alternative-admittance-matrices)) | $\mathbf{V}$, $i$ | $\mathbf{I}$, $v$ | short-circuited, $V_m = 0$ | $\mathbf{Y}$, $\mathbf{k}_Y$, $\mathbf{h}_Y$, $z_{sc}$ | mixed |
| Admittance ([§10.3](#103-alternative-admittance-matrices)) | $\mathbf{V}$, $v$ | $\mathbf{I}$, $i$ | short-circuited, $V_m = 0$ | $\tilde{\mathbf{Y}}$ | S |
| Scattering, rigid beam ([§10.4](#104-alternative-scattering-matrices)) | $\mathbf{a}$, $i$ | $\mathbf{b}$, $v$ | matched, $a_m = 0$ | $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ | mixed |
| Scattering ([§10.4](#104-alternative-scattering-matrices)) | $\mathbf{a}$, $a_b$ | $\mathbf{b}$, $b_b$ | matched, $a_m = 0$ | $\tilde{\mathbf{S}}$ | 1 |

In the impedance formulation, and in the two marked *rigid beam*, the beam current is given: the
beam is a source whose current does not depend on the voltage it sees. $\tilde{\mathbf{S}}_{\mathrm{CSC}}$
is the matrix of the CSC-BEAM method of Flisgen et al.[^csc], through which segments are joined
([§10.6](#106-concatenation-of-segments)); equation numbers in parentheses, such as (eq. 1), refer to
that paper. In $\tilde{\mathbf{Y}}$ and $\tilde{\mathbf{S}}$ the beam is a port like the port
modes, with its voltage or an incoming wave given, and every entry has the same unit.

!!! note "What the code implements"
    The full-order solve assembles $\tilde{\mathbf{Z}}$ ([§10.2](#102-impedance-matrix)) and
    converts it to the other matrices ([§10.5](#105-comparison), [§11](beam_conversions.md)).
    Full-order parts are joined as in [§10.6](#106-concatenation-of-segments). Glued parts share
    one beam phase, so $\mathbf{d} = (1, 1)$. Repeated or imported parts are solved in their own
    frames: the copy whose frame sits at $z_i$ in the frame of the first part enters with
    $d_i = e^{-jk_b z_i}$. Reduced models are joined in the same way ([§12](beam_reduction.md)).

## 10.1 The Beam as a Port

Each formulation below follows its counterpart for the port modes alone in
[§4.2–4.4](z_parameters.md). The beam changes three things: the port quantities describe the field
beyond the beam's own field, the beam is one more port, and its load enters the weak form next to
the port term.

### Port voltages and currents with the beam

On a port face the beam crosses, the modal voltages and currents describe the field beyond the
beam's own field in the pipe:

$$
V_m = \int_{\Gamma_p}\bigl(\mathbf{E} - \mathbf{E}^{inc}\bigr)\cdot\mathbf{e}_m\,\mathrm{d}S, \qquad
\mathbf{n}\times\bigl(\mathbf{H} - \mathbf{H}^{inc}\bigr) = \sum_m I_m\,\mathbf{e}_m ;
$$

on the other port faces $\mathbf{E}^{inc} = \mathbf{H}^{inc} = 0$, as in [§4](z_parameters.md). The
part of the beam's own fields that the port modes see is, per unit beam current,

$$
r_m = \frac{1}{i}\int_{\Gamma_p}\bigl(\mathbf{E}^{inc} - \mathbf{E}^{free}\bigr)\cdot\mathbf{e}_m\,\mathrm{d}S ,
$$

so that $\mathbf{V} = \mathbf{B}^T\mathbf{e} - \mathbf{r}\,i$ for a field whose part
$\mathbf{E}_s = \mathbf{E} - \mathbf{E}^{free}$ has the coefficients $\mathbf{e}$. On a face filled with
the reference medium, $\mathbf{E}^{inc}_t - \mathbf{E}^{free}_t = \mathbf{E}^{reg}_t$
([§9.5](beam.md#95-the-beams-field-in-a-port)) is smooth, and $\mathbf{r}\,i = \mathbf{B}^T\hat{\mathbf{e}}^{reg}$,
with $\hat{\mathbf{e}}^{reg}$ the coefficients of $\mathbf{E}^{reg}_t$ on the face. The beam voltage
is $v = \mathbf{c}(\omega)^T\mathbf{e}$ ([§9.3](beam.md#93-beam-voltage-and-beam-impedance)).

### The beam voltage and current

A port mode takes in the power $\tfrac12\mathrm{Re}(V_m I_m^*)$
([§5.1](s_parameters.md#51-characteristic-wave-impedance)). The beam gives the structure the power
$-\tfrac12\mathrm{Re}\int_\Omega\mathbf{E}\cdot\mathbf{J}^*\,\mathrm{d}\Omega = \tfrac12\mathrm{Re}(v\,i^*)$
([§9.3](beam.md#93-beam-voltage-and-beam-impedance)): with the minus sign of its definition, the beam
voltage is oriented like the port voltages, and the beam is a port with the current $i$ and the
voltage $v$. For a beam alone, $v/i$ is the longitudinal impedance $Z_\parallel$. All the matrices
below are written with $v$. The CSC-BEAM paper uses the voltage of (eq. 5), which is $-v$, so the
beam row of its $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ is the negative of the one here. With several
beams, $i$ and $v$ hold one entry per beam, and the beam entries below become blocks.

### The weak form on the port faces

Before any port data are inserted, the scattered field of
[§9.6](beam.md#96-scattered-field-formulation) satisfies

$$
\begin{aligned}
&\int_\Omega \frac{1}{\mu}(\nabla\times\mathbf{E}_s)\cdot(\nabla\times\mathbf{v})\,\mathrm{d}\Omega
- \omega^2\int_\Omega\varepsilon_c\,\mathbf{E}_s\cdot\mathbf{v}\,\mathrm{d}\Omega \\
&\qquad - j\omega\sum_p\oint_{\Gamma_p}(\mathbf{n}\times\mathbf{H}_s)\cdot\mathbf{v}\,\mathrm{d}S
= \ell_c(\mathbf{v}) ,
\end{aligned}
$$

with $\mathbf{n}\times\mathbf{E}_s = -\mathbf{n}\times\mathbf{E}^{free}$ on the PEC walls and $\ell_c$
the contrast load of the materials that differ from the reference medium (zero where there are none).
On a port face, the tangential magnetic field splits into the modal part and the beam's own part:

$$
\begin{aligned}
\mathbf{n}\times\mathbf{H}_s
&= \mathbf{n}\times(\mathbf{H} - \mathbf{H}^{inc}) + \mathbf{n}\times(\mathbf{H}^{inc} - \mathbf{H}^{free}) \\
&= \sum_m I_m\,\mathbf{e}_m + \mathbf{n}\times(\mathbf{H}^{inc} - \mathbf{H}^{free}) .
\end{aligned}
$$

With $\mathbf{v} = \mathbf{N}_j$ and $\oint\mathbf{e}_m\cdot\mathbf{N}_j\,\mathrm{d}S = b_{j,m}$
([§2](variational.md)), the boundary term is therefore

$$
\begin{aligned}
-j\omega\oint_{\Gamma}(\mathbf{n}\times\mathbf{H}_s)\cdot\mathbf{N}_j\,\mathrm{d}S
&= -j\omega\sum_m b_{j,m}\, I_m \\
&\quad - j\omega\oint_{\Gamma}\mathbf{n}\times(\mathbf{H}^{inc} - \mathbf{H}^{free})\cdot\mathbf{N}_j\,\mathrm{d}S .
\end{aligned}
$$

The second term is the beam's data of [§9.6](beam.md#96-scattered-field-formulation), the same in
every formulation. With $\ell_c$ and the wall lift, it makes up the beam's load
$\hat{\mathbf{f}}(\omega)\, i$ of [§9.7](beam.md#97-the-beam-column). The first term is the port
term of [§4.1](z_parameters.md#41-modal-voltage-and-current), and each formulation substitutes its
own port condition for $I_m$. Every system below is therefore the system of §4 with two changes: the
beam's load $\hat{\mathbf{f}}\, i$, and the port voltages $\mathbf{V} = \mathbf{B}^T\mathbf{e} - \mathbf{r}\,i$
in place of $\mathbf{B}^T\mathbf{x}$. The systems are written for the free coefficients of
$\mathbf{E}_s$, with $\mathbf{A}(\omega) = \mathbf{K} + j\omega\,\mathbf{C} - \omega^2(\mathbf{M} - j\mathbf{D})$;
the wall lift's share is in the load and in the outputs
([§12.1](beam_reduction.md#121-the-full-order-beam-column)).

## 10.2 Impedance Matrix

**Port condition.** As in [§4.2](z_parameters.md#42-impedance-matrix): the currents $\mathbf{I}$ are
given, $\mathbf{n}\times(\mathbf{H} - \mathbf{H}^{inc}) = \sum_m I_m\,\mathbf{e}_m$, and a port mode
that is not driven is open. The beam current $i$ is given as well; it is the source.

**Substitution.** Both parts of the boundary term are known and move to the right-hand side:

$$
\mathbf{A}(\omega)\,\mathbf{e} = j\omega\,\mathbf{B}\,\mathbf{I} + \hat{\mathbf{f}}(\omega)\, i .
$$

For $\mathbf{I} = 0$ this is the beam column $\mathbf{e}_s$ of
[§9.7](beam.md#97-the-beam-column); for $i = 0$ it is the port excitation of
[§4.2](z_parameters.md#42-impedance-matrix), $\mathbf{e} = j\mathbf{X}\mathbf{I}$ with
$\mathbf{X} = \omega\mathbf{A}^{-1}\mathbf{B}$.

**Outputs.** The modal voltages and the beam voltage are linear in $\mathbf{I}$ and $i$:

$$
\begin{aligned}
\mathbf{V} &= \mathbf{B}^T\mathbf{e} - \mathbf{r}\,i = \mathbf{Z}\,\mathbf{I} + \mathbf{k}_Z\, i, \\
v &= \mathbf{c}(\omega)^T\mathbf{e} = \mathbf{h}_Z\,\mathbf{I} + z_{oc}\, i ,
\end{aligned}
$$

with

$$
\begin{aligned}
\mathbf{Z} &= j\,\mathbf{B}^T\mathbf{X}, &
\mathbf{k}_Z &= \frac{1}{i}\,\mathbf{B}^T\mathbf{e}_s - \mathbf{r}, \\
\mathbf{h}_Z &= j\,\mathbf{c}(\omega)^T\mathbf{X}, &
z_{oc} &= \frac{1}{i}\,\mathbf{c}(\omega)^T\mathbf{e}_s .
\end{aligned}
$$

$\mathbf{h}_Z$ is the beam voltage of the port excitations, $\mathbf{k}_Z$ the port voltages of the
beam column, and $z_{oc}$ its beam impedance ([§9.7](beam.md#97-the-beam-column)), all with every
port mode open.

**Matrix.**

$$
\begin{bmatrix}\mathbf{V}\\ v\end{bmatrix} = \tilde{\mathbf{Z}}\begin{bmatrix}\mathbf{I}\\ i\end{bmatrix},
\qquad
\tilde{\mathbf{Z}} = \begin{bmatrix}\mathbf{Z} & \mathbf{k}_Z\\ \mathbf{h}_Z & z_{oc}\end{bmatrix} .
$$

Every entry is a voltage per current, in ohms. Without losses, $\tilde{\mathbf{Z}}$ has its poles
at the resonances of the structure with every port face a magnetic wall ([§8](resonances.md)),
where $\mathbf{A}$ is singular. Without a beam, $i = 0$, and the port block is the $\mathbf{Z}$ of
[§4.2](z_parameters.md#42-impedance-matrix): a beam adds a row and a column and leaves $\mathbf{Z}$
unchanged.

## 10.3 Alternative: Admittance Matrices

**Port condition.** As in [§4.3](z_parameters.md#43-alternative-admittance-matrix): the modal
voltages are given,

$$
\int_{\Gamma_p}(\mathbf{E} - \mathbf{E}^{inc})\cdot\mathbf{e}_m\,\mathrm{d}S = V_m
$$

for every carried mode, and the currents are unknown. A carried mode that is not driven is
short-circuited, and a mode that is not carried still sees a magnetic wall.

### Rigid beam

**Substitution.** The currents stay on the left as unknowns, and each voltage adds one row. With the
beam current given, as in [§10.2](#102-impedance-matrix), the load $\hat{\mathbf{f}}\, i$ stays on the
right, and the beam's own field in the pipe adds $\mathbf{r}\,i$ to the voltages:

$$
\begin{bmatrix}\mathbf{A} & -j\omega\,\mathbf{B}\\ \mathbf{B}^T & \mathbf{0}\end{bmatrix}
\begin{bmatrix}\mathbf{e}\\ \mathbf{I}\end{bmatrix}
= \begin{bmatrix}\hat{\mathbf{f}}\, i\\ \mathbf{V} + \mathbf{r}\,i\end{bmatrix} .
$$

The port currents are the Lagrange multipliers of the voltage constraints.

**Outputs.** The port currents and the beam voltage $v = \mathbf{c}(\omega)^T\mathbf{e}$ give the
short-circuit counterpart of $\tilde{\mathbf{S}}_{\mathrm{CSC}}$, in mixed units:

$$
\mathbf{I} = \mathbf{Y}\,\mathbf{V} + \mathbf{k}_Y\, i, \qquad
v = \mathbf{h}_Y\,\mathbf{V} + z_{sc}\, i ,
$$

with $\mathbf{Y}$ in siemens, $\mathbf{k}_Y$ (a port current per beam current) and $\mathbf{h}_Y$ (a
beam voltage per port voltage) dimensionless, and $z_{sc}$, the beam impedance with every carried
port mode short-circuited, in ohms. Its port block is the $\mathbf{Y} = \mathbf{Z}^{-1}$ of
[§4.3](z_parameters.md#43-alternative-admittance-matrix), because $i = 0$ means no beam.

### Beam voltage given: $\tilde{\mathbf{Y}}$

**Boundary condition for the beam.** The beam voltage is given too: $\mathbf{c}(\omega)^T\mathbf{e} = v$.
Its current is the unknown that produces this voltage.

**Substitution.** The load $\hat{\mathbf{f}}\, i$ moves to the left with the currents, and the beam
voltage adds one more row:

$$
\begin{bmatrix}\mathbf{A} & -j\omega\,\mathbf{B} & -\hat{\mathbf{f}}\\
\mathbf{B}^T & \mathbf{0} & -\mathbf{r}\\
\mathbf{c}(\omega)^T & \mathbf{0} & 0\end{bmatrix}
\begin{bmatrix}\mathbf{e}\\ \mathbf{I}\\ i\end{bmatrix}
= \begin{bmatrix}\mathbf{0}\\ \mathbf{V}\\ v\end{bmatrix} .
$$

The port currents and the beam current are the Lagrange multipliers of the voltage constraints.

**Outputs.** They are read off directly:

$$
\begin{bmatrix}\mathbf{I}\\ i\end{bmatrix} = \tilde{\mathbf{Y}}\begin{bmatrix}\mathbf{V}\\ v\end{bmatrix},
\qquad
\tilde{\mathbf{Y}} = \begin{bmatrix}\tilde{\mathbf{Y}}_{pp} & \tilde{\mathbf{y}}_{pb}\\
\tilde{\mathbf{y}}_{bp} & \tilde{y}_{bb}\end{bmatrix} ,
$$

every entry a current per voltage, in siemens.

$v = 0$ short-circuits the beam port as well: the beam carries the current at which its own voltage
vanishes. The port block of $\tilde{\mathbf{Y}}$ is therefore the admittance with the beam port
terminated in this way, and it equals $\mathbf{Y}$ only where the beam does not couple. With
$\mathbf{V} = 0$ the rigid beam has $v = z_{sc}\, i$, so the beam entry is
$\tilde{y}_{bb} = i/v = z_{sc}^{-1}$: the beam admittance, the inverse of the longitudinal impedance
$z_{sc}$ of the short-circuited structure. $\tilde{\mathbf{Y}}$ exists only where $z_{sc}$ is
invertible. A structure without beam impedance, such as a uniform pipe at $\beta = 1$,
short-circuits the beam port, and its admittance is infinite.

Eliminating $\mathbf{e}$ from either system gives the conversions of
[§11.2](beam_conversions.md#112-impedance-and-admittance). The direct solve avoids the inverse of
$\mathbf{Z}$ and of $z_{sc}$, at the cost of a larger and indefinite system.

## 10.4 Alternative: Scattering Matrices

**Port condition.** As in [§4.4](z_parameters.md#44-alternative-scattering-matrix): the incoming
waves $\mathbf{a}$ are given and the outgoing waves $\mathbf{b}$ are unknown, with
$\mathbf{V} = \mathbf{Z}_{\mathrm{ref}}^{1/2}(\mathbf{a} + \mathbf{b})$ and
$\mathbf{I} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbf{a} - \mathbf{b})$ for the voltages and currents
of [§10.1](#101-the-beam-as-a-port)[^marks]. The matched port is the Robin condition of §4.4, written
for the field beyond the beam's own field:

$$
\mathbf{n}\times(\mathbf{H} - \mathbf{H}^{inc}) = \sum_m\Bigl(2Z_{\mathrm{ref},m}^{-1/2}\,a_m
- Z_{\mathrm{ref},m}^{-1}\int_{\Gamma_p}(\mathbf{E} - \mathbf{E}^{inc})\cdot\mathbf{e}_m\,\mathrm{d}S\Bigr)\mathbf{e}_m .
$$

A mode that is not carried in $\mathbf{B}$ still sees a magnetic wall.

**Substitution.** With $\mathbf{V} = \mathbf{B}^T\mathbf{e} - \mathbf{r}\,i$ in
$\mathbf{I} = 2\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{a} - \mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{V}$, the
port term $-j\omega\,\mathbf{B}\mathbf{I}$ gives

$$
\mathbf{A}_m(\omega)\,\mathbf{e} = 2j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1/2}\,\mathbf{a}
+ \hat{\mathbf{f}}_m(\omega)\, i,
\qquad
\mathbf{A}_m = \mathbf{A} + j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{B}^T, \qquad
\hat{\mathbf{f}}_m = \hat{\mathbf{f}} + j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{r} .
$$

$\mathbf{A}_m$ is the system matrix of §4.4. Its reference load acts on all of $\mathbf{B}^T\mathbf{e}$,
while the port voltage leaves out the beam's own field in the pipe, $\mathbf{r}\,i$; the term with
$\mathbf{r}$ in $\hat{\mathbf{f}}_m$ takes the load on that part back.

### Rigid beam: $\tilde{\mathbf{S}}_{\mathrm{CSC}}$

With the beam current given, as in [§10.2](#102-impedance-matrix), the outputs are the outgoing waves
$\mathbf{b} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbf{B}^T\mathbf{e} - \mathbf{r}\,i) - \mathbf{a}$ and the
beam voltage $v = \mathbf{c}(\omega)^T\mathbf{e}$. Both are linear in $\mathbf{a}$ and $i$:

$$
\mathbf{b} = \mathbf{S}\,\mathbf{a} + \mathbf{k}\, i, \qquad v = \mathbf{h}\,\mathbf{a} + z_b\, i ,
$$

with

$$
\begin{aligned}
\mathbf{S} &= 2j\omega\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{B}^T\mathbf{A}_m^{-1}\mathbf{B}\,\mathbf{Z}_{\mathrm{ref}}^{-1/2} - \mathbb{1}, &
\mathbf{k} &= \mathbf{Z}_{\mathrm{ref}}^{-1/2}\bigl(\mathbf{B}^T\mathbf{A}_m^{-1}\hat{\mathbf{f}}_m - \mathbf{r}\bigr), \\
\mathbf{h} &= 2j\omega\,\mathbf{c}(\omega)^T\mathbf{A}_m^{-1}\mathbf{B}\,\mathbf{Z}_{\mathrm{ref}}^{-1/2}, &
z_b &= \mathbf{c}(\omega)^T\mathbf{A}_m^{-1}\hat{\mathbf{f}}_m .
\end{aligned}
$$

Together, as in (eq. 1) with the beam row of the opposite sign
([§10.1](#101-the-beam-as-a-port)):

$$
\begin{bmatrix}\mathbf{b}\\ v\end{bmatrix} = \tilde{\mathbf{S}}_{\mathrm{CSC}}\begin{bmatrix}\mathbf{a}\\ i\end{bmatrix},
\qquad
\tilde{\mathbf{S}}_{\mathrm{CSC}} = \begin{bmatrix}\mathbf{S} & \mathbf{k}\\ \mathbf{h} & z_b\end{bmatrix} .
$$

With no incident waves ($\mathbf{a} = 0$) every port mode in $\mathbf{B}$ is terminated in its
reference impedance. Then $\mathbf{b} = \mathbf{k}\,i$ are the waves the beam sends into the ports
and $v = z_b\, i$: $z_b$ is the beam impedance of the matched structure, and $\mathbf{h}$ the beam
voltage of an incoming wave. Modes that the beam does not excite have zero entries in $\mathbf{k}$
and $\mathbf{h}$; for a beam on the axis of a rotationally symmetric structure, only the azimuthally
symmetric modes ($\mathrm{TM}_{0n}$) couple.

The beam keeps its current as input and its voltage as output: the quantities a rigid beam fixes
and measures. $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ therefore mixes units. $\mathbf{S}$ is
dimensionless, $\mathbf{k}$ (a wave per current) and $\mathbf{h}$ (a voltage per wave) are in
$\sqrt{\Omega}$, and $z_b$ is in ohms. Its port block is the $\mathbf{S}$ of
[§4.4](z_parameters.md#44-alternative-scattering-matrix) and [§5](s_parameters.md), because $i = 0$
means no beam.

### Beam waves: $\tilde{\mathbf{S}}$

To make every entry dimensionless, the beam gets waves of its own. They are defined from the beam
voltage and current like those of a port mode, with a real, positive reference impedance $R_b$:

$$
a_b = \tfrac12\,R_b^{-1/2}\bigl(v + R_b\, i\bigr), \qquad
b_b = \tfrac12\,R_b^{-1/2}\bigl(v - R_b\, i\bigr),
$$

so that $\tfrac12\bigl(|a_b|^2 - |b_b|^2\bigr) = \tfrac12\mathrm{Re}(v\,i^*)$ is the power the beam
gives the structure.

The beam has no wave impedance of its own in the sense of a port mode. The code uses
$R_b = \eta_b = 1/(v_b\varepsilon_b)$, which is $\sqrt{\mu_b/\varepsilon_b}$ for
$v_b^2\mu_b\varepsilon_b = 1$ and $376.73\ \Omega$ in vacuum. It is the ratio
$|\mathbf{E}^{free}|/|\mathbf{H}^{free}|$ of the beam's own field
([§9.4](beam.md#94-the-beams-own-field)), the counterpart of the wave impedance to which TE and TM
modes are referred ([§5.2](s_parameters.md#52-reference-impedance-wave-versus-line)). Like the
reference impedances of the port modes, $R_b$ is a convention: it changes $\tilde{\mathbf{S}}$, not
the structure, and $\tilde{\mathbf{Z}}$, $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ and $\tilde{\mathbf{Y}}$
do not depend on it.

**Boundary condition for the beam.** The beam enters the weak form only through its current, in the
load $\hat{\mathbf{f}}_m\, i$. With its incoming wave $a_b$ given, the current follows from that wave
and from the beam's own voltage, as the port current does in the Robin condition:

$$
i = R_b^{-1/2}(a_b - b_b) = 2R_b^{-1/2}\,a_b - R_b^{-1}\,v
= 2R_b^{-1/2}\,a_b - R_b^{-1}\,\mathbf{c}(\omega)^T\mathbf{e} .
$$

**Substitution.** The beam current becomes an unknown of the system, and this relation is one more
row:

$$
\begin{bmatrix}\mathbf{A}_m & -\hat{\mathbf{f}}_m\\ \mathbf{c}(\omega)^T & R_b\end{bmatrix}
\begin{bmatrix}\mathbf{e}\\ i\end{bmatrix}
= \begin{bmatrix}2j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1/2}\,\mathbf{a}\\ 2R_b^{1/2}\,a_b\end{bmatrix} .
$$

**Outputs.** The outgoing waves are
$\mathbf{b} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbf{B}^T\mathbf{e} - \mathbf{r}\,i) - \mathbf{a}$ and
$b_b = R_b^{-1/2}v - a_b = R_b^{-1/2}\,\mathbf{c}(\omega)^T\mathbf{e} - a_b$. Solved for each incoming
wave in turn, they give the columns of

$$
\begin{bmatrix}\mathbf{b}\\ b_b\end{bmatrix} = \tilde{\mathbf{S}}\begin{bmatrix}\mathbf{a}\\ a_b\end{bmatrix},
\qquad
\tilde{\mathbf{S}} = \begin{bmatrix}\tilde{\mathbf{S}}_{pp} & \tilde{\mathbf{s}}_{pb}\\
\tilde{\mathbf{s}}_{bp} & \tilde{s}_{bb}\end{bmatrix} ,
$$

every entry a wave per wave, dimensionless.

The inputs of $\tilde{\mathbf{S}}$ are waves, so $a_b = 0$ does not switch the beam off. It means
$v = -R_b\, i$: a beam port terminated in $R_b$, whose current $i = -v/R_b$ follows the voltage the
beam sees. The port block $\tilde{\mathbf{S}}_{pp}$ is therefore the scattering matrix of the
structure with the beam port terminated in this way. Without a beam the beam port is open
($i = 0$), which gives the $\mathbf{S}$ of [§5](s_parameters.md). $\tilde{\mathbf{S}}_{pp}$ equals
$\mathbf{S}$ only where the beam does not couple to the port modes ($\mathbf{k} = 0$ or
$\mathbf{h} = 0$, [§11.6](beam_conversions.md#116-the-csc-beam-matrix-and-the-generalised-scattering-matrix)).
With $\mathbf{a} = 0$ the field is that of the rigid beam with matched ports, so
$v = z_b\, i = Z_\parallel\, i$, and the beam waves give

$$
\tilde{s}_{bb} = \frac{Z_\parallel - R_b}{Z_\parallel + R_b}, \qquad Z_\parallel = z_b ,
$$

the longitudinal impedance of the matched structure ([§9.3](beam.md#93-beam-voltage-and-beam-impedance))
measured against $R_b$. It is $-1$ for a structure without beam impedance, such as a uniform pipe at
$\beta = 1$, and $0$ for $Z_\parallel = R_b$; $|\tilde{s}_{bb}| \le 1$ whenever
$\mathrm{Re}\,Z_\parallel \ge 0$.

## 10.5 Comparison

With the beam as a port, every input of one kind:

| | Impedance $\tilde{\mathbf{Z}}$ | Admittance $\tilde{\mathbf{Y}}$ | Scattering $\tilde{\mathbf{S}}$ |
|---|---|---|---|
| Given | $\mathbf{I}$, $i$ | $\mathbf{V}$, $v$ | $\mathbf{a}$, $a_b$ |
| System matrix | $\mathbf{A}$ | $\begin{bmatrix}\mathbf{A} & -j\omega\mathbf{B} & -\hat{\mathbf{f}}\\ \mathbf{B}^T & \mathbf{0} & -\mathbf{r}\\ \mathbf{c}^T & \mathbf{0} & 0\end{bmatrix}$ | $\begin{bmatrix}\mathbf{A}_m & -\hat{\mathbf{f}}_m\\ \mathbf{c}^T & R_b\end{bmatrix}$ |
| Unknowns | $\mathbf{e}$ | $\mathbf{e}$, $\mathbf{I}$, $i$ | $\mathbf{e}$, $i$ |
| Right-hand side | $j\omega\,\mathbf{B}\mathbf{I} + \hat{\mathbf{f}}\,i$ | $\mathbf{0}$, $\mathbf{V}$, $v$ | $2j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{a}$, $2R_b^{1/2}a_b$ |
| Outputs | $\mathbf{V} = \mathbf{B}^T\mathbf{e} - \mathbf{r}\,i$, $v = \mathbf{c}^T\mathbf{e}$ | $\mathbf{I}$, $i$ | $\mathbf{b} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbf{B}^T\mathbf{e} - \mathbf{r}\,i) - \mathbf{a}$, $b_b = R_b^{-1/2}\mathbf{c}^T\mathbf{e} - a_b$ |
| Units | $\Omega$ | S | 1 |
| Depends on | none | none | $\mathbf{Z}_{\mathrm{ref}}$, $R_b$ |

With the rigid beam, whose current is given, as in $\tilde{\mathbf{Z}}$:

| | Admittance, rigid beam | Scattering, rigid beam $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ |
|---|---|---|
| Given | $\mathbf{V}$, $i$ | $\mathbf{a}$, $i$ |
| System matrix | $\begin{bmatrix}\mathbf{A} & -j\omega\mathbf{B}\\ \mathbf{B}^T & \mathbf{0}\end{bmatrix}$ | $\mathbf{A}_m$ |
| Unknowns | $\mathbf{e}$, $\mathbf{I}$ | $\mathbf{e}$ |
| Right-hand side | $\hat{\mathbf{f}}\,i$, $\mathbf{V} + \mathbf{r}\,i$ | $2j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1/2}\mathbf{a} + \hat{\mathbf{f}}_m\,i$ |
| Outputs | $\mathbf{I}$, $v = \mathbf{c}^T\mathbf{e}$ | $\mathbf{b} = \mathbf{Z}_{\mathrm{ref}}^{-1/2}(\mathbf{B}^T\mathbf{e} - \mathbf{r}\,i) - \mathbf{a}$, $v = \mathbf{c}^T\mathbf{e}$ |
| Units | mixed | mixed |
| Depends on | none | $\mathbf{Z}_{\mathrm{ref}}$ |

Here $\mathbf{c} = \mathbf{c}(\omega)$, $\mathbf{A}_m = \mathbf{A} + j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{B}^T$
and $\hat{\mathbf{f}}_m = \hat{\mathbf{f}} + j\omega\,\mathbf{B}\mathbf{Z}_{\mathrm{ref}}^{-1}\mathbf{r}$.
Without a beam, the beam rows and columns drop out and every column becomes the corresponding one of
[§4.5](z_parameters.md#45-comparison).

All five describe the same structure, and [§11](beam_conversions.md) converts between them. Both
routes give the same matrices, also after discretisation. The code assembles $\tilde{\mathbf{Z}}$.
Both of its inputs are currents, which the weak form takes as they are: $\mathbf{I}$ in the boundary
term and $i$ in the load. Its system matrix is the $\mathbf{A}$ of the port excitations, so one
factorisation per frequency serves the ports and the beam, and the reduced models
([§12](beam_reduction.md)) work on the same matrices. Going through $\tilde{\mathbf{Z}}$ also keeps
the reference impedances out of the solve: they depend on frequency, and on the convention of
[§5.2](s_parameters.md#52-reference-impedance-wave-versus-line). Segments are joined through
$\tilde{\mathbf{S}}_{\mathrm{CSC}}$ ([§10.6](#106-concatenation-of-segments)).

## 10.6 Concatenation of Segments

Two segments with the matrices $\tilde{\mathbf{S}}_{\mathrm{CSC},1}$ and $\tilde{\mathbf{S}}_{\mathrm{CSC},2}$
are joined at a cut, where port 2 of segment 1 meets port 1 of segment 2 (eq. 11–36). Both faces
carry the same port modes with the same sign convention
([§3.1](ports.md#31-port-eigenvalue-problems), [§7](concatenation.md)). Each segment's beam quantities
refer to its own coordinate, with $z = 0$ at its entrance; segment 2 begins at $z = z_r$. Unlike
[§7](concatenation.md), the segments are joined through their scattering matrices. The join uses
$\tilde{\mathbf{S}}_{\mathrm{CSC}}$: its beam input is the current, which is the same in every segment
up to the phase of its position. The beam waves of $\tilde{\mathbf{S}}$ would mix that current with
each segment's own beam voltage.

Stacked, the two segments are
$\bigl[\mathbf{b}_{\text{blk}};\, \mathbf{v}_{\text{blk}}\bigr] = \tilde{\mathbf{S}}_R\,\bigl[\mathbf{a}_{\text{blk}};\, \mathbf{i}_{\text{blk}}\bigr]$
with $\tilde{\mathbf{S}}_R = \mathrm{diag}(\tilde{\mathbf{S}}_{\mathrm{CSC},1}, \tilde{\mathbf{S}}_{\mathrm{CSC},2})$,
$\mathbf{i}_{\text{blk}} = (i_1, i_2)$ and $\mathbf{v}_{\text{blk}} = (v_1, v_2)$. A permutation
$\mathbf{P}$ orders the entries into the internal port modes (the two faces of the cut), the
external port modes and the two beam entries:

$$
\mathbf{G} = \mathbf{P}\,\tilde{\mathbf{S}}_R\,\mathbf{P}^T =
\begin{bmatrix}\mathbf{G}_{11} & \mathbf{G}_{12}\\ \mathbf{G}_{21} & \mathbf{G}_{22}\end{bmatrix},
\qquad
\begin{bmatrix}\mathbf{b}_{\text{int}}\\ \mathbf{b}_r\end{bmatrix} = \mathbf{G}\begin{bmatrix}\mathbf{a}_{\text{int}}\\ \mathbf{a}_r\end{bmatrix},
$$

with $\mathbf{a}_r = [\mathbf{a}_{\text{ext}};\, i_1;\, i_2]$ and
$\mathbf{b}_r = [\mathbf{b}_{\text{ext}};\, v_1;\, v_2]$. At the cut, the wave leaving one face is the
wave entering the other, mode by mode:

$$
\mathbf{a}_{\text{int}} = \mathbf{F}\,\mathbf{b}_{\text{int}}, \qquad
\mathbf{F} = \begin{bmatrix}\mathbf{0} & \mathbb{1}\\ \mathbb{1} & \mathbf{0}\end{bmatrix} = \mathbf{F}^{-1} .
$$

With $\mathbf{F}\,\mathbf{a}_{\text{int}} = \mathbf{b}_{\text{int}} = \mathbf{G}_{11}\mathbf{a}_{\text{int}} + \mathbf{G}_{12}\mathbf{a}_r$,
the internal waves are eliminated:

$$
\mathbf{a}_{\text{int}} = (\mathbf{F} - \mathbf{G}_{11})^{-1}\mathbf{G}_{12}\,\mathbf{a}_r, \qquad
\mathbf{b}_r = \bigl(\mathbf{G}_{22} + \mathbf{G}_{21}(\mathbf{F} - \mathbf{G}_{11})^{-1}\mathbf{G}_{12}\bigr)\,\mathbf{a}_r .
$$

The beam is one current that reaches segment 2 later (eq. 26). In segment 2's coordinate
$z' = z - z_r$ its current is $i\,e^{-jk_b z_r}e^{-jk_b z'}$, and the voltage $v_2$ measured there is
$e^{jk_b z_r}v_2$ in the global coordinate:

$$
\begin{bmatrix} i_1\\ i_2\end{bmatrix} = \mathbf{d}\; i, \qquad
v = v_1 + e^{j\psi}\,v_2 = \mathbf{d}^H\begin{bmatrix} v_1\\ v_2\end{bmatrix}, \qquad
\mathbf{d} = \begin{bmatrix}1\\ e^{-j\psi}\end{bmatrix}, \qquad
\psi = k_b z_r = \frac{\omega z_r}{v_b} .
$$

With $\mathbf{T} = \mathrm{diag}(\mathbb{1}_{\text{ext}}, \mathbf{d})$,
$\mathbf{a}_r = \mathbf{T}\,[\mathbf{a}_{\text{ext}};\, i]$ and
$[\mathbf{b}_{\text{ext}};\, v] = \mathbf{T}^H\mathbf{b}_r$, so the joined structure has

$$
\boxed{
\tilde{\mathbf{S}}_{\mathrm{CSC}} = \mathbf{T}^H\bigl(\mathbf{G}_{22} + \mathbf{G}_{21}(\mathbf{F} - \mathbf{G}_{11})^{-1}\mathbf{G}_{12}\bigr)\,\mathbf{T}
}
$$

Its $\tilde{\mathbf{Z}}$, $\tilde{\mathbf{S}}$ and $\tilde{\mathbf{Y}}$ follow by the conversions of
[§11](beam_conversions.md). Without port modes at the cut the coupling term is absent and the beam
impedances add, $z_b = z_{b,1} + z_{b,2}$. The modes at the cut carry the interaction between the
segments.

## Symbols

| Symbol | Meaning |
|--------|---------|
| $\mathbf{r}$ | the beam's own fields as the port modes see them, per unit beam current |
| $\ell_c$ | contrast load of the materials that differ from the reference medium |
| $\mathbf{k}_Z$, $\mathbf{h}_Z$, $\tilde{\mathbf{Z}}$ | open-port coupling and generalised impedance matrix (§10.2) |
| $\mathbf{Y}$, $\mathbf{k}_Y$, $\mathbf{h}_Y$, $z_{sc}$ | short-circuit admittance, coupling and beam impedance of the rigid beam |
| $\tilde{\mathbf{Y}}$ | generalised admittance matrix (§10.3) |
| $\mathbf{a}$, $\mathbf{b}$ | waves entering and leaving through the port modes |
| $\mathbf{A}_m$, $\hat{\mathbf{f}}_m$ | system matrix and beam load with matched ports |
| $\mathbf{k}$, $\mathbf{h}$, $z_b$, $\tilde{\mathbf{S}}_{\mathrm{CSC}}$ | matched coupling, beam impedance and CSC-BEAM matrix |
| $a_b$, $b_b$, $R_b$, $\eta_b$ | beam waves, their reference impedance, the wave impedance of the beam's own field |
| $\tilde{\mathbf{S}}$ | generalised scattering matrix (§10.4) |
| $\mathbf{G}$, $\mathbf{F}$, $\mathbf{d}$, $\mathbf{T}$ | permuted block matrix, cut connection, beam delay, beam projection (§10.6) |

The other symbols are those of [§9](beam.md#symbols).

## References

///Footnotes Go Here///

[^marks]: R. B. Marks and D. F. Williams, "A general waveguide circuit theory," *J. Res.
    Natl. Inst. Stand. Technol.* **97**(5), 533–562 (1992).
    [doi:10.6028/jres.097.024](https://doi.org/10.6028/jres.097.024)
[^csc]: T. Flisgen, E. Gjonaj, H.-W. Glock and A. Tsakanian, "Generalization of coupled
    S-parameter calculation to compute beam impedances in particle accelerators," *Phys. Rev.
    Accel. Beams* **23**, 034601 (2020).
    [doi:10.1103/PhysRevAccelBeams.23.034601](https://doi.org/10.1103/PhysRevAccelBeams.23.034601)

---

**Next:** [11. Conversions between the generalised matrices](beam_conversions.md)
