# Simulation reference — 3D studio and digital twin

This document records the equations, assumptions, units, numerical checks and
references behind the **3D studio** tab. The studio is a screening and teaching
tool. It is **not** a validated model of a particular column, sorbent batch or
dry-ice plant, and none of its output is experimental data.

The implementation lives in [`viz3d.py`](../viz3d.py). Run the reproducible
checks with:

```bash
.venv/bin/python scripts/verify_studio.py
```

---

## 1. What the studio contains

| View | Input | Output | Status |
| --- | --- | --- | --- |
| 3D response surface | Two numeric features, all other features fixed at the Predict-tab design | Predicted capacity over the central 90 % of each feature range | Machine-learning interpolation |
| 3D design-space map | Encoded dataset + current design | Three-component PCA projection, coloured by measured capacity | Descriptive statistics |
| Packed-bed breakthrough | Bed geometry, feed, LDF coefficient, regeneration assumptions | Breakthrough curve, loading profile, Ergun and Wen–Yu checks, cycle energy | Screening simulation |
| Regeneration control | Setpoint, heater, heat loss, PID gains, purge | PID vs open-loop temperature, power, loading and purity | Lumped control demonstration |

All four views read the **real** dataset and the **trained** Random Forest. The
current design is the one set in the Predict tab; if no design has been set, the
studio uses the complete dataset row closest to the median measured capacity
and says so on screen.

---

## 2. 3D response surface

For two chosen numeric features \(x\) and \(y\), every other feature is held at
the current design. A regular grid is built over the central 90 % of the
training range of each feature (5th–95th percentile). The forest predicts at
every node:

\[
\hat{q}(x,y) = f_{\text{RF}}(x, y; \mathbf{z}_{\text{fixed}})
\]

The current design is plotted as a diamond, and the highest node on the slice is
reported. The grid is deliberately restricted to the dense part of the data;
the current design is still shown if it lies outside that window so the user can
see the extrapolation distance.

**Limit:** this is not a mechanistic surface. It inherits the forest's
interactions and the dataset's confounding. It is a way to explore a fitted
model, not a substitute for experiments.

---

## 3. 3D design-space map

The dataset is passed through the same preprocessing pipeline used for training
(numeric imputation and scaling, categorical imputation and one-hot encoding).
The encoded matrix is projected onto three principal components:

\[
\mathbf{t}_i = \mathbf{W}_{3}^{\mathsf{T}}\mathbf{x}_i
\]

The explained-variance share of each component is shown on the axes. The
current design is transformed with the same fitted encoder and scaler, then
mapped with the same PCA loadings. The nearest measured designs are listed with
their Euclidean distance in the three-component projection.

**Limit:** PCA distance is a statistical distance in encoded-feature space. It is
not a physical distance, a thermodynamic similarity, or a prediction interval.
Rare categories absent from the training split are encoded as all-zero
indicators by scikit-learn; the pipeline warns about this, and the map still
renders because the encoder handles unknown categories deterministically.

---

## 4. Packed-bed breakthrough model

### 4.1 Geometry and feed

| Symbol | Meaning | Unit |
| --- | --- | --- |
| \(L\) | bed length | m |
| \(d_c\) | bed diameter | m |
| \(d_p\) | particle diameter | m |
| \(\varepsilon\) | bed porosity | – |
| \(\rho_p\) | particle density | kg m⁻³ |
| \(Q\) | volumetric feed flow (dry basis) | m³ s⁻¹ |
| \(y_f\) | feed CO₂ mole fraction | – |
| \(T\) | bed temperature | K |
| \(P\) | bed pressure | Pa |

\[
A = \frac{\pi d_c^2}{4}, \qquad u_s = \frac{Q}{A}
\]

The gas density and feed concentration use the ideal-gas law:

\[
\rho_g = \frac{P M_g}{R T}, \qquad C_f = \frac{y_f P}{R T}
\]

### 4.2 Equilibrium isotherm

The equilibrium capacity \(q_{eq}\) is the Random Forest prediction at the
selected feed concentration and temperature. A Langmuir isotherm is anchored to
that value:

\[
q^*(C) = \frac{q_{max} b C}{1 + b C}
\]

with

\[
q_{max} = 1.25\,q_{eq}, \qquad
b = \frac{1}{C_f\left(q_{max}/q_{eq} - 1\right)}
\]

so that \(q^*(C_f) = q_{eq}\). This is a screening device: it preserves the ML
capacity at the feed point while giving the column model a plausible saturation
shape.

### 4.3 Gas balance and LDF uptake

The isothermal, one-dimensional gas balance is

\[
\varepsilon \frac{\partial C}{\partial t}
+ u_s \frac{\partial C}{\partial z}
+ \rho_b \frac{\partial q}{\partial t} = 0,
\qquad \rho_b = (1-\varepsilon)\rho_p
\]

Uptake follows the linear driving force (LDF) approximation:

\[
\frac{\partial q}{\partial t} = k\left(q^*(C) - q\right)
\]

The code uses first-order upwind advection in \(N\) finite-volume cells with
\(dz = L/N\). The time step is

\[
\Delta t = \min\left(0.8\,\frac{\varepsilon\,dz}{u_s},\ \frac{0.2}{k}\right)
\]

and the run covers twice the stoichiometric time, clipped to 10 min–12 h.

**Mass-conserving update.** A naive explicit update can remove more CO₂ from a
cell than the cell contains. The studio caps the uptake by the CO₂ actually
present:

\[
\Delta q_i \le \frac{C_i\,\varepsilon\,V_{cell}}{m_{s,cell}},
\qquad V_{cell}=A\,dz,
\qquad m_{s,cell}=\rho_b V_{cell}
\]

The gas concentration is then recomputed from the same balance, so the scheme
cannot create capacity from nothing. The app reports the resulting conservation
error explicitly.

### 4.4 Breakthrough and saturation

The outlet history \(C_{out}(t)\) is normalised by \(C_f\). The 5 % breakthrough
time is linearly interpolated between the two steps that bracket
\(C_{out}/C_f = 0.05\); the 95 % saturation time is interpolated the same way.
The bed-average loading at breakthrough is reported as \(q_{bt}\), and

\[
\text{utilisation} = \frac{q_{bt}}{q_{eq}}
\]

is the fraction of equilibrium capacity used at 5 % breakthrough.

### 4.5 Pressure drop — Ergun

\[
\frac{\Delta P}{L} =
150\,\frac{\mu u_s (1-\varepsilon)^2}{\varepsilon^3 d_p^2}
+ 1.75\,\frac{\rho_g u_s^2 (1-\varepsilon)}{\varepsilon^3 d_p}
\]

The app warns when \(\Delta P\) exceeds 10 % of the inlet pressure, because the
constant-pressure assumption then becomes weak.

### 4.6 Minimum fluidisation — Wen–Yu

\[
Ar = \frac{\rho_g(\rho_p-\rho_g)g d_p^3}{\mu^2}
\]

\[
Re_{mf} = \sqrt{33.7^2 + 0.0408\,Ar} - 33.7
\]

\[
u_{mf} = \frac{Re_{mf}\,\mu}{\rho_g d_p}
\]

The app warns when \(u_s/u_{mf} \ge 1\) (the bed would fluidise) and cautions
when the ratio exceeds 0.7. Gas viscosity follows Sutherland's law for a
nitrogen-like gas.

### 4.7 Cycle energy and dry ice

For the CO₂ captured at breakthrough, \(n_{CO_2}=q_{bt}m_s\):

\[
Q_{regen} = \left[m_s c_{p,s}(T_{regen}-T_{ads})
+ n_{CO_2}\Delta H_{ads}\right](1-r_{rec})
\]

\[
e_{capture} = \frac{Q_{regen}}{n_{CO_2}M_{CO_2}},
\qquad
e_{total} = e_{capture} + e_{dry\ ice}
\]

The dry-ice mass is taken as the captured CO₂ mass (stoichiometric conversion).
The dry-ice electricity term \(e_{dry\ ice}\) is an **editable assumption**, not a
literature value: the default 0.40 kWh kg⁻¹ is an order-of-magnitude placeholder
for compression, expansion and freezing. Replace it with a measured plant value
before quoting an overall energy figure.

### 4.8 Packed-bed assumptions

- Isothermal bed; heat effects are handled separately in the regeneration view.
- One-dimensional plug flow with upwind advection; no explicit axial dispersion
  term, although numerical dispersion is present.
- Ideal gas, constant pressure, dry gas, no competitive water adsorption.
- Spherical particles, uniform porosity and particle density.
- A single lumped LDF coefficient represents diffusion and surface reaction.
- The equilibrium capacity comes from the ML model, so its extrapolation limits
  apply to the column too.
- Ergun and Wen–Yu are standard correlations, not fitted to this composite.

---

## 5. Regeneration control model

### 5.1 Lumped energy balance

The sorbent, column wall and hardware are one thermal node with effective mass

\[
m_t = 1.35\,m_s
\]

and the energy balance is

\[
m_t c_{p,s}\frac{dT}{dt}
= P(t) - UA\,(T-T_{amb}) - \Delta H_{ads} m_s\left(-\frac{dq}{dt}\right)
\]

The heater power is clipped to \(0 \le P \le P_{max}\). The controller cannot
cool the bed actively.

### 5.2 Desorption kinetics

\[
q_{eq}(T) = q_0 \exp\left[-\frac{\Delta H_{ads}}{R}
\left(\frac{1}{T_0}-\frac{1}{T}\right)\right],
\qquad 0 \le q_{eq} \le q_0
\]

\[
k(T) = k_{ref}\exp\left[-\frac{E_a}{R}
\left(\frac{1}{T}-\frac{1}{T_{ref}}\right)\right]
\]

\[
\frac{dq}{dt} = -k(T)\max\left(q-q_{eq}(T),\,0\right)
\]

The default \(q_0\) is the current Predict-tab capacity and the default mass is
the mass of a 30 cm × 2.5 cm bed at 40 % porosity and 1100 kg m⁻³.

### 5.3 PID and open loop

\[
P_{PID} = \operatorname{clip}\left(
K_p e + K_i\int e\,dt - K_d \frac{dT}{dt},\ 0,\ P_{max}
\right)
\]

The derivative is first-order filtered, and integration is frozen while the
output is saturated (anti-windup). The open-loop case uses a constant power.

Off-gas purity is

\[
y_{CO_2} = \frac{r_{CO_2}}{r_{CO_2}+r_{N_2}},
\qquad r_{CO_2} = m_s\left(-\frac{dq}{dt}\right)
\]

With no purge, purity is 100 % whenever CO₂ is desorbing. Reported metrics are
settling time to ±2 °C after 30 s, peak overshoot, heater energy, fraction of
the initial CO₂ inventory desorbed, and average purity.

### 5.4 Control assumptions

- Single thermal node; no axial or radial temperature gradients.
- Constant \(UA\); the optional disturbance step multiplies it by 1.8 at 15 min.
- Constant heat capacity; no phase change, condensation or pressure swing.
- The heater is the only energy input; no active cooling.
- Desorption rate is a lumped Arrhenius/LDF law, not a fitted surface.

---

## 6. Numerical checks

The verification script checks the following on the real model and dataset:

1. **No NaNs** in the response surface, PCA coordinates, breakthrough arrays or
   control traces.
2. **Mass balance** — CO₂ captured plus CO₂ leaving the bed minus CO₂ fed,
   divided by CO₂ fed. The observed error is below 0.5 % for the default case.
3. **Grid sensitivity** — the 5 % breakthrough time changes by less than 1 %
   between 24 and 48 cells for the default case.
4. **Physical direction** — a higher LDF coefficient sharpens the front and a
   higher feed flow shortens breakthrough; the PID case desorbs more CO₂ than
   the open loop when the heat-loss disturbance is enabled.
5. **Unit sanity** — bed mass in grams, breakthrough in minutes, pressure drop in
   pascals, energy in kWh kg⁻¹, and dry-ice mass in grams per cycle.

The app also re-checks mass conservation at runtime and prints the closure error
under the packed-bed metrics.

---

## 7. References

1. Ergun, S. (1952). Fluid flow through packed columns. *Chemical Engineering
   Progress*, **48**(2), 89–94.
2. Wen, C. Y., & Yu, Y. H. (1966). A generalized method for estimating the
   minimum fluidization velocity. *AIChE Journal*, **12**(3), 610–612.
   <https://doi.org/10.1002/aic.690120338>
3. Ruthven, D. M. (1984). *Principles of Adsorption and Adsorption Processes*.
   Wiley.
4. Sircar, S., & Hufton, J. R. (2000). Why does the linear driving force model
   for adsorption kinetics work? *Adsorption*, **6**, 137–147.
   <https://doi.org/10.1023/A:1008965317983>
5. Bollini, P., Didas, S. A., & Jones, C. W. (2011). Amine-oxide hybrid materials
   for acid gas separations. *Journal of Materials Chemistry*, **21**(39),
   15100–15120. <https://doi.org/10.1039/c1jm12522b>
6. Samanta, A., Zhao, A., Shimizu, G. K. H., Sarkar, P., & Gupta, R. (2012).
   Post-combustion CO₂ capture using solid sorbents: A review. *Industrial &
   Engineering Chemistry Research*, **51**(4), 1438–1463.
   <https://doi.org/10.1021/ie200686q>
7. Susteon Inc. (2022). *Low Regeneration Temperature Sorbents for Direct Air
   Capture of CO₂*. Final technical report, DOE/NETL Award DE-FE0031965.
   Desorption tests used 85–110 °C.
   <https://www.osti.gov/servlets/purl/1906132>
8. ChE442 final-year project brief, *Integrated Capture of CO₂ from Exhaust
   Sources Using a Zeolite–Amine Composite and Solid-State Recovery for Coolant
   Applications* (2026). Source of the 10–15 vol% flue-gas window, 25–50 °C
   adsorption window, 100–500 mL min⁻¹ flow range and dry-ice product target.

The default heat of adsorption (70 kJ mol⁻¹) and dry-ice electricity
(0.40 kWh kg⁻¹) are editable assumptions exposed in the UI. They are not
measurements of the project's composite.
