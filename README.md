# PCB Trace 3D Transient Simulation (`pcbtltsim`)

`pcbtltsim` is a research and development program for simulating the transient electromagnetic response of a printed-circuit-board trace in three dimensions with [MFEM](https://mfem.org/).

The model uses a full-wave, first-order Maxwell formulation with:

- the electric field **E** represented with Nédélec `H(curl)` finite elements;
- the magnetic flux density **B** represented with Raviart–Thomas `H(div)` finite elements;
- Backward Euler time integration;
- conductive copper regions and dielectric/air material regions;
- a first-order absorbing boundary condition on the external air boundary;
- input and output voltage extraction from named measurement planes;
- a block FGMRES solver with a matrix-free Schur-complement preconditioner.

Currently a serial implementation, in future a parr implementation will be done.

## Status

This is experimental simulation software under active development. It is not yet a validated replacement for a commercial electromagnetic field solver. Results should be checked for mesh convergence, timestep convergence, conservation, port-model correctness, and agreement with an analytical or reference solution.

## Governing equations

The implemented first-order Maxwell system is based on

```text
∂B/∂t = -curl(E)

ε ∂E/∂t = curl(μ⁻¹ B) - σE - Js
```

where:

- `E` is the electric field;
- `B` is the magnetic flux density;
- `ε` is permittivity;
- `μ` is permeability;
- `σ` is electrical conductivity;
- `Js` is the impressed source-current density.

The external `air_boundary` uses a first-order Silver–Müller-type absorbing term. In the current implementation, the electric-field loss operator is

```text
M6 = M3 - MABC
```

and the lower-right Backward Euler block is

```text
D = ME - Δt(M3 - MABC)
  = ME - Δt M3 + Δt MABC.
```

The implicit block system has the form

```text
[ MB       -Δt M1 ] [ kB ] = RHSB
[ -Δt M2       D ] [ kE ]   RHSE
```

where `k = dU/dt` is returned to MFEM's `BackwardEulerSolver`.

