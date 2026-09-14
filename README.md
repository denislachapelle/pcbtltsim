# PCB Trace 3D Transient Simulation

This repository contains experimental finite-element programs for simulating
the transient electromagnetic response of a three-dimensional PCB trace with
[MFEM](https://mfem.org/). Three implementations are currently built:

| Executable | Parallelism | Time integration | Purpose |
|---|---|---|---|
| `pcbtltsim_v1` | Serial | Fully coupled backward Euler | Legacy/reference implementation |
| `pcbtltsimp_sim` | MPI + hypre | Fully coupled backward Euler | Main unconditionally stable parallel implementation |
| `pcbtltsimp_st` | MPI + hypre | Sequential staggered update | Faster experimental implementation with a stability limit |

The `p` in `pcbtltsimp_sim` and `pcbtltsimp_st` denotes the parallel versions.

## Status and limitations

This is research and development software, not yet a validated replacement
for a commercial electromagnetic field solver. Results should be checked for
mesh and timestep convergence, port-model correctness, conservation, and
agreement with an analytical or reference solution.

Important limitations are:

- The source and load are experimental finite-volume lumped-port models using
  uniform current distributions in `source_port` and `load_port`.
- Conductivity is zero in the port volumes. Their behavior is set by `Rs` and
  `Rl`, rather than by copper conductivity.
- `pcbtltsimp_st` is conditionally stable. Reducing the linear-solver tolerance
  cannot repair a timestep that violates its stability limit.
- The magnetic unknown is scaled by `BScaling` and is therefore not directly
  expressed in teslas.
- `pcbtltsim_v1` is retained for comparison and experimentation. Its waveform
  selector is evaluated for diagnostic output, but its field solve currently
  injects a separately hard-coded exponential source. Use `pcbtltsimp_sim` when
  selectable source waveforms are required.

## Physical formulation

The programs solve the first-order Maxwell system

```text
partial(B)/partial(t) = -curl(E)

epsilon partial(E)/partial(t) = curl(mu^-1 B) - sigma E - Js - Jl
```

using:

- Nedelec `H(curl)` elements for the electric field `E`;
- Raviart-Thomas `H(div)` elements for the magnetic field `B`;
- relative permittivity 4 in `dielectric` and 1 elsewhere;
- copper conductivity in `trace` and `ground`;
- a first-order Silver-Muller condition on `air_boundary`;
- a Thevenin source with series resistance `Rs` in `source_port`;
- a resistive termination `Rl` in `load_port`.

The port resistance contributions are passive rank-one operators. If `L` is
the port vector and `A` is the port cross-sectional area, a resistance term has
the form

```text
1 / (R A^2) L (L^T E).
```

The independent source voltage is placed on the right-hand side, while the
field-dependent source-resistance contribution is included in the operator.

## Program details

### `pcbtltsimp_sim`: fully coupled parallel solver

This program advances `[B,E]` together with backward Euler. At every timestep
it solves a coupled block system with outer FGMRES and the matrix-free Schur
preconditioner implemented in `schurprecp.cpp`.

The default source is a 1 V exponential step:

```text
Vs(t) = 1 - exp(-t / 200 ps).
```

Three source functions can be selected:

| `-fi` | Source | `-fp1` | `-fp2` |
|---:|---|---|---|
| `0` | Gaussian pulse | Width; default `50e-9 s` | Center time; default `100e-9 s` |
| `1` | Exponential step (default) | Time constant; default `200e-12 s` | Unused |
| `2` | Sine | Frequency; default `10e6 Hz` | Unused |

The Gaussian pulse is multiplied by a parabolic taper and set to zero at
`t >= 2*center_time`.

Principal defaults:

| Option | Default | Meaning |
|---|---:|---|
| `-m`, `--mesh` | `trace-2.msh` | Input mesh |
| `-o`, `--order` | `2` | Finite-element order; must be at least 2 |
| `-dt`, `--deltaT` | `0.01e-9` | Timestep in seconds |
| `-et`, `--endTime` | `10e-9` | Final time in seconds |
| `-rtol`, `--relative-tolerance` | `1e-4` | Outer FGMRES relative tolerance |
| `-rd0`, `--refine-distance0` | `0` | First refinement distance; zero skips the step |
| `-rd1`, `--refine-distance1` | `0` | Second refinement distance; zero skips the step |
| `-rd2`, `--refine-distance2` | `0` | Third refinement distance; zero skips the step |
| `-si`, `--save-interval` | One timestep | Output interval; zero disables step output |
| `-erm`, `--export-refined-mesh` | Off | Export refined MSH and VTK meshes |
| `-Rs`, `--source-impedance` | `50` | Source resistance in ohms |
| `-Rl`, `--load-impedance` | `50` | Load resistance in ohms |
| `-fi`, `--functionIndex` | `1` | Source selector |
| `-fp1`, `--functionparam1` | Source-dependent | First source parameter |
| `-fp2`, `--functionparam2` | Source-dependent | Second source parameter |
| `-vis`, `--visualisation` | `2` | Zero disables GLVis |

Example step run:

```bash
mpirun -np 8 ./pcbtltsimp_sim -dt 0.005e-9 -Rs 25 -Rl 25 -fi 1
```

Example Gaussian-pulse run:

```bash
mpirun -np 8 ./pcbtltsimp_sim -dt 0.005e-9 -Rs 25 -Rl 25 \
  -fi 0 -fp1 100e-12 -fp2 200e-12 -vis 0
```

### `pcbtltsimp_st`: staggered parallel solver

This implementation first advances the magnetic field using the old electric
field,

```text
MB B^(n+1) = MB B^n + dt CEB E^n,
```

and then advances the electric field using the new magnetic field,

```text
(ME - dt Msigma + dt MABC + source/load resistance) E^(n+1)
    = ME E^n + dt CBE B^(n+1) - prescribed source term.
```

The two systems use CG with hypre Jacobi preconditioning. This approach is
usually cheaper per step than the coupled solver, but it is conditionally
stable and therefore requires a timestep study.

Principal defaults:

| Option | Default | Meaning |
|---|---:|---|
| `-m`, `--mesh` | `trace-2.msh` | Input mesh |
| `-o`, `--order` | `2` | Finite-element order; must be at least 1 |
| `-dt`, `--deltaT` | `0.001e-9` | Timestep in seconds |
| `-et`, `--endTime` | `3e-9` | Final time in seconds |
| `-Rs`, `--source-impedance` | `50` | Source resistance in ohms |
| `-Rl`, `--load-impedance` | `25` | Load resistance in ohms |
| `-rd`, `--refine-distance` | `0.5e-3` | Refine near the trace; zero disables it |
| `-rtol`, `--relative-tolerance` | `1e-5` | Relative tolerance for both CG solves |
| `-si`, `--save-interval` | `0.01e-9` | Output interval; zero disables step output |
| `-erm`, `--export-refined-mesh` | Off | Export refined MSH and VTK meshes |
| `-vis`, `--visualisation` | `0` | Zero disables GLVis |

The staggered solver currently uses only the hard-coded 200 ps exponential
step; it does not expose `-fi`, `-fp1`, or `-fp2`.

Example exploratory run:

```bash
mpirun -np 2 ./pcbtltsimp_st -dt 0.1e-12 -et 3e-9 -vis 0
```

For a faster, lower-order development run without local refinement:

```bash
mpirun -np 1 ./pcbtltsimp_st -dt 0.1e-12 -et 3e-9 \
  -rd 0 -o 1 -si 0 -vis 0
```

### `pcbtltsim_v1`: serial legacy solver

This is the original serial, fully coupled backward-Euler implementation. It
uses serial MFEM data structures and the serial Schur-preconditioner code. It
is useful as a reference when comparing serial and MPI assembly, but it is not
the preferred implementation for new simulations.

Run it directly without `mpirun`:

```bash
./pcbtltsim_v1 -dt 0.01e-9 -et 10e-9 -vis 0
```

It accepts `-Rs`, `-Rl`, `-o`, `-dt`, `-et`, `-fi`, `-fp1`, `-fp2`, matrix
printing, visualization, and two legacy test switches. As noted above, its
field source is currently hard-coded independently of the selectable waveform
used for `out/sourcefunction.txt`.

## Mesh requirements

The input must be a three-dimensional MFEM-readable mesh containing these
named volume attribute sets:

```text
air
dielectric
trace
ground
source_port
load_port
```

It must contain these named boundary sets:

```text
air_boundary
source_port_top
load_port_top
plane_vin
plane_vout
```

The supplied `trace-2.msh` is generated by `trace-2.py` using Gmsh and is the
default mesh. Its 1 mm trace over a 1.6 mm, relative-permittivity-4 substrate
has an estimated nominal impedance of approximately 75--80 ohms with the
currently modeled 0.5 mm copper thickness.

## Building

The build expects C++17, MFEM, hypre, METIS, SuiteSparse, BLAS, and LAPACK.
The parallel programs additionally require MPI and a parallel MFEM build. The
paths in `makefile` are configured for the local MFEM installations used by
this project.

Build all three programs:

```bash
make
```

Or build them individually:

```bash
make pcbtltsim_v1
make pcbtltsimp_sim
make pcbtltsimp_st
```

Use `-h` to display the options compiled into a program, for example:

```bash
mpirun -np 1 ./pcbtltsimp_sim -h
./pcbtltsim_v1 -h
```

## Output

Both parallel programs write `output.txt` from rank zero and sample according
to `-si`. The coupled solver defaults to one sample per timestep; the staggered
solver defaults to `0.01e-9 s`. Rows contain

```text
time, input_voltage, output_voltage, elapsed_wall_time
```

For both parallel solvers, the last column is the wall time accumulated since
the previous saved sample.

`pcbtltsim_v1` writes a timestamped file named
`output_YYYYMMDD_HHMMSS.txt`. Its rows use the same quantities.

Input and output voltages are width-normalized tangential electric-field
integrals on `plane_vin` and `plane_vout`. Both MPI programs perform the
required global reductions; `pcbtltsimp_sim` additionally determines the plane
normal so that the input and output voltage signs use a consistent convention.

When visualization is enabled, the parallel programs send fields to GLVis on
`localhost:19916` and save per-rank grid-function files below `glvis/`. The
`out/` directory is cleared at parallel-program startup.

## Validation guidance

- Repeat simulations with smaller timesteps and finer meshes.
- Compare the measured propagation delay and reflections with transmission-line
  estimates using the trace's characteristic impedance.
- For a 1 V step with equal source and load resistances, the long-time voltage
  should approach the voltage-divider value. With `Rs = Rl`, this is 0.5 V.
- A finite Gaussian pulse returns toward zero; it does not have a 0.5 V
  long-time limit.
- Benchmark MPI rank counts. Communication overhead can make one rank faster
  for the supplied small mesh.
- Treat first-order or unrefined exploratory results as qualitative until they
  agree with an order-2, refined calculation.
