# PCB Trace 3D Transient Simulation

This repository contains experimental finite-element programs for simulating
the transient electromagnetic response of a three-dimensional PCB trace with
[MFEM](https://mfem.org/). Three implementations are currently built:

| Executable | Parallelism | Time integration | Purpose |
|---|---|---|---|
| `pcbtltsim_v1` | Serial | Fully coupled backward Euler | Legacy/reference implementation |
| `pcbtltsimp_fc` | MPI + hypre | Fully coupled Crank–Nicolson or backward Euler | Main parallel implementation |
| `pcbtltsimp_st` | MPI + hypre | Sequential staggered update | Faster experimental implementation with a stability limit |

The `p` in `pcbtltsimp_fc` and `pcbtltsimp_st` denotes the parallel versions.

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
- The main `pcbtltsimp_fc` solver stores magnetic flux density `B` directly,
  without `BScaling`. Legacy implementations may use a scaled magnetic unknown.
- `pcbtltsim_v1` is retained for comparison and experimentation. Its waveform
  selector is evaluated for diagnostic output, but its field solve currently
  injects a separately hard-coded exponential source. Use `pcbtltsimp_fc` when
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

### `pcbtltsimp_fc`: fully coupled parallel solver

This program advances `[B,E]` together using Crank–Nicolson by default
(`--time-step cn`), or backward Euler (`--time-step be`). Crank–Nicolson uses
implicit midpoint with endpoint-averaged source forcing. Timesteps are fixed;
the final step is not shortened to land exactly on the requested end time.

Each implicit solve uses outer FGMRES with separate true-residual checks for
the magnetic and electric blocks. The matrix-free Schur solve uses inner GMRES,
one fixed hypre AMS cycle, and a precomputed two-port correction. AMS is the
sole Schur preconditioner; there is no preconditioner-selection option. See
[the preconditioner notes](doc/preconditioner.md) for details.

The solver partitions the supplied mesh directly across MPI ranks. Mesh
refinement and refined-mesh export have been removed from this executable;
generate the desired mesh resolution before running.

The default source is a 1 V exponential step:

```text
Vs(t) = 1 - exp(-t / 200 ps).
```

Three source functions can be selected:

| `-fi` | Source | `-fp1` | `-fp2` |
|---:|---|---|---|
| `0` | Gaussian pulse | Width; default `50e-9 s` | Center time; default `100e-9 s` |
| `1` | Exponential step (default) | Time constant; default `200e-12 s` | Unused |
| `2` | Sine | Frequency; default `200e6 Hz` | Unused |

The Gaussian pulse is multiplied by a parabolic taper and set to zero at
`t >= 2*center_time`.

Principal defaults for `pcbtltsimp_fc`:

| Option | Default | Meaning |
|---|---:|---|
| `-m`, `--mesh` | `trace-2.msh` | Input mesh; companion `.txt` file defines voltage planes |
| `-o`, `--order` | `2` | Finite-element order; must be at least 1 |
| `-ts`, `--time-step` | `cn` | `cn` for Crank–Nicolson, `be` for backward Euler |
| `-dt`, `--deltaT` | `0.001e-9` | Timestep in seconds |
| `-et`, `--endTime` | `5e-9` | Requested final time in seconds |
| `-rtol`, `--relative-tolerance` | `1e-4` | Relative RHS-based tolerance for each outer FGMRES block |
| `-si`, `--save-interval` | One timestep | Output interval; zero disables timestep output |
| `-Rs`, `--source-impedance` | `50` | Source resistance in ohms |
| `-Rl`, `--load-impedance` | `50` | Load resistance in ohms |
| `-fi`, `--functionIndex` | `1` | Source selector |
| `-fp1`, `--functionparam1` | Source-dependent | First source parameter |
| `-fp2`, `--functionparam2` | Source-dependent | Second source parameter |
| `-sm`, `--savematrix` | Off | Save local matrix diagnostics; disable with `-dnsm` / `--donotsavematrix` |
| `-vis`, `--visualisation` | `2` | Nonzero enables GLVis; zero disables it |

Run the supplied configuration:

```bash
bash _run.sh
```

The script uses eight MPI ranks, order 1, a 5 ps timestep, Crank–Nicolson,
a 1 ns end time, 10 ps output intervals, 66.8 ohm source/load resistances,
and a 1 V step with a 200 ps rise time constant. Its `-fp2` value is unused
for the step source. Script settings override the defaults above.

Example backward-Euler run:

```bash
mpirun -np 8 ./pcbtltsimp_fc -ts be -dt 0.005e-9 -et 1e-9 -vis 0
```

Example Gaussian-pulse run:

```bash
mpirun -np 8 ./pcbtltsimp_fc -ts cn -dt 0.005e-9 -et 1e-9 \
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
```

For `pcbtltsimp_fc`, voltage measurement planes are read from a companion
file with the mesh basename and a `.txt` extension, for example `trace-2.txt`.
Each non-comment row has the format:

```text
name xm xp ym yp zm zp
```

Coordinates are in meters. Plane names must be unique; blank lines and `#`
comments are allowed. Output voltage columns follow the file's row order.
The legacy solvers use named `plane_vin` and `plane_vout` mesh boundaries.

`trace-2.py` generates the default mesh and its voltage-plane definitions with
Gmsh. Set geometry and mesh resolution in the mesh generator before running
the coupled solver.

## Building

The build expects C++17, MFEM, hypre, METIS, SuiteSparse, BLAS, and LAPACK.
The parallel programs additionally require MPI and a parallel MFEM build. The
paths in `makefile` are configured for the local MFEM installations used by
this project.

Build the main solver:

```bash
make pcbtltsimp_fc
```

Its MFEM paths can be overridden with `MFEM_P_DIR` and `MFEM_P_BUILD_DIR`
(the current compile rule uses `MFEM_P_DIR`). Other dependency paths are
configured directly in `makefile`.

Build all three programs with the local dependency paths configured:

```bash
make
```

Or build them individually:

```bash
make pcbtltsim_v1
make pcbtltsimp_fc
make pcbtltsimp_st
```

Use `-h` to display the options compiled into a program, for example:

```bash
mpirun -np 1 ./pcbtltsimp_fc -h
./pcbtltsim_v1 -h
```

## Output

The main `pcbtltsimp_fc` solver writes `out/output.txt` from MPI rank zero.
The header names every voltage plane from the companion `.txt` file:

```text
# time, plane_vin, plane_vout, RealTime
```

Rows contain simulation time, one voltage per configured plane, and compute
wall time since the previous saved sample, excluding the save block. An initial
row is always written. `-si` controls subsequent voltage and ParaView output;
zero disables those timestep saves.

ParaView files under `out/ParaView/` contain `E`, `B`, and conduction current
density `J`, including the initial state. ParaView output is independent of
`-vis`. Parallel mesh partitions are written to `out/glvis/`. With nonzero
`-vis`, field snapshots are also saved there and sent to GLVis on
`localhost:19916` on a separate visualization schedule.

The solver clears `out/` at startup. Preserve any results you need before
starting another run.

The legacy staggered solver writes `output.txt`, while `pcbtltsim_v1` writes
`output_YYYYMMDD_HHMMSS.txt`; their output conventions differ from the main
solver.

## Validation guidance

- Repeat simulations with smaller timesteps and finer meshes.
- Compare the measured propagation delay and reflections with transmission-line
  estimates using the trace's characteristic impedance.
- For a 1 V step with equal source and load resistances, the long-time voltage
  should approach the voltage-divider value. With `Rs = Rl`, this is 0.5 V.
- A finite Gaussian pulse returns toward zero; it does not have a 0.5 V
  long-time limit.
- Benchmark MPI rank counts. Communication overhead can make one rank faster
  depending on mesh size and hardware.
- Treat first-order or unrefined exploratory results as qualitative until they
  agree with an order-2, refined calculation.

## Conduction current density

`pcbtltsimp_fc` saves the vector field `J = sigma E` in A/m² alongside `E` and
`B` in ParaView. `J` uses discontinuous vector L2 elements to preserve material
interface jumps and is recomputed on saved states. Conductivity
is nonzero only in the copper trace and ground. This field excludes displacement
current and the separately modeled lumped-port source/load currents.

With `-vis 1`, `pcbtltsimp_fc` also saves E, B, and J grid functions and
parallel mesh partitions in `out/glvis/`. For an eight-rank run, open a saved
current-density field with:

```bash
glvis -np 8 -m out/glvis/pmesh -g out/glvis/JGFp1.gf
```
