# Parallel Schur preconditioner

`pcbtltsimp_fc` uses magnetic–electric coupling in the Schur preconditioning
matrix, one fixed hypre AMS cycle, and the precomputed two-port correction.
AMS is the sole Schur preconditioning implementation.

For implicit step coefficient h (deltaT for backward Euler, deltaT/2 for
Crank–Nicolson), the coupled matrix has blocks

    [ MB       -h CEB ]
    [ -h CBE    D     ]

so its Schur complement is D - h² CBE MB⁻¹ CEB. The AMS matrix contains
ME - h Msigma + h MABC plus the bilinear form (h²/mu)(curl E, curl v).
The source and load rank-one terms are applied through the existing two-port
inverse correction. The matrix-free coupled operator and convergence criteria
are unchanged.

The magnetic inverse remains 20 l1-Gauss–Seidel sweeps. The matrix-free Schur
operator therefore uses an approximate magnetic inverse; the assembled curl
term approximates the complement with an exact magnetic mass inverse. AMS is
a preconditioner for the inner Schur GMRES, not a replacement for that operator.
The single AMS cycle starts from zero and defines a fixed linear map,
permitting precomputation of the port responses. The outer
FGMRES accommodates the tolerance-stopped inner Schur solve.

Compare methods using the same mesh, MPI rank count, timestep, waveform and
residual tolerance. `Outer iterations` and `RealTime()` report convergence and
timestep runtime. Also measure total wall time: AMS has extra setup and memory
cost, which short runs may not amortize. Use a separate working directory with
an `out` subdirectory when benchmarking to preserve existing simulation output.

The supplied `_run.sh` uses AMS automatically.

## Historical validation against the removed material smoother (2026-09-12)

On `trace-2.msh`, order 1, eight MPI ranks, refinement distances 3e-3 and
1.5e-3, CN with deltaT=20e-12, relative tolerance 1e-2, and the step source
with both waveform parameters 200e-12:

- Material baseline: first two steps took 610 and 163 outer iterations;
  the three-step run reached its 600-second timeout during step three.
- AMS: three steps took 34, 4, and 4 outer iterations, about 7.9 seconds of
  timestep time and 8.4 seconds total wall time. The baseline's first-step
  runtime overlapped compilation, so iteration counts are the cleaner
  comparison; these short-run timings are not a full 2 ns benchmark.

A separate ten-step CN comparison on the unrefined mesh with two ranks and
relative tolerance 1e-6 passed for both methods. Input voltages matched at the
output file's recorded precision; maximum output-voltage difference was
1.52e-10 V. AMS also passed a three-step backward-Euler check. All runs retained
the existing true per-block residual convergence checks. Shared output was
checked for complete rows after restricting file opening to MPI rank zero.
