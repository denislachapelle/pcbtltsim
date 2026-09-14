#include "schurprecp.hpp"

#include <cmath>
#include <limits>

using mfem::BlockOperator;
using mfem::GMRESSolver;
using mfem::HypreParMatrix;
using mfem::HypreSmoother;
using mfem::Operator;
using mfem::Vector;
using mfem::real_t;

namespace
{
// With fixed smoother H and U = [sqrt(alpha_L)*L, sqrt(alpha_S)*S],
// apply H - H U (I + U^T H U)^-1 U^T H. This is a fixed linear
// approximation to (D_base + U U^T)^-1, not an exact material solve.
class PortCorrectedInverseP : public mfem::Solver
{
   MPI_Comm comm;
   mfem::Solver &baseInverse;
   Vector u0, u1, z0, z1;
   real_t q00, q01, q10, q11, determinant;

public:
   PortCorrectedInverseP(MPI_Comm comm_, mfem::Solver &baseInverse_,
                         const Vector &load, const Vector &source,
                         real_t loadFactor, real_t sourceFactor)
      : mfem::Solver(load.Size()), comm(comm_), baseInverse(baseInverse_),
        u0(load), u1(source), z0(load.Size()), z1(source.Size())
   {
      MFEM_VERIFY(load.Size() == source.Size() &&
                  loadFactor >= 0.0 && sourceFactor >= 0.0,
                  "Invalid port correction dimensions or coefficients.");
      u0 *= std::sqrt(loadFactor);
      u1 *= std::sqrt(sourceFactor);
      z0 = 0.0;
      z1 = 0.0;
      baseInverse.Mult(u0, z0);
      baseInverse.Mult(u1, z1);
      real_t local[4] = {u0*z0, u0*z1, u1*z0, u1*z1};
      real_t global[4];
      MPI_Allreduce(local, global, 4, mfem::MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, comm);
      q00 = 1.0 + global[0]; q01 = global[1];
      q10 = global[2]; q11 = 1.0 + global[3];
      determinant = q00*q11 - q01*q10;
      const real_t scale = std::abs(q00*q11) + std::abs(q01*q10);
      MFEM_VERIFY(std::isfinite(determinant) &&
                  std::abs(determinant) >
                     100 * std::numeric_limits<real_t>::epsilon() * scale,
                  "Singular or ill-conditioned two-port correction.");
      iterative_mode = false;
   }

   void SetOperator(const Operator &op) override
   {
      MFEM_VERIFY(op.Height() == Height() && op.Width() == Width(),
                  "Port correction operator size mismatch.");
   }

   void Mult(const Vector &x, Vector &y) const override
   {
      y = 0.0;
      baseInverse.Mult(x, y);
      real_t local[2] = {u0*y, u1*y};
      real_t global[2];
      MPI_Allreduce(local, global, 2, mfem::MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, comm);
      const real_t c0 = (q11*global[0] - q01*global[1]) / determinant;
      const real_t c1 = (q00*global[1] - q10*global[0]) / determinant;
      y.Add(-c0, z0);
      y.Add(-c1, z1);
   }
};
} // namespace

SchurComplementP::SchurComplementP(BlockOperator &bo_, mfem::Solver &Ainv_)
   : Operator(bo_.GetBlock(1, 1).Height(),
              bo_.GetBlock(1, 1).Width()),
     bo(bo_),
     A(bo_.GetBlock(0, 0)),
     B(bo_.GetBlock(0, 1)),
     C(bo_.GetBlock(1, 0)),
     D(bo_.GetBlock(1, 1)),
     Ainv(Ainv_),
     tempA1(B.Height()),
     tempA2(A.Width()),
     tempD(C.Height())
{
   MFEM_VERIFY(B.Height() == A.Height(),
               "SchurComplementP: B range must match A range.");
   MFEM_VERIFY(C.Width() == A.Width(),
               "SchurComplementP: C domain must match A domain.");
   MFEM_VERIFY(C.Height() == D.Height(),
               "SchurComplementP: C range must match D range.");
   MFEM_VERIFY(B.Width() == D.Width(),
               "SchurComplementP: B domain must match D domain.");
}

void SchurComplementP::Mult(const Vector &x, Vector &y) const
{
   const real_t a = bo.GetBlockCoef(0, 0);
   const real_t b = bo.GetBlockCoef(0, 1);
   const real_t c = bo.GetBlockCoef(1, 0);
   const real_t d = bo.GetBlockCoef(1, 1);

   MFEM_VERIFY(a != 0.0,
               "SchurComplementP: A-block coefficient cannot be zero.");

   B.Mult(x, tempA1);

   tempA2 = 0.0;
   Ainv.Mult(tempA1, tempA2);
   tempA2 *= b / a;

   C.Mult(tempA2, tempD);

   D.Mult(x, y);
   y *= d;
   y.Add(-c, tempD);
}

SchurPreconditionerP::SchurPreconditionerP(
   MPI_Comm comm_,
   BlockOperator &bo_,
   const HypreParMatrix &A_matrix,
   const HypreParMatrix &D_base_matrix,
   const Vector &load_port, const Vector &source_port,
   real_t load_factor, real_t source_factor,
   mfem::ParFiniteElementSpace *ams_space)
   : mfem::Solver(bo_.Height(), bo_.Width()),
     comm(comm_),
     myid(0),
     bo(bo_),
     A(bo_.GetBlock(0, 0)),
     B(bo_.GetBlock(0, 1)),
     C(bo_.GetBlock(1, 0)),
     Aheight(bo_.RowOffsets()[1] - bo_.RowOffsets()[0]),
     Dheight(bo_.RowOffsets()[2] - bo_.RowOffsets()[1]),
     schurRhs(Dheight),
     upperRhs(Aheight),
     correction0(Aheight)
{
   MPI_Comm_rank(comm, &myid);

   // Hypre's l1 block Gauss-Seidel/SSOR is the parallel replacement for the
   // serial GSSmoother. Keep the tuned serial sweep counts: the thin copper
   // layers make the mesh highly anisotropic and three sweeps are not enough.
   Ainv = std::make_unique<HypreSmoother>(
      A_matrix, HypreSmoother::l1GS, 20);
   Ainv->iterative_mode = false;

   schurComp = std::make_unique<SchurComplementP>(bo, *Ainv);

   if (ams_space)
   {
      auto ams = std::make_unique<mfem::HypreAMS>(D_base_matrix, ams_space);
      ams->SetPrintLevel(0);
      // One fixed cycle keeps the port-corrected map linear and reusable.
      HYPRE_AMSSetMaxIter(*ams, 1);
      HYPRE_AMSSetTol(*ams, 0.0);
      DbaseInv = std::move(ams);
   }
   else
   {
      DbaseInv = std::make_unique<HypreSmoother>(
         D_base_matrix, HypreSmoother::l1GS, 10);
   }
   DbaseInv->iterative_mode = false;

   // Precompute the two port responses once. Each application needs one
   // fixed smoother application and one batched global reduction, with no
   // innermost Krylov solve. Ordinary Schur GMRES is valid because this
   // preconditioner is now a fixed linear map.
   Dinv = std::make_unique<PortCorrectedInverseP>(
      comm, *DbaseInv, load_port, source_port, load_factor, source_factor);

   SCinv = std::make_unique<GMRESSolver>(comm);

   // Attach the matrix-free operator before the fixed D-block preconditioner;
   // this avoids asking HypreSmoother to rebuild itself from SchurComplementP.
   SCinv->SetOperator(*schurComp);
   SCinv->SetPreconditioner(*Dinv);
   SCinv->SetRelTol(1.0e-1);
   SCinv->SetAbsTol(0.0);
   SCinv->SetMaxIter(20);
   SCinv->SetKDim(20);
   SCinv->SetPrintLevel(-1);
   SCinv->iterative_mode = false;
}

void SchurPreconditionerP::SetOperator(const Operator &op)
{
   MFEM_VERIFY(op.Height() == Height() && op.Width() == Width(),
               "SchurPreconditionerP operator size mismatch.");
   // Bound to bo and its distributed blocks at construction time.
}

void SchurPreconditionerP::Mult(const Vector &x, Vector &y) const
{
   Vector x0(const_cast<Vector &>(x), 0, Aheight);
   Vector x1(const_cast<Vector &>(x), Aheight, Dheight);
   Vector y0(y, 0, Aheight);
   Vector y1(y, Aheight, Dheight);

   const real_t a = bo.GetBlockCoef(0, 0);
   const real_t b = bo.GetBlockCoef(0, 1);
   const real_t c = bo.GetBlockCoef(1, 0);

   MFEM_VERIFY(a != 0.0,
               "SchurPreconditionerP: A-block coefficient cannot be zero.");

   // t0 = (a A)^-1 x0.
   y0 = 0.0;
   Ainv->Mult(x0, y0);
   y0 /= a;

   // rS = x1 - c C t0.
   schurRhs = x1;
   C.AddMult(y0, schurRhs, -c);

   // y1 = S^-1 rS.
   y1 = 0.0;
   SCinv->Mult(schurRhs, y1);

   // y0 = t0 - (a A)^-1 b B y1.
   upperRhs = 0.0;
   B.Mult(y1, upperRhs);

   correction0 = 0.0;
   Ainv->Mult(upperRhs, correction0);
   correction0 *= b / a;
   y0 -= correction0;
}
