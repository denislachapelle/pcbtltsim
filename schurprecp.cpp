#include "schurprecp.hpp"

using mfem::BlockOperator;
using mfem::GMRESSolver;
using mfem::HypreParMatrix;
using mfem::HypreSmoother;
using mfem::Operator;
using mfem::Vector;
using mfem::real_t;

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
   const HypreParMatrix &D_matrix)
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
   // serial GSSmoother. The sweep counts match the tuned serial version.
   Ainv = std::make_unique<HypreSmoother>(
      A_matrix, HypreSmoother::l1GS, 3);
   Ainv->iterative_mode = false;

   schurComp = std::make_unique<SchurComplementP>(bo, *Ainv);

   Dinv = std::make_unique<HypreSmoother>(
      D_matrix, HypreSmoother::l1GS, 3);
   Dinv->iterative_mode = false;

   SCinv = std::make_unique<GMRESSolver>(comm);

   // Attach the matrix-free operator before the fixed D-block preconditioner;
   // this avoids asking HypreSmoother to rebuild itself from SchurComplementP.
   SCinv->SetOperator(*schurComp);
   SCinv->SetPreconditioner(*Dinv);
   SCinv->SetRelTol(2.0e-1);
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
