#include "schurprec.hpp"

using mfem::BlockOperator;
using mfem::GSSmoother;
using mfem::GMRESSolver;
using mfem::Operator;
using mfem::SparseMatrix;
using mfem::Vector;
using mfem::real_t;

SchurComplement::SchurComplement(BlockOperator &bo_, mfem::Solver &Ainv_)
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
               "SchurComplement: B range must match A range.");
   MFEM_VERIFY(C.Width() == A.Width(),
               "SchurComplement: C domain must match A domain.");
   MFEM_VERIFY(C.Height() == D.Height(),
               "SchurComplement: C range must match D range.");
   MFEM_VERIFY(B.Width() == D.Width(),
               "SchurComplement: B domain must match D domain.");
}

void SchurComplement::Mult(const Vector &x, Vector &y) const
{
   MFEM_VERIFY(x.Size() == Width(),
               "SchurComplement input size mismatch.");
   MFEM_VERIFY(y.Size() == Height(),
               "SchurComplement output size mismatch.");

   const real_t a = bo.GetBlockCoef(0, 0);
   const real_t b = bo.GetBlockCoef(0, 1);
   const real_t c = bo.GetBlockCoef(1, 0);
   const real_t d = bo.GetBlockCoef(1, 1);

   MFEM_VERIFY(a != 0.0,
               "SchurComplement: A-block coefficient cannot be zero.");

   // tempA1 = B_raw x
   B.Mult(x, tempA1);

   // tempA2 = A_raw^{-1} B_raw x.  Ainv is a fixed linear smoother.
   tempA2 = 0.0;
   Ainv.Mult(tempA1, tempA2);

   // (a A_raw)^{-1} (b B_raw) x = (b/a) A_raw^{-1} B_raw x
   tempA2 *= b / a;

   // tempD = C_raw (a A_raw)^{-1} (b B_raw) x
   C.Mult(tempA2, tempD);

   // y = d D_raw x - c C_raw (a A_raw)^{-1} (b B_raw) x
   D.Mult(x, y);
   y *= d;
   y.Add(-c, tempD);
}

SchurPreconditioner::SchurPreconditioner(
    BlockOperator &bo_,
    const SparseMatrix &A_matrix,
    const SparseMatrix &D_matrix)
   : mfem::Solver(bo_.Height(), bo_.Width()),
     bo(bo_),
     A(bo_.GetBlock(0, 0)),
     B(bo_.GetBlock(0, 1)),
     C(bo_.GetBlock(1, 0)),
     Aheight(bo_.RowOffsets()[1] -
             bo_.RowOffsets()[0]),
     Dheight(bo_.RowOffsets()[2] -
             bo_.RowOffsets()[1]),
     schurRhs(Dheight),
     upperRhs(Aheight),
     correction0(Aheight)
{
Ainv =
    std::make_unique<GSSmoother>(A_matrix, 1, 20);
Ainv->iterative_mode = false;

schurComp =
    std::make_unique<SchurComplement>(bo, *Ainv);

Dinv =
    std::make_unique<GSSmoother>(D_matrix, 1, 10);
Dinv->iterative_mode = false;

SCinv =
    std::make_unique<GMRESSolver>();

SCinv->SetOperator(*schurComp);
SCinv->SetPreconditioner(*Dinv);
SCinv->SetRelTol(1e-1);
SCinv->SetMaxIter(20);
SCinv->SetKDim(20);
SCinv->SetPrintLevel(-1);
SCinv->iterative_mode = false;}

void SchurPreconditioner::SetOperator(const Operator &op)
{
   MFEM_VERIFY(op.Height() == Height() && op.Width() == Width(),
               "SchurPreconditioner operator size mismatch.");

   // The object references the original BlockOperator supplied to the
   // constructor. Its block coefficients are read dynamically in Mult().
}

void SchurPreconditioner::Mult(
    const Vector &x,
    Vector &y) const
{
   MFEM_VERIFY(
       x.Size() == Width(),
       "SchurPreconditioner input size mismatch.");

   MFEM_VERIFY(
       y.Size() == Height(),
       "SchurPreconditioner output size mismatch.");

   Vector x0(const_cast<Vector &>(x),
             0, Aheight);

   Vector x1(const_cast<Vector &>(x),
             Aheight, Dheight);

   Vector y0(y, 0, Aheight);
   Vector y1(y, Aheight, Dheight);

   const real_t a =
       bo.GetBlockCoef(0, 0);

   const real_t b =
       bo.GetBlockCoef(0, 1);

   const real_t c =
       bo.GetBlockCoef(1, 0);

   MFEM_VERIFY(
       a != 0.0,
       "SchurPreconditioner: "
       "A-block coefficient cannot be zero.");

   /*
    * Step 1:
    * t0 = (a A)^-1 x0.
    *
    * Store t0 temporarily in y0.
    */
   y0 = 0.0;
   Ainv->Mult(x0, y0);
   y0 /= a;

   /*
    * Step 2:
    * schurRhs = x1 - c C t0.
    */
   schurRhs = x1;
   C.AddMult(y0, schurRhs, -c);

   /*
    * Step 3:
    * y1 = S^-1 schurRhs,
    *
    * S = d D - c C (a A)^-1 b B.
    */
   y1 = 0.0;
   SCinv->Mult(schurRhs, y1);

   if(true) 
   {
        std::cout << "Schur residual ratio = "
                << SCinv->GetFinalNorm() / SCinv->GetInitialNorm()
                << '\n';
        std::cout << "Schur iterations = "
          << SCinv->GetNumIterations()
          << '\n';
   }

   /*
    * Step 4:
    * correction0 =
    *     (a A)^-1 b B y1
    *   = (b/a) A^-1 B y1.
    */
   upperRhs = 0.0;
   B.Mult(y1, upperRhs);

   correction0 = 0.0;
   Ainv->Mult(upperRhs, correction0);
   correction0 *= b / a;

   /*
    * Final magnetic result:
    * y0 = t0 - correction0.
    */
   y0 -= correction0;
}