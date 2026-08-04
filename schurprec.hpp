#ifndef SCHURPREC_HPP
#define SCHURPREC_HPP

#include "mfem.hpp"

#include <memory>

/**
 * Matrix-free approximation of the Schur complement associated with
 *
 *     [ a A   b B ]
 *     [ c C   d D ]
 *
 * using
 *
 *     S = d D - c C (a A)^{-1} b B.
 *
 * Ainv is intentionally an approximate, fixed linear inverse of A.  In the
 * present implementation it is a GSSmoother built from the A mass matrix.
 */
class SchurComplement : public mfem::Operator
{
private:
   mfem::BlockOperator &bo;
   mfem::Operator &A;
   mfem::Operator &B;
   mfem::Operator &C;
   mfem::Operator &D;
   mfem::Solver &Ainv;

   // Reused workspace. Mult() is const because MFEM Operator::Mult() is const.
   mutable mfem::Vector tempA1; // B x, in the range of A
   mutable mfem::Vector tempA2; // A^{-1} B x, in the domain of A
   mutable mfem::Vector tempD;  // C A^{-1} B x, in the range of D


public:
   SchurComplement(mfem::BlockOperator &bo_, mfem::Solver &Ainv_);

   void Mult(const mfem::Vector &x,
             mfem::Vector &y) const override;
};

/**
 * Lower block-triangular Schur preconditioner:
 *
 *     y0 = (a A)^{-1} x0
 *     y1 = S^{-1} (x1 - c C y0)
 *
 * Ainv is a fixed Gauss-Seidel approximation based on A_matrix.
 * SCinv is a short GMRES solve for the matrix-free Schur complement,
 * preconditioned by a Gauss-Seidel approximation based on D_matrix.
 */
class SchurPreconditioner : public mfem::Solver
{
private:
   mfem::BlockOperator &bo;
   mfem::Operator &A;
   mfem::Operator &C;

   int Aheight;
   int Dheight;

   std::unique_ptr<mfem::GSSmoother> Ainv;
   std::unique_ptr<SchurComplement> schurComp;
   std::unique_ptr<mfem::GSSmoother> Dinv;

   std::unique_ptr<mfem::GMRESSolver> SCinv;

   mutable mfem::Vector schurRhs;

   const mfem::Operator &B;
mutable mfem::Vector upperRhs;
mutable mfem::Vector correction0;

public:
   SchurPreconditioner(mfem::BlockOperator &bo_,
                       const mfem::SparseMatrix &A_matrix,
                       const mfem::SparseMatrix &D_matrix);

   // This preconditioner is bound to bo_ and its component matrices at
   // construction time. The outer solver may call this method; no rebuild is
   // needed while only the BlockOperator coefficients change.
   void SetOperator(const mfem::Operator &op) override;

   void Mult(const mfem::Vector &x,
             mfem::Vector &y) const override;
};

#endif // SCHURPREC_HPP
