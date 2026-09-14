#ifndef SCHURPRECP_HPP
#define SCHURPRECP_HPP

#include "mfem.hpp"

#include <memory>

/**
 * Matrix-free parallel Schur complement for
 *
 *     [ a A   b B ]
 *     [ c C   d D ]
 *
 * using S = d D - c C (a A)^{-1} b B.
 * All block operators act on local true-DOF vectors and the matrix blocks are
 * distributed HypreParMatrix objects.
 */
class SchurComplementP : public mfem::Operator
{
private:
   mfem::BlockOperator &bo;
   mfem::Operator &A;
   mfem::Operator &B;
   mfem::Operator &C;
   mfem::Operator &D;
   mfem::Solver &Ainv;

   mutable mfem::Vector tempA1;
   mutable mfem::Vector tempA2;
   mutable mfem::Vector tempD;

public:
   SchurComplementP(mfem::BlockOperator &bo_, mfem::Solver &Ainv_);

   void Mult(const mfem::Vector &x,
             mfem::Vector &y) const override;
};

/**
 * Parallel block-factorization preconditioner. HypreSmoother approximates
 * A^{-1}; smoothing or AMS approximates the supplied Schur matrix inverse.
 * A fixed two-port correction
 * handles port coupling, and an MPI-aware inner GMRES approximates S^{-1}.
 */
class SchurPreconditionerP : public mfem::Solver
{
private:
   MPI_Comm comm;
   int myid;

   mfem::BlockOperator &bo;
   mfem::Operator &A;
   const mfem::Operator &B;
   mfem::Operator &C;

   int Aheight;
   int Dheight;

   std::unique_ptr<mfem::HypreSmoother> Ainv;
   std::unique_ptr<SchurComplementP> schurComp;
   std::unique_ptr<mfem::Solver> DbaseInv;
   std::unique_ptr<mfem::Solver> Dinv;
   std::unique_ptr<mfem::GMRESSolver> SCinv;

   mutable mfem::Vector schurRhs;
   mutable mfem::Vector upperRhs;
   mutable mfem::Vector correction0;

public:
   SchurPreconditionerP(MPI_Comm comm_,
                        mfem::BlockOperator &bo_,
                        const mfem::HypreParMatrix &A_matrix,
                        const mfem::HypreParMatrix &D_base_matrix,
                        const mfem::Vector &load_port,
                        const mfem::Vector &source_port,
                        mfem::real_t load_factor,
                        mfem::real_t source_factor,
                        mfem::ParFiniteElementSpace *ams_space = nullptr);

   void SetOperator(const mfem::Operator &op) override;

   void Mult(const mfem::Vector &x,
             mfem::Vector &y) const override;
};

#endif // SCHURPRECP_HPP
