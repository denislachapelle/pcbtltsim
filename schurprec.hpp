#ifndef SCHURPREC
#define SCHURPREC

#include "mfem.hpp"

using namespace std;
using namespace mfem;


class SchurComplement : public Operator
{
private:
    BlockOperator &bo;
    Operator &A, &B, &C, &D;
    Solver &Ainv;

    mutable mfem::Vector tempA1;
    mutable mfem::Vector tempA2;
    mutable mfem::Vector tempD;
   
public:
    SchurComplement(BlockOperator &bo_, Solver &Ainv);
    void Mult(const Vector &x, Vector &y) const override;
};

// Diagonal Schur precnditioner.
class SchurPreconditioner : public Solver
{
private:
   BlockOperator &bo;
   Operator &A, &B, &C, &D;
   GMRESSolver *Ainv, *SCinv;
   GSSmoother *Aprec;
   const SparseMatrix *AspMat;
   SchurComplement *schurComp;
   int Aheight, Dheight;



public:
    SchurPreconditioner(BlockOperator &bo_);
    void SetOperator(const Operator &op) override { }
    void Mult(const Vector &x, Vector &y) const override;
    
};
#endif // SCHURPREC