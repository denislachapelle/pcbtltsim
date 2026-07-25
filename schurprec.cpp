#include "mfem.hpp"
#include "schurprec.hpp"

using namespace std;
using namespace mfem;



SchurComplement::SchurComplement(BlockOperator &bo_, Solver &Ainv_) :
    bo(bo_),
    A(bo_.GetBlock(0, 0)),
    B(bo_.GetBlock(0, 1)),
    C(bo_.GetBlock(1, 0)),
    D(bo_.GetBlock(1, 1)),
    Operator(bo_.GetBlock(1, 1).Height()),
    Ainv(Ainv_)
    {
        tempA1.SetSize(B.Height());
        tempA2.SetSize(B.Height());
        tempD.SetSize(D.Height());
    }
    

    

void SchurComplement::Mult(const Vector &x, Vector &y) const
{
    const real_t a = bo.GetBlockCoef(0, 0);
    const real_t b = bo.GetBlockCoef(0, 1);
    const real_t c = bo.GetBlockCoef(1, 0);
    const real_t d = bo.GetBlockCoef(1, 1);

    MFEM_VERIFY(a != 0.0,
                "The A-block coefficient cannot be zero.");

    // tempA1 = B_raw x
    B.Mult(x, tempA1);

    // tempA2 = A_raw^{-1} B_raw x
    Ainv.Mult(tempA1, tempA2);

    // Account for A_full = a A_raw and B_full = b B_raw.
    tempA2 *= b / a;

    // tempD = C_raw A_full^{-1} B_full x
    C.Mult(tempA2, tempD);

    // y = D_full x
    D.Mult(x, y);
    y *= d;

    // y -= C_full A_full^{-1} B_full x
    y.Add(-c, tempD);
}



SchurPreconditioner::SchurPreconditioner(BlockOperator &bo_) :
        bo(bo_), A(bo_.GetBlock(0, 0)), B(bo_.GetBlock(0, 1)), C(bo_.GetBlock(1, 0)), D(bo_.GetBlock(1, 1)),
        Solver(bo_.Height())
    {

        Aheight = bo.RowOffsets()[1] - bo.RowOffsets()[0];
        Dheight = bo.RowOffsets()[2] - bo.RowOffsets()[1];
/*
        AspMat = dynamic_cast<const mfem::SparseMatrix *>(&A);

        MFEM_VERIFY(AspMat != nullptr,
            "GSSmoother requires a SparseMatrix.");

        Aprec = new GSSmoother(*AspMat);
*/
        Ainv = new GMRESSolver();
        Ainv->SetOperator(A);
        Ainv->SetRelTol(1e-2);
        Ainv->SetMaxIter(1000);
        Ainv->SetPrintLevel(0);
        Ainv->iterative_mode = false;
        //Ainv->SetPreconditioner(*Aprec);

        schurComp = new SchurComplement(bo, *Ainv);

        SCinv = new GMRESSolver();
        SCinv->SetOperator(*schurComp);
        SCinv->SetRelTol(1e-2);
        SCinv->SetMaxIter(1000);
        SCinv->SetPrintLevel(0);
        SCinv->iterative_mode = false;
        //SCinv->SetPreconditioner(*Aprec);


        
    }

void SchurPreconditioner::Mult(const Vector &x, Vector &y) const
    {
        MFEM_VERIFY(x.Size() == Height(),
            "SchurPreconditioner input size mismatch.");

        MFEM_VERIFY(y.Size() == Width(),
            "SchurPreconditioner output size mismatch.");

        Vector x0(const_cast<Vector&>(x), 0, Aheight);
        Vector x1(const_cast<Vector&>(x), Aheight, Dheight);

        Vector y0(y, 0, Aheight);
        Vector y1(y, Aheight, Dheight);

        Ainv->Mult(x0, y0);
        cout << "Ainv\n";
        SCinv->Mult(x1, y1);
        cout << "SCinv\n";
    }
