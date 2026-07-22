//==============================================================================
//  pcbtltsim_01.cpp
//==============================================================================
//
//  Title
//  -----
//  Printed Circuit Board Trace simulation in 3D using MFEM
//
//  Author
//  ------
//  Denis Lachapelle
//
//  Date
//  ----
//  June 2026

#include <mfem.hpp>
#include "mytools.hpp"
#include <iostream>
#include <math.h>
#include <filesystem>
#include <string.h>


using namespace std;
using namespace mfem;

// global variables
string mesh_file = "trace-2.msh";
bool printMatrix = true; // control matrix saving to file.
bool testComputeVoltageClass = false;
bool testOuterProduct = false;
real_t deltaT = 0.6e-12;  //time stepping delta.
real_t endTime = 1e-9;

int order = 2;    // basis functions order.

   
// source and load impedance.
real_t Rs = 50.0;    // source impedance.
real_t Rl = 50.0;    // load impedance.

int functionIndex=0;    // select the source function.

int vis = 2; //glvis or gnuplot.

real_t fp1=NAN, fp2=NAN;   //source function parameters.

real_t mu_ = 1.256637061E-6;        //permeability, air and copper.
real_t epsilon_ = 8.8541878188E-12; //permittivity air and copper
real_t sigma_ = 6e4; //59.59E6;            //copper conductivity at 20C.



real_t SourceFunctionGaussianPulse(const Vector x, real_t t)
{
   /* gaussian pulse of tw wide centered at tc.*/
   real_t tw = (std::isnan(fp1)) ? 50e-9 : fp1;
   real_t tc = (std::isnan(fp2)) ? 100e-9 : fp2;
   if(t<2*tc) return 4.0 * t/(2.0*tc)*(1-t/(2.0*tc)) * exp(-pow(((t-tc)/tw), 2.0));
   else return 0.0;
}

real_t SourceFunctionStep(const Vector x, real_t t)
{
      //step.
      real_t tau = (std::isnan(fp1)) ? 5e-9 : fp1; //time constant.
      return 1.0 - exp(-t/tau);
}

real_t SourceFunctionSine(const Vector x, real_t t)
{
   real_t freq = (std::isnan(fp1)) ? 10e6 : fp1;
   return sin(2*M_PI*freq*t);
}

/*
generate a time dependent signal
*/
real_t SourceFunction(const Vector x, real_t t)
{   
   switch(functionIndex) 
   {
      case 0:
      return SourceFunctionGaussianPulse(x, t);
      case 1:
      return SourceFunctionStep(x, t);
      case 2:
      return SourceFunctionSine(x, t);
      MFEM_VERIFY(false, "functionIndex out of range");
   }
   return 0;
}


real_t ComputeArea(Mesh &mesh, const std::string &name)
{
   mfem::H1_FECollection fec(1, mesh.Dimension());
   mfem::FiniteElementSpace fes(&mesh, &fec);
   mfem::ConstantCoefficient one(1.0);
   mfem::LinearForm area_lf(&fes);
   Array<int> attr_marker = mesh.bdr_attribute_sets.GetAttributeSetMarker(name);
   area_lf.AddBoundaryIntegrator(new mfem::BoundaryLFIntegrator(one), attr_marker);
   area_lf.Assemble();
   mfem::GridFunction ones(&fes);
   ones = 1.0;
   double area = InnerProduct(area_lf, ones);
   return area;
}

class ComputeVoltage
{
private:
   string planeName;
   LinearForm *lf;
   GridFunction *eField;
   VectorConstantCoefficient *yDirConst;
   real_t width;
   Mesh *mesh;

public:
   ComputeVoltage(GridFunction &eField_, const string &planeName_)
      : eField(&eField_), planeName(planeName_)
   {
      mesh = eField_.FESpace()->GetMesh();

      lf = new LinearForm(eField_.FESpace());

      Vector yDirVec(3); yDirVec = 0.0; yDirVec(1) = 1.0;
      yDirConst = new VectorConstantCoefficient(yDirVec);

      Array<int> attrs_marker = mesh->bdr_attribute_sets.GetAttributeSetMarker(planeName_);
      lf->AddBoundaryIntegrator(new VectorFEBoundaryTangentLFIntegrator(*yDirConst), attrs_marker);
      lf->Assemble();
      MyPrintFile(lf, printMatrix, "out/" + planeName + ".txt");

      double ymin = std::numeric_limits<double>::max();
      double ymax = -std::numeric_limits<double>::max();
      Array<int> bdr_verts;
      Array<int> &attrs = mesh->bdr_attribute_sets.GetAttributeSet(planeName);
      for (int be = 0; be < mesh->GetNBE(); be++)
      {
         int battr = mesh->GetBdrAttribute(be);

         for (int ai = 0; ai < attrs.Size(); ai++)
         {
            if (battr == attrs[ai])
            {
               mesh->GetBdrElementVertices(be, bdr_verts);
               for (int vi = 0; vi < bdr_verts.Size(); vi++)
               {
                  const double *v = mesh->GetVertex(bdr_verts[vi]);
                  ymin = std::min(ymin, v[1]);
                  ymax = std::max(ymax, v[1]);
               }
               break;
            }
         }
      }
      width = ymax - ymin;
      MFEM_VERIFY(width > 0.0, "ComputeVoltage: computed width is zero");
   }

   ~ComputeVoltage()
   {
      delete lf;
      delete yDirConst;
   
   }

   real_t GetVoltage()
   {
      return InnerProduct(*lf, *eField) / width;
   }

   LinearForm *GetLinearForm() { return lf; }
   real_t GetWidth() { return width; }
};

class m6Operator : public Operator
{
private:
   SparseMatrix *M3; 
   LinearForm *M4, *M5, *voltageInputLF, *voltageOutputLF;
   ComputeVoltage *voltageInput, *voltageOutput;
   real_t sourcePortArea, loadPortArea;
   real_t voltageInputWidth, voltageOutputWidth;

public:
    m6Operator(int height_, int width_, SparseMatrix *M3_, LinearForm *M4_, LinearForm *M5_,
                 ComputeVoltage *voltageInput_, ComputeVoltage *voltageOutput_, real_t sourcePortArea_, real_t loadPortArea_)
        : Operator(height_, width_), M3(M3_), M4(M4_), M5(M5_),
          voltageInput(voltageInput_), voltageOutput(voltageOutput_), sourcePortArea(sourcePortArea_), loadPortArea(loadPortArea_)
    {
        voltageInputWidth = voltageInput->GetWidth();
        voltageOutputWidth = voltageOutput->GetWidth();
        voltageInputLF = voltageInput->GetLinearForm();
        voltageOutputLF = voltageOutput->GetLinearForm();
    }

   virtual void Mult(const Vector &x, Vector &y) const
   {
      MFEM_VERIFY(x.Size() == Width(), "Input vector size mismatch");
      MFEM_VERIFY(y.Size() == Height(), "Output vector size mismatch");

      // Perform the matrix-vector multiplication
      M3->Mult(x, y);


   }
}; // End of m6Operator class.


class LhsOperator : public Operator
{
    private:
        BlockOperator *ML, *MR;
        real_t dt;

    public:
        LhsOperator(BlockOperator *ML_, BlockOperator *MR_, real_t dt_)
            : Operator(ML_->Height(), ML_->Width()), ML(ML_), MR(MR_), dt(dt_)
        {
        }

   void SetDeltaT(real_t dt_)
   {
      dt = dt_;
   }

   virtual void Mult(const Vector &x, Vector &y) const
   {
      MFEM_VERIFY(x.Size() == Width(), "Input vector size mismatch");
      MFEM_VERIFY(y.Size() == Height(), "Output vector size mismatch");

      ML->Mult(x, y);
      MR->AddMult(x, y, -dt);
   }

};




void OuterProduct(Vector &v1, Vector &v2, SparseMatrix &M)
{

   MFEM_ASSERT(M.Height() == v1.Size(), "Wrong matrix height.");
   MFEM_ASSERT(M.Width() == v2.Size(), "Wrong matrix width.");
   MFEM_ASSERT(!M.Finalized(), "Matrix must not be finalized before Add().");

   M = 0.0;
   for (int i = 0; i < v1.Size(); i++)
   {
      if (v1(i) == 0.0) continue;
      for (int j = 0; j < v2.Size(); j++)
      {
         if(v2(j) == 0.0) continue;
         M.Add(i,j, v1(i) * v2(j));
      }
   }
   M.Finalize();
}



class PCBPreconditioner : public mfem::Solver
{
private:
    const mfem::BilinearForm &MB;
    const mfem::BilinearForm &ME;
    const mfem::MixedBilinearForm &M3;

    mfem::Array<int> offsets;

    std::unique_ptr<mfem::CGSolver> bSolver;
    std::unique_ptr<mfem::GSSmoother> bSmoother;
    std::unique_ptr<mfem::GSSmoother> eSolver;
    std::unique_ptr<mfem::SparseMatrix> eMatrix;

    mfem::real_t dt = 0.0;

public:
    PCBPreconditioner(const mfem::BilinearForm &MB_,
                      const mfem::BilinearForm &ME_,
                      const mfem::MixedBilinearForm &M3_,
                      const mfem::Array<int> &offsets_)
        : mfem::Solver(offsets_.Last()),
          MB(MB_),
          ME(ME_),
          M3(M3_),
          offsets(offsets_)
    {
        bSolver = std::make_unique<mfem::CGSolver>();
         bSmoother = std::make_unique<mfem::GSSmoother>(MB.SpMat());
bSolver->SetOperator(MB.SpMat());
bSolver->SetPreconditioner(*bSmoother);
bSolver->SetRelTol(1e-1);
bSolver->SetAbsTol(0.0);
bSolver->SetMaxIter(10);
bSolver->SetPrintLevel(0);
bSolver->iterative_mode = false;
            
    }

    void SetDeltaT(mfem::real_t dt_)
    {
        if (eSolver && dt_ == dt)
        {
            return;
        }

        dt = dt_;

        // M3 contains -sigma, so ME - dt*M3 = ME + dt*M_sigma.
        eMatrix.reset(
            mfem::Add(1.0,
                      ME.SpMat(),
                      -dt,
                      M3.SpMat()));

        MFEM_VERIFY(eMatrix != nullptr,
                    "Failed to build electric preconditioner matrix.");

        eSolver =
            std::make_unique<mfem::GSSmoother>(*eMatrix);
    }

    void SetOperator(const mfem::Operator &) override
    {
        // Not needed because this preconditioner is built directly
        // from MB, ME, and M3.
    }

    void Mult(const mfem::Vector &x,
              mfem::Vector &y) const override
    {
        MFEM_VERIFY(x.Size() == Height(),
                    "PCBPreconditioner input size mismatch.");

        MFEM_VERIFY(y.Size() == Width(),
                    "PCBPreconditioner output size mismatch.");

        mfem::Vector xB(
            const_cast<mfem::Vector &>(x),
            offsets[0],
            offsets[1] - offsets[0]);

        mfem::Vector xE(
            const_cast<mfem::Vector &>(x),
            offsets[1],
            offsets[2] - offsets[1]);

        mfem::Vector yB(
            y,
            offsets[0],
            offsets[1] - offsets[0]);

        mfem::Vector yE(
            y,
            offsets[1],
            offsets[2] - offsets[1]);

        yB = 0.0;
        bSolver->Mult(xB, yB);
       // eSolver->Mult(xE, yE);

         yE = 0.0;
for (int i = 0; i < 10; i++)
{
    eSolver->iterative_mode = true;
    eSolver->Mult(xE, yE);
}


    }
};


//
// PCBTraceOperator is used to timestep, it compute X(n+1).
//
class PCBTraceOperator : public TimeDependentOperator
{
private:
   
   GridFunction *BGF, *EGF;
   FiniteElementSpace *EFESpace, *BFESpace;
   Mesh *mesh;
   Vector *oneB, *oneE;
   int bNbrDof, eNbrDof;
   real_t sourcePortArea, loadPortArea;
   Vector *zero3D;
   Vector *zDirVec;
   VectorConstantCoefficient *zDirCoeff, *zero3DCoeff;
   PWVectorCoefficient *jSrcCoeff, *jLoadCoeff;


   BilinearForm *ME, *MB;
   Vector *scaleMB, *scaleME;
   MixedBilinearForm  *M1, *M2, *M3;
   Operator *M6;
   LinearForm *M4, *M5;
   Vector *POUT, *PIN;
   real_t areaGground, areaTrace;
   Vector *oneIn, *oneOut;
   real_t Js, Jl; 
   Vector *bRhs, *eRhs, *bLhs, *eLhs;
   mfem::GMRESSolver *solver = nullptr;
   Vector previousK;
   bool havePreviousK = false;

   ComputeVoltage *voltageInput, *voltageOutput;

   Array<int> *rowBlockOffsets, *colBlockOffsets;
   BlockOperator *ML, *MR;

   Vector *RHS, *RHSe;
   LhsOperator *lhsOp;

   PCBPreconditioner  *preconditioner;

  
public:
   PCBTraceOperator(GridFunction *BGF_, GridFunction *EGF_)
      : TimeDependentOperator(BGF_->Size() + EGF_->Size(), 0.0), BGF(BGF_), EGF(EGF_)
   {
         BFESpace = BGF_->FESpace();
         EFESpace = EGF_->FESpace();
         mesh = BFESpace->GetMesh();
         bNbrDof = BFESpace->GetVSize();
         eNbrDof = EFESpace->GetVSize();
         oneB = new Vector(bNbrDof); *oneB = 1.0;
         oneE = new Vector(eNbrDof); *oneE = 1.0;
         sourcePortArea = ComputeArea(*mesh, "source_port_top");
         loadPortArea = ComputeArea(*mesh, "load_port_top");
         zero3D = new Vector(3); *zero3D = 0.0;

         bRhs = new Vector(bNbrDof);
         eRhs = new Vector(eNbrDof);
         bLhs = new Vector(bNbrDof);
         eLhs = new Vector(eNbrDof);
                 
//
// prepare the various coefficients.
//
      ConstantCoefficient one(1.0), mOne(-1.0);
//
// permittivity.
//      
      Vector epsilon(BFESpace->GetMesh()->attributes.Max());
      epsilon = epsilon_;
      Array<int> &attrs = mesh->attribute_sets.GetAttributeSet("dielectric");
      MFEM_VERIFY(attrs.Size() == 1, "dielectric attribute set must have one attribute");
      epsilon[attrs[0] - 1] = 4.0*epsilon_; // dielectric permittivity.
      PWConstCoefficient PWCCEpsilon(epsilon);
//
// conductivity.
//
      Vector minusSigma(BFESpace->GetMesh()->attributes.Max());
      minusSigma = 0.0;

      attrs = mesh->attribute_sets.GetAttributeSet("trace");
      MFEM_VERIFY(attrs.Size() == 1, "trace attribute set must have one attribute");
      minusSigma[attrs[0]-1] = - sigma_;

      attrs = mesh->attribute_sets.GetAttributeSet("ground");
      MFEM_VERIFY(attrs.Size() == 1, "ground attribute set must have one attribute");
      minusSigma[attrs[0]-1] = - sigma_;

      attrs = mesh->attribute_sets.GetAttributeSet("source_port");
      MFEM_VERIFY(attrs.Size() == 1, "source_port attribute set must have one attribute");
      minusSigma[attrs[0]-1] = 0.0; //- sigma_; 

      attrs = mesh->attribute_sets.GetAttributeSet("load_port");
      MFEM_VERIFY(attrs.Size() == 1, "load_port attribute set must have one attribute");
      minusSigma[attrs[0]-1] = - sigma_;

      attrs = mesh->attribute_sets.GetAttributeSet("dielectric");
      MFEM_VERIFY(attrs.Size() == 1, "dielectric attribute set must have one attribute");
      minusSigma[attrs[0]-1] = 0.0;

      PWConstCoefficient PWCCMinusSigma(minusSigma);
//
// permeability.
//
      ConstantCoefficient CCOneOverMu(1.0/mu_);



zDirVec = new Vector(3); *zDirVec = 0.0; (*zDirVec)[2] = 1.0;   // z direction
zDirCoeff = new VectorConstantCoefficient(*zDirVec);

zero3DCoeff = new VectorConstantCoefficient(*zero3D);

jSrcCoeff = new PWVectorCoefficient(3);

int max_attr = mesh->attributes.Max();

for (int attr = 1; attr <= max_attr; attr++)
{
    jSrcCoeff->UpdateCoefficient(attr, *zero3DCoeff);
}

Array<int> &attrs_src = BFESpace->GetMesh()->attribute_sets.GetAttributeSet("source_port");

for (int i = 0; i < attrs_src.Size(); i++)
{
    jSrcCoeff->UpdateCoefficient(attrs_src[i], *zDirCoeff);     
}


jLoadCoeff = new PWVectorCoefficient(3);

for (int attr = 1; attr <= max_attr; attr++)
{
    jLoadCoeff->UpdateCoefficient(attr, *zero3DCoeff);
}

     
      //
      // Define the bilinear forms.
      //
            
      MB = new BilinearForm(BFESpace);
      MB->AddDomainIntegrator(new VectorFEMassIntegrator(one));
      MB->Assemble();
      MB->Finalize();
      MyPrintFile(MB, printMatrix, "out/MB.txt");

      ME = new BilinearForm(EFESpace);
      ME->AddDomainIntegrator(new VectorFEMassIntegrator(PWCCEpsilon));
      ME->Assemble();
      ME->Finalize();
      MyPrintFile(ME, printMatrix, "out/ME.txt");
      
      M1 = new MixedBilinearForm(EFESpace, BFESpace);
      M1->AddDomainIntegrator(new MixedVectorCurlIntegrator(mOne));
      M1->Assemble();
      M1->Finalize();
      MyPrintFile(M1, printMatrix, "out/M1.txt");


      M2 = new MixedBilinearForm(BFESpace, EFESpace);
      M2->AddDomainIntegrator(new MixedVectorWeakCurlIntegrator(CCOneOverMu));
      M2->Assemble();
      M2->Finalize();
      MyPrintFile(M2, printMatrix, "out/M2.txt");

      
      M3 = new MixedBilinearForm(EFESpace, EFESpace);
      M3->AddDomainIntegrator(new MixedVectorMassIntegrator(PWCCMinusSigma));
      M3->Assemble();
      M3->Finalize();
      MyPrintFile(M3, printMatrix, "out/M3.txt");

      M4 = new LinearForm(EFESpace);
      M4->AddDomainIntegrator(new VectorFEDomainLFIntegrator(*jSrcCoeff));
      M4->Assemble();
      MyPrintFile(M4, printMatrix, "out/M4.txt");

      M5 = new LinearForm(EFESpace);
      M5->AddDomainIntegrator(new VectorFEDomainLFIntegrator(*jLoadCoeff));
      M5->Assemble();
      MyPrintFile(M5, printMatrix, "out/M5.txt");

      //
      // Compute scaling vector for MB and ME.
      //

      scaleMB = new Vector(MB->Height());
      for (int i = 0; i < MB->Height(); i++) 
      {
         mfem::Array<int> cols;
         mfem::Vector values;
         MB->SpMat().GetRow(i, cols, values); // Extract active entries of row i
         (*scaleMB)(i) = values.Norml1(); 
      }

      // Invert the norms to get scaling factors (handle division by zero safely)
      for (int i = 0; i < scaleMB->Size(); i++) 
      {
         (*scaleMB)(i) = ((*scaleMB)(i) > 1e-15) ? (1.0 / (*scaleMB)(i)) : 0.0;
      }


      scaleME = new Vector(ME->Height());
      for (int i = 0; i < ME->Height(); i++) 
      {
         mfem::Array<int> cols;
         mfem::Vector values;
         ME->SpMat().GetRow(i, cols, values); // Extract active entries of row i
         (*scaleME)(i) = values.Norml1(); 
      }

      // Invert the norms to get scaling factors (handle division by zero safely)
      for (int i = 0; i < scaleME->Size(); i++) 
      {
         (*scaleME)(i) = ((*scaleME)(i) > 1e-15) ? (1.0 / (*scaleME)(i)) : 0.0;
      }

      real_t kB =
      std::sqrt(mu_ * epsilon_); // reference medium

      voltageInput = new ComputeVoltage(*EGF, "plane_vin");
      voltageOutput = new ComputeVoltage(*EGF, "plane_vout");

      //
      // Define the operator M6 that includes the outer product contributions.
      // Which operates on the E-field vector.
      // The operator is square.
      //

      M6 = new m6Operator(M3->Height(), M3->Width(), &(M3->SpMat()), M4, M5, voltageInput, voltageOutput, sourcePortArea, loadPortArea);
      
      //
      // Implement the BlockOperator for the implicit solve.
      //
      rowBlockOffsets = new Array<int>(3);
      (*rowBlockOffsets)[0]=0;
      (*rowBlockOffsets)[1]=MB->Height(); 
      (*rowBlockOffsets)[2]=ME->Height(); 
      rowBlockOffsets->PartialSum();
      MyPrintFile(rowBlockOffsets, printMatrix, "out/rowBlockOffsets.txt" );
       
      colBlockOffsets = new Array<int>(3);
      (*colBlockOffsets)[0]=0;
      (*colBlockOffsets)[1]=MB->Width(); 
      (*colBlockOffsets)[2]=ME->Width(); 
      colBlockOffsets->PartialSum();
      MyPrintFile(colBlockOffsets, printMatrix, "out/colBlockOffsets.txt" );

   // Build the lhsOp operator, insert each block.
   // row 0 ...
      ML = new BlockOperator(*rowBlockOffsets, *colBlockOffsets);
      ML->SetBlock(0, 0, MB);
      ML->SetBlock(1, 1, ME);
     // MyPrintFile(lhsOp, printMatrix, "out/lhsOp.txt" );

 // Build the rhsOp operator, insert each block.
   // row 0 ...
      MR = new BlockOperator(*rowBlockOffsets, *colBlockOffsets);
      kB = 1.0;
      MR->SetBlock(0, 1, M1, 1.0/kB);
      MR->SetBlock(1, 0, M2, kB);
      MR->SetBlock(1, 1, M6);
      // MyPrintFile(rhsOp, printMatrix, "out/rhsOp.txt" );

      RHS = new Vector(MR->Height());
      RHSe = new Vector(*RHS, bNbrDof, eNbrDof);

      lhsOp = new LhsOperator(ML, MR, deltaT);

      

    preconditioner =
    new PCBPreconditioner(
        *MB,
        *ME,
        *M3,
        *rowBlockOffsets);

preconditioner->SetDeltaT(deltaT);

solver = new mfem::GMRESSolver;

solver->SetOperator(*lhsOp);
solver->SetPreconditioner(*preconditioner);

solver->SetRelTol(1.0e-8);
solver->SetAbsTol(1.0e-8);
solver->SetMaxIter(1000);
solver->SetKDim(200);
solver->SetPrintLevel(1);
solver->iterative_mode = true;

previousK.SetSize(lhsOp->Height());
previousK = 0.0;


Vector diagB(MB->Height());
Vector diagE(ME->Height());

MB->SpMat().GetDiag(diagB);
ME->SpMat().GetDiag(diagE);

cout << "MB diag min/max: "
     << diagB.Min() << " "
     << diagB.Max() << '\n';

cout << "ME diag min/max: "
     << diagE.Min() << " "
     << diagE.Max() << '\n';



   }



void ImplicitSolve(const mfem::real_t dt,
                   const mfem::Vector &x,
                   mfem::Vector &k) override
{
    lhsOp->SetDeltaT(dt);
    preconditioner->SetDeltaT(dt);

    /*
     * RHS = MR x.
     */
    MR->Mult(x, *RHS);

    /*
     * BackwardEulerSolver has already set GetTime() to t_{n+1}.
     */
    real_t source;

    source = 0.001 / sourcePortArea;

    RHSe->Add(source, *M4);

    /*
     * Zero is a safe initial guess unless iterative_mode is
     * deliberately enabled.
     */
    //k = 0.0;

    if (havePreviousK)
   {
    k = previousK;
   }
   else
   {
      k = 0.0;
   }

    solver->Mult(*RHS, k);


   if (solver->GetConverged())
   {
      previousK = k;
      havePreviousK = true;
   }

    std::cout
        << "Outer iterations = "
        << solver->GetNumIterations()
        << ", residual = "
        << solver->GetFinalNorm()
        << ", converged = "
        << solver->GetConverged()
        << '\n';

    MFEM_VERIFY(solver->GetConverged(),
                "Outer solver failed to converge.");
}
};
      
int main(int argc, char *argv[])
{
   
   // 2. Enable hardware devices such as GPUs, and programming models such as
   //    CUDA, occ::, RAJA and OpenMP based on command line options.
   Device device("cpu");
   device.Print();
   MemoryType mt = device.GetMemoryType();


   //
   // CParse the command arguments.
   //  
   
   OptionsParser args(argc, argv);
   
   args.AddOption(&Rs, "-Rs", "--source-impedance",
                  "Source impedance [Ohm].");
   args.AddOption(&Rl, "-Rl", "--load-impedance",
                  "Load impedance [Ohm].");
   args.AddOption(&order, "-o", "--order",
                  "Finite element order (polynomial degree).");
   args.AddOption(&deltaT, "-dt", "--deltaT",
                  "DeltaT.");
   args.AddOption(&endTime, "-et", "--endTime",
                  "endTime: Simulation time.");
   args.AddOption(&printMatrix, "-prm", "--printmatrix", "-dnprm", "--donotprintmatrix",
                  "Print of not the matrix.");
   args.AddOption(&functionIndex, "-fi", "--functionIndex",
                  "0-gaussian pulse, 1-step 2-sine");
   args.AddOption(&fp1, "-fp1", "--functionparam1",
                  "parameter #1 for source function");
   args.AddOption(&fp2, "-fp2", "--functionparam2",
                  "parameter #2 for source function");
   args.AddOption(&vis, "-vis", "--visualisation",
                  "0-no visualisation, 1-GLVIS 2-gnuplot");
   args.AddOption(&testComputeVoltageClass, "-tcvc", "--tcvc", "-notcvc", "--notcvc",
                  "Test Compute Voltage Class.");
   args.AddOption(&testOuterProduct, "-top", "--top", "-notop", "--notop",
                  "Test Outer Product function.");
      

                  
                 
   args.Parse();

   if (!args.Good())
   {
      args.PrintUsage(cout);
      return 1;
   }
   args.PrintOptions(cout);

   //
   // Clean the output directory.
   //   
    system("rm -f out/*");
    

   // 2. Read the mesh from the given mesh file, and refine once uniformly.
   Mesh mesh(mesh_file);
   assert(mesh.Dimension()==3); //this software works only for dimension 3.
   mesh.PrintInfo();
   MyPrintFile(&mesh, printMatrix, "out/meshprint.txt");
   
   //
   // Create the finite element space,
   //
   MFEM_VERIFY(order>=2, "order smaller than two");
   ND_FECollection *EFEC;
   EFEC = new ND_FECollection(order, 3);
   FiniteElementSpace *EFESpace;
   EFESpace = new FiniteElementSpace(&mesh, EFEC);
   int eNbrDof = EFESpace->GetVSize(); 
   cout << eNbrDof << " E-field degree of freedom\n";   

   RT_FECollection *BFEC;
   BFEC = new RT_FECollection(order-1, 3);
   FiniteElementSpace *BFESpace;
   BFESpace = new FiniteElementSpace(&mesh, BFEC);
   int bNbrDof = BFESpace->GetVSize(); 
   cout << bNbrDof << " B-field degree of freedom\n";   

MFEM_VERIFY(EFESpace->GetVSize() == EFESpace->GetTrueVSize(),
            "Current implementation assumes VSize == TrueVSize");

MFEM_VERIFY(BFESpace->GetVSize() == BFESpace->GetTrueVSize(),
            "Current implementation assumes VSize == TrueVSize");

   //
   //prepare the unknow U vector [B E]^T and GridFunction for B and E.
   //
   Vector U(bNbrDof + eNbrDof);
   U = 0.0;
   
   GridFunction *BGF, *EGF;
   EGF = new GridFunction(EFESpace);
   BGF = new GridFunction(BFESpace);
   // rebuild BGF and EGF from U.
   BGF->MakeRef(BFESpace, U, 0);
   EGF->MakeRef(EFESpace, U, bNbrDof);
      
   //
   // Time step loops
   //
   PCBTraceOperator *traceOp;
   traceOp = new PCBTraceOperator(BGF, EGF);
      
   Vector sourceFunctionVector(endTime/deltaT + 1);
   sourceFunctionVector=0.0;
   int sourceFunctionCounter = 0;
   Vector Zero(3);
   Zero=0.0;

   int plotCount = 1; //do not plot at time=0.
   int nbrOfPlot = 10;
   double plotTimeInterval = endTime/nbrOfPlot;
   real_t time = 0.0;
   
   BackwardEulerSolver solver;
   solver.Init(*traceOp);

   ComputeVoltage *voltageInput, *voltageOutput;
   voltageInput = new ComputeVoltage(*EGF, "plane_vin");
   voltageOutput = new ComputeVoltage(*EGF, "plane_vout");

   cout << traceOp->GetTime() << " traceOp->GetTime()\n";
   cout << voltageInput->GetVoltage() << " voltageInput->GetVoltage()\n";
   cout << voltageOutput->GetVoltage() << " voltageOutput->GetVoltage()\n";
   cout << BGF->Max() << " BGF->Max()\n";
   cout << EGF->Max() << " EGF->Max()\n";
   cout << "\n";

   while(1)
   {
      //Save in a Vector for testing SourceFunction.
      if(sourceFunctionCounter<sourceFunctionVector.Size())
      {
         sourceFunctionVector[sourceFunctionCounter++] = SourceFunction(Zero, time);  
      }

      solver.Step(U, time,  deltaT);
      
      cout << traceOp->GetTime() << " traceOp->GetTime()\n";
      cout << voltageInput->GetVoltage() << " voltageInput->GetVoltage()\n";
      cout << voltageOutput->GetVoltage() << " voltageOutput->GetVoltage()\n";
      cout << BGF->Max() << " BGF->Max()\n";
      cout << EGF->Max() << " EGF->Max()\n";
      cout << "\n";
      
      //getchar();


      
      if(time/plotTimeInterval > 1.0*plotCount)
      {
         Glvis(&mesh, EGF, "EGF", 8, "keys 'caRR'" );
         Glvis(&mesh, BGF, "BGF", 8, "keys 'caRR'" );
         
        
         plotCount++;
         
        
      }
      if (time>endTime) break;

   }

      //  if(vis==2) ClosePlot5x2(gnuplotPipe);

         delete BGF;
         delete EGF;
      
         MyPrintFile(&sourceFunctionVector, printMatrix, "out/sourcefunction.txt" );
   
   return 0;
}
