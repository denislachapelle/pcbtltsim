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
#include "schurprec.hpp"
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
real_t deltaT = 0.01e-9;  //time stepping delta.
real_t endTime = 10e-9;

int order = 2;    // basis functions order.

   
// source and load impedance.
real_t Rs = 50.0;    // source impedance.
real_t Rl = 50.0;    // load impedance.

int functionIndex=0;    // select the source function.

int vis = 2; //glvis or gnuplot.

real_t fp1=NAN, fp2=NAN;   //source function parameters.

real_t mu_ = 1.256637061E-6;        //permeability, air and copper.
real_t epsilon_ = 8.8541878188E-12; //permittivity air and copper
real_t sigma_ = 59.59E6;            //copper conductivity at 20C.

const real_t BScaling = sqrt(mu_ * 4.0 * epsilon_)/75.0;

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
      return - InnerProduct(*lf, *eField) / width;
   }

   LinearForm *GetLinearForm() { return lf; }
   real_t GetWidth() { return width; }
};

class m6Operator : public Operator
{
private:
   SparseMatrix *M3, *MABC;
   LinearForm *M4, *M5, *voltageInputLF, *voltageOutputLF;
   ComputeVoltage *voltageInput, *voltageOutput;
   real_t sourcePortArea, loadPortArea;
   real_t voltageInputWidth, voltageOutputWidth;

public:
    m6Operator(int height_, int width_, SparseMatrix *M3_, SparseMatrix *MABC_,
                 LinearForm *M4_, LinearForm *M5_,
                 ComputeVoltage *voltageInput_, ComputeVoltage *voltageOutput_,
                 real_t sourcePortArea_, real_t loadPortArea_)
        : Operator(height_, width_), M3(M3_), MABC(MABC_), M4(M4_), M5(M5_),
          voltageInput(voltageInput_), voltageOutput(voltageOutput_), sourcePortArea(sourcePortArea_), loadPortArea(loadPortArea_)
    {
        voltageInputWidth = voltageInput->GetWidth();
        voltageOutputWidth = voltageOutput->GetWidth();
        voltageInputLF = voltageInput->GetLinearForm();
        voltageOutputLF = voltageOutput->GetLinearForm();
    }

   virtual void Mult(const Vector &x, Vector &y) const override
   {
      MFEM_VERIFY(x.Size() == Width(), "Input vector size mismatch");
      MFEM_VERIFY(y.Size() == Height(), "Output vector size mismatch");

      // Conductive loss plus first-order absorbing boundary loss:
      // M6 E = M3 E - MABC E.
      M3->Mult(x, y);
      MABC->AddMult(x, y, -1.0);
   }

   virtual void AddMult(const Vector &x, Vector &y, const real_t a) const override
   {
      MFEM_VERIFY(x.Size() == Width(), "Input vector size mismatch");
      MFEM_VERIFY(y.Size() == Height(), "Output vector size mismatch");

      // y += a (M3 - MABC) x.
      M3->AddMult(x, y, a);
      MABC->AddMult(x, y, -a);
   }
}; // End of m6Operator class.


class lhs11Operator : public Operator
{
   private:
   BilinearForm *ME;
   Operator *M6;
   real_t dt;
   public:
   lhs11Operator(BilinearForm *ME_, Operator *M6_, real_t dt_) :
   Operator(ME_->Height(), ME_->Width()), ME(ME_), M6(M6_), dt(dt_)
   {

   }

   void SetDeltaT(real_t dt_)
   {
      dt = dt_;
   }


   virtual void Mult(const Vector &x, Vector &y) const override
   {
      y = 0.0;
      M6->AddMult(x, y, -dt);
      ME->AddMult(x, y);
   }
};  // end of class lhs11Operator.


class LhsOperator : public BlockOperator
{
    private:
        BlockOperator *ML, *MR;
        lhs11Operator *lhs11;
        real_t dt = 0.0;

    public:
        LhsOperator(BlockOperator *ML_, BlockOperator *MR_, lhs11Operator *lhs11_)
            : BlockOperator(ML_->RowOffsets(), ML_->ColOffsets()), ML(ML_), MR(MR_), lhs11(lhs11_)
        {
             
        }

   void SetDeltaT(real_t dt_)
   {
      if(abs(dt - dt_) > 1e-15 || dt == 0.0)
      {
         dt = dt_;

         this->SetBlock(0, 0, &(ML->GetBlock(0, 0)), ML->GetBlockCoef(0, 0));

         this->SetBlock(0, 1, &(MR->GetBlock(0, 1)), -dt);

         this->SetBlock(1, 0, &(MR->GetBlock(1, 0)), -dt);

         lhs11->SetDeltaT(dt);
         this->SetBlock(1, 1, lhs11);
      }
      
   }
/*
   virtual void Mult(const Vector &x, Vector &y) const
   {
      MFEM_VERIFY(x.Size() == Width(), "Input vector size mismatch");
      MFEM_VERIFY(y.Size() == Height(), "Output vector size mismatch");

      this->Mult(x, y);
   }
*/
};   //End of class LhsOperator;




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


   BilinearForm *ME, *MB, *MABC;
   Vector *scaleMB, *scaleME;
   MixedBilinearForm  *M1, *M2, *M3;
   Operator *M6;
   LinearForm *M4, *M5;
   Vector *POUT, *PIN;
   real_t areaGground, areaTrace;
   Vector *oneIn, *oneOut;
   real_t Js, Jl; 
   Vector *bRhs, *eRhs, *bLhs, *eLhs;
   mfem::FGMRESSolver *solver = nullptr;
   Vector previousK;
   bool havePreviousK = false;

   ComputeVoltage *voltageInput, *voltageOutput;

   Array<int> *rowBlockOffsets, *colBlockOffsets;
   BlockOperator *ML, *MR;

   Vector *RHS, *RHSe;
   LhsOperator *lhsOp;

   SchurPreconditioner  *preconditioner;

   BlockDiagonalPreconditioner *BDP;
   DSmoother *sm00, *sm11;

   SparseMatrix *Dapprox;

  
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

         lhs11Operator *lhs11;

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
      Array<int> &attrsDielectric = mesh->attribute_sets.GetAttributeSet("dielectric");
      MFEM_VERIFY(attrsDielectric.Size() == 1, "dielectric attribute set must have one attribute");
      epsilon[attrsDielectric[0] - 1] = 4.0*epsilon_; // dielectric permittivity.
      PWConstCoefficient PWCCEpsilon(epsilon);



//
// conductivity.
//
      Vector minusSigma(BFESpace->GetMesh()->attributes.Max());
      minusSigma = 0.0;

      Array<int> &attrsTrace = mesh->attribute_sets.GetAttributeSet("trace");
      MFEM_VERIFY(attrsTrace.Size() == 1, "trace attribute set must have one attribute");
      minusSigma[attrsTrace[0]-1] = - sigma_;

      Array<int> &attrsGround = mesh->attribute_sets.GetAttributeSet("ground");
      MFEM_VERIFY(attrsGround.Size() == 1, "ground attribute set must have one attribute");
      minusSigma[attrsGround[0]-1] = - sigma_;

      Array<int> &attrsSource_port = mesh->attribute_sets.GetAttributeSet("source_port");
      MFEM_VERIFY(attrsSource_port.Size() == 1, "source_port attribute set must have one attribute");
      minusSigma[attrsSource_port[0]-1] = 0.0; //- sigma_; 

      Array<int> &attrsLoad_port = mesh->attribute_sets.GetAttributeSet("load_port");
      MFEM_VERIFY(attrsLoad_port.Size() == 1, "load_port attribute set must have one attribute");
      minusSigma[attrsLoad_port[0]-1] = - sigma_;

      MFEM_VERIFY(attrsDielectric.Size() == 1, "dielectric attribute set must have one attribute");
      minusSigma[attrsDielectric[0]-1] = 0.0;



      

      PWConstCoefficient PWCCMinusSigma(minusSigma);



//
// permeability.
//
      ConstantCoefficient CCOneOverMu(BScaling * 1.0/mu_);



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
            
      ConstantCoefficient BScalingCoeff(BScaling);
      MB = new BilinearForm(BFESpace);
      MB->AddDomainIntegrator(new VectorFEMassIntegrator(BScalingCoeff));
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

      // First-order Silver-Mueller absorbing boundary condition on the
      // boundary attribute set named "air_boundary":
      //
      //     n x H = -Y_air E_t,   Y_air = sqrt(epsilon_air / mu_air).
      //
      // In ME dE/dt = ... + M3 E - MABC E, this is a dissipative loss.
      Array<int> &abc_attrs =
         mesh->bdr_attribute_sets.GetAttributeSet("air_boundary");
      MFEM_VERIFY(abc_attrs.Size() > 0,
                  "Missing or empty boundary attribute set 'air_boundary'.");

      Array<int> abc_marker =
         mesh->bdr_attribute_sets.GetAttributeSetMarker("air_boundary");
      ConstantCoefficient airAdmittance(std::sqrt(epsilon_ / mu_));

      MABC = new BilinearForm(EFESpace);
      MABC->AddBoundaryIntegrator(new VectorFEMassIntegrator(airAdmittance), abc_marker);
      MABC->Assemble();
      MABC->Finalize();
      MyPrintFile(MABC, printMatrix, "out/MABC.txt");

      // Lower-right Backward Euler block:
      // D = ME - dt*(M3 - MABC) = ME - dt*M3 + dt*MABC.
      SparseMatrix *DwithoutABC =
         Add(1.0, ME->SpMat(), -deltaT, M3->SpMat());
      Dapprox = Add(1.0, *DwithoutABC, deltaT, MABC->SpMat());
      delete DwithoutABC;

      M4 = new LinearForm(EFESpace);
      M4->AddDomainIntegrator(new VectorFEDomainLFIntegrator(*jSrcCoeff));
      M4->Assemble();
      MyPrintFile(M4, printMatrix, "out/M4.txt");

      M5 = new LinearForm(EFESpace);
      M5->AddDomainIntegrator(new VectorFEDomainLFIntegrator(*jLoadCoeff));
      M5->Assemble();
      MyPrintFile(M5, printMatrix, "out/M5.txt");

      voltageInput = new ComputeVoltage(*EGF, "plane_vin");
      voltageOutput = new ComputeVoltage(*EGF, "plane_vout");

      //
      // Define the operator M6 that includes the outer product contributions.
      // Which operates on the E-field vector.
      // The operator is square.
      //

      M6 = new m6Operator(M3->Height(), M3->Width(),
                           &(M3->SpMat()), &(MABC->SpMat()),
                           M4, M5, voltageInput, voltageOutput,
                           sourcePortArea, loadPortArea);
      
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
      MR->SetBlock(0, 1, M1);
      MR->SetBlock(1, 0, M2);
      MR->SetBlock(1, 1, M6);
      // MyPrintFile(rhsOp, printMatrix, "out/rhsOp.txt" );

      RHS = new Vector(MR->Height());
      RHSe = new Vector(*RHS, bNbrDof, eNbrDof);

      lhs11 = new lhs11Operator(ME, M6, deltaT);

      lhsOp = new LhsOperator(ML, MR, lhs11);
      lhsOp->SetDeltaT(deltaT);
    
      

     preconditioner = new SchurPreconditioner(*lhsOp, MB->SpMat(), *Dapprox);

     BDP = new BlockDiagonalPreconditioner(*rowBlockOffsets);
     sm00 = new DSmoother(MB->SpMat(), 1, 1, 10);
     sm11 = new DSmoother(*Dapprox, 1, 1, 10);
     BDP->SetDiagonalBlock(0, sm00);
     BDP->SetDiagonalBlock(1, sm11);


      solver = new mfem::FGMRESSolver;

      solver->SetOperator(*lhsOp);
      solver->SetPreconditioner(*preconditioner);

      solver->SetRelTol(0);
      solver->SetAbsTol(1.0e-10);
      solver->SetMaxIter(1000);
      solver->SetKDim(200);
      solver->SetPrintLevel(1);
      solver->iterative_mode = true;


      // Zero is a initial guess, while next steps it is previousK.
      previousK.SetSize(lhsOp->Height());
      previousK = 0.0;


   }



void ImplicitSolve(const mfem::real_t dt,
                   const mfem::Vector &x,
                   mfem::Vector &k) override
{
    lhsOp->SetDeltaT(dt);
   

    // RHS = MR x.
    MR->Mult(x, *RHS);

    const real_t tau = 100e-12;
const real_t current =
    1.0 - std::exp(-(GetTime() + dt) / tau);

const real_t source = current / sourcePortArea;

    RHSe->Add(-source, *M4);

    k = previousK;
    k=0.0;
   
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
   //mesh.UniformRefinement();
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

   std::time_t now = std::time(nullptr);
   std::tm *lt = std::localtime(&now);

   char filename[100];
   std::strftime(filename,
              sizeof(filename),
              "output_%Y%m%d_%H%M%S.txt",
              lt);

   std::ofstream file(filename);

    if (!file)
    {
        std::cerr << "Could not open output.txt\n";
        return 1;
    }

   cout << traceOp->GetTime() << " traceOp->GetTime()\n";
   cout << voltageInput->GetVoltage() << " voltageInput->GetVoltage()\n";
   cout << voltageOutput->GetVoltage() << " voltageOutput->GetVoltage()\n";
   cout << BGF->Max() << " BGF->Max()\n";
   cout << EGF->Max() << " EGF->Max()\n";
   cout << "\n";

   file << traceOp->GetTime() << ", " << voltageInput->GetVoltage() << ", " << voltageOutput->GetVoltage() << endl;

   mfem::StopWatch timer;

   while(1)
   {
      //Save in a Vector for testing SourceFunction.
      if(sourceFunctionCounter<sourceFunctionVector.Size())
      {
         sourceFunctionVector[sourceFunctionCounter++] = SourceFunction(Zero, time);  
      }

      timer.Clear();
      timer.Start();
      solver.Step(U, time,  deltaT);
      timer.Stop();

      cout << traceOp->GetTime() << " traceOp->GetTime()\n";
      cout << voltageInput->GetVoltage() << " voltageInput->GetVoltage()\n";
      cout << voltageOutput->GetVoltage() << " voltageOutput->GetVoltage()\n";
      cout << BGF->Max() << " BGF->Max()\n";
      cout << EGF->Max() << " EGF->Max()\n";
      cout << timer.RealTime() << " RealTime()\n";
      cout << "\n";


   file << traceOp->GetTime() << ", " 
        << voltageInput->GetVoltage() << ", " 
        << voltageOutput->GetVoltage() << ", " 
        << timer.RealTime() << endl;

      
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
