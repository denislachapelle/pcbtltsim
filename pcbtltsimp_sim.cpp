//==============================================================================
//  pcbtltsimp.cpp
//==============================================================================
// Parallel 3D transient PCB trace simulation using MFEM, MPI and hypre.
//
// The time-dependent state is stored on parallel true DOFs. ParGridFunction
// objects are updated from that state after each time step for measurements and
// visualization.
//==============================================================================

#include <mfem.hpp>

#include "mytoolsp.hpp"
#include "schurprecp.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>

using namespace mfem;
using namespace std;

namespace
{

string mesh_file = "trace-2.msh";
bool printMatrix = false;
real_t deltaT = 0.01e-9;
real_t endTime = 10e-9;
int order = 2;
int vis = 2;

real_t Rs = 50.0;
real_t Rl = 50.0;

int functionIndex = 1;
real_t fp1 = NAN;
real_t fp2 = NAN;

real_t mu_ = 1.256637061E-6;
real_t epsilon_ = 8.8541878188E-12;
real_t sigma_ = 59.59E6;

const real_t BScaling = std::sqrt(mu_ * 4.0 * epsilon_) / 75.0;

real_t SourceFunctionGaussianPulse(real_t t)
{
   // Gaussian pulse of width tw centered at tc, tapered to zero at 2*tc.
   const real_t tw = std::isnan(fp1) ? 50e-9 : fp1;
   const real_t tc = std::isnan(fp2) ? 100e-9 : fp2;
   if (t >= 2.0 * tc) { return 0.0; }
   return 4.0 * t / (2.0 * tc) * (1.0 - t / (2.0 * tc)) *
          std::exp(-std::pow((t - tc) / tw, 2.0));
}

real_t SourceFunctionStep(real_t t)
{
   const real_t tau = std::isnan(fp1) ? 200e-12 : fp1;
   return 1.0 - std::exp(-t / tau);
}

real_t SourceFunctionSine(real_t t)
{
   const real_t frequency = std::isnan(fp1) ? 200e6 : fp1;
   return std::sin(2.0 * std::acos(-1.0) * frequency * t);
}

real_t SourceFunction(real_t t)
{
   switch (functionIndex)
   {
      case 0: return SourceFunctionGaussianPulse(t);
      case 1: return SourceFunctionStep(t);
      case 2: return SourceFunctionSine(t);
      default: MFEM_ABORT("functionIndex must be 0, 1, or 2");
   }
   return 0.0;
}

real_t ComputeAreaP(ParMesh &mesh, const std::string &name)
{
   H1_FECollection fec(1, mesh.Dimension());
   ParFiniteElementSpace fes(&mesh, &fec);

   ConstantCoefficient one(1.0);
   ParLinearForm area_lf(&fes);
   Array<int> marker = mesh.bdr_attribute_sets.GetAttributeSetMarker(name);
   area_lf.AddBoundaryIntegrator(new BoundaryLFIntegrator(one), marker);
   area_lf.Assemble();

   ParGridFunction ones(&fes);
   ones = 1.0;

   // ParLinearForm::operator()(ParGridFunction) performs the MPI reduction.
   return area_lf(ones);
}

struct PlaneGeometry
{
   real_t width;
   real_t normalPolarity;
};

PlaneGeometry GetPlaneGeometry(ParMesh &mesh, const Array<int> &marker)
{
   real_t localYMin = std::numeric_limits<real_t>::max();
   real_t localYMax = -std::numeric_limits<real_t>::max();
   real_t localNormalX = 0.0;
   Array<int> vertices;

   for (int be = 0; be < mesh.GetNBE(); be++)
   {
      const int attribute = mesh.GetBdrAttribute(be);
      if (!marker[attribute - 1]) { continue; }

      ElementTransformation *transformation =
         mesh.GetBdrElementTransformation(be);
      transformation->SetIntPoint(
         &Geometries.GetCenter(transformation->GetGeometryType()));
      Vector normal(3);
      CalcOrtho(transformation->Jacobian(), normal);
      localNormalX += normal(0);

      mesh.GetBdrElementVertices(be, vertices);
      for (int vertex : vertices)
      {
         const real_t y = mesh.GetVertex(vertex)[1];
         localYMin = std::min(localYMin, y);
         localYMax = std::max(localYMax, y);
      }
   }

   MPI_Comm comm = mesh.GetComm();
   real_t globalYMin;
   real_t globalYMax;
   real_t globalNormalX;
   MPI_Allreduce(&localYMin, &globalYMin, 1,
                 MPITypeMap<real_t>::mpi_type, MPI_MIN, comm);
   MPI_Allreduce(&localYMax, &globalYMax, 1,
                 MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);
   MPI_Allreduce(&localNormalX, &globalNormalX, 1,
                 MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);

   const real_t width = globalYMax - globalYMin;
   MFEM_VERIFY(width > 0.0, "Voltage plane has zero width.");
   MFEM_VERIFY(std::abs(globalNormalX) > 0.0,
               "Voltage plane normal has zero x component.");
   return {width, globalNormalX > 0.0 ? 1.0 : -1.0};
}

class ComputeVoltageP
{
private:
   ParLinearForm lf;
   ParGridFunction &eField;
   Vector yDirection;
   std::unique_ptr<VectorConstantCoefficient> yDirectionCoefficient;
   real_t width;
   real_t normalPolarity;

public:
   ComputeVoltageP(ParGridFunction &eField_, const string &planeName_)
      : lf(eField_.ParFESpace()),
        eField(eField_),
        yDirection(3),
        yDirectionCoefficient(nullptr),
        width(0.0),
        normalPolarity(1.0)
   {
      yDirection = 0.0;
      yDirection(1) = 1.0;
      yDirectionCoefficient =
         std::make_unique<VectorConstantCoefficient>(yDirection);

      ParMesh *mesh = eField.ParFESpace()->GetParMesh();
      Array<int> marker =
         mesh->bdr_attribute_sets.GetAttributeSetMarker(planeName_);

      lf.AddBoundaryIntegrator(
         new VectorFEBoundaryTangentLFIntegrator(*yDirectionCoefficient),
         marker);
      lf.Assemble();

      const PlaneGeometry geometry = GetPlaneGeometry(*mesh, marker);
      width = geometry.width;
      normalPolarity = geometry.normalPolarity;
   }

   real_t GetVoltage() const
   {
      // ParLinearForm::operator() includes the global MPI sum.
      return -normalPolarity * lf(eField) / width;
   }

   real_t GetWidth() const { return width; }
};

class M6OperatorP : public Operator
{
private:
   MPI_Comm comm;
   const HypreParMatrix &Msigma;
   const HypreParMatrix &MABC;
   const Vector &LFL;
   const Vector &LFS;
   real_t loadFactor;
   real_t sourceResistanceFactor;

public:
   M6OperatorP(MPI_Comm comm_,
               const HypreParMatrix &Msigma_,
               const HypreParMatrix &MABC_,
               const Vector &LFL_,
               const Vector &LFS_,
               real_t Rl_,
               real_t loadPortArea,
               real_t Rs_,
               real_t sourcePortArea)
      : Operator(Msigma_.Height(), Msigma_.Width()),
        comm(comm_), Msigma(Msigma_), MABC(MABC_), LFL(LFL_), LFS(LFS_),
        loadFactor(1.0 / (Rl_ * loadPortArea * loadPortArea)),
        sourceResistanceFactor(1.0 / (Rs_ * sourcePortArea * sourcePortArea))
   {
   }

   void Mult(const Vector &x, Vector &y) const override
   {
      Msigma.Mult(x, y);
      MABC.AddMult(x, y, -1.0);

      real_t localIntegrals[2] = {LFL * x, LFS * x};
      real_t globalIntegrals[2];
      MPI_Allreduce(localIntegrals, globalIntegrals, 2,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      y.Add(-loadFactor * globalIntegrals[0], LFL);
      y.Add(-sourceResistanceFactor * globalIntegrals[1], LFS);
   }

   void AddMult(const Vector &x, Vector &y,
                const real_t a = 1.0) const override
   {
      Msigma.AddMult(x, y, a);
      MABC.AddMult(x, y, -a);

      real_t localIntegrals[2] = {LFL * x, LFS * x};
      real_t globalIntegrals[2];
      MPI_Allreduce(localIntegrals, globalIntegrals, 2,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      y.Add(-a * loadFactor * globalIntegrals[0], LFL);
      y.Add(-a * sourceResistanceFactor * globalIntegrals[1], LFS);
   }
};

class Lhs11OperatorP : public Operator
{
private:
   const HypreParMatrix &ME;
   const Operator &M6;
   real_t dt;

public:
   Lhs11OperatorP(const HypreParMatrix &ME_,
                  const Operator &M6_,
                  real_t dt_)
      : Operator(ME_.Height(), ME_.Width()), ME(ME_), M6(M6_), dt(dt_)
   {
   }

   void SetDeltaT(real_t dt_) { dt = dt_; }

   void Mult(const Vector &x, Vector &y) const override
   {
      ME.Mult(x, y);
      M6.AddMult(x, y, -dt);
   }
};

class LhsOperatorP : public BlockOperator
{
private:
   BlockOperator &ML;
   BlockOperator &MR;
   Lhs11OperatorP &lhs11;
   real_t dt;

public:
   LhsOperatorP(BlockOperator &ML_,
                BlockOperator &MR_,
                Lhs11OperatorP &lhs11_)
      : BlockOperator(ML_.RowOffsets(), ML_.ColOffsets()),
        ML(ML_), MR(MR_), lhs11(lhs11_), dt(-1.0)
   {
   }

   void SetDeltaT(real_t dt_)
   {
      if (dt == dt_) { return; }
      dt = dt_;

      SetBlock(0, 0, &ML.GetBlock(0, 0), ML.GetBlockCoef(0, 0));
      SetBlock(0, 1, &MR.GetBlock(0, 1), -dt);
      SetBlock(1, 0, &MR.GetBlock(1, 0), -dt);

      lhs11.SetDeltaT(dt);
      SetBlock(1, 1, &lhs11);
   }

   //The Mult is handle by the BlockOperator base class Mult.
};

class PCBTraceOperatorP : public TimeDependentOperator
{
private:
   MPI_Comm comm;
   int myid;

   ParMesh &mesh;
   ParFiniteElementSpace &BFESpace;
   ParFiniteElementSpace &EFESpace;
   ParGridFunction &BGF;
   ParGridFunction &EGF;

   int bTrueSize;
   int eTrueSize;
   real_t assembledDt;
   real_t sourcePortArea;

   Array<int> trueOffsets;

   std::unique_ptr<HypreParMatrix> MB;
   std::unique_ptr<HypreParMatrix> ME;
   std::unique_ptr<HypreParMatrix> CEB;
   std::unique_ptr<HypreParMatrix> CBE;
   std::unique_ptr<HypreParMatrix> Msigma;
   std::unique_ptr<HypreParMatrix> MABC;
   std::unique_ptr<HypreParMatrix> Dapprox;
   std::unique_ptr<HypreParVector> LFL;
   std::unique_ptr<HypreParVector> LFS;
   

   std::unique_ptr<M6OperatorP> M6;
   std::unique_ptr<Lhs11OperatorP> lhs11;
   std::unique_ptr<BlockOperator> ML;
   std::unique_ptr<BlockOperator> MR;
   std::unique_ptr<LhsOperatorP> lhsOp;

   Vector sourceTrue;
   std::unique_ptr<BlockVector> RHS;

   std::unique_ptr<SchurPreconditionerP> preconditioner;
   std::unique_ptr<FGMRESSolver> linearSolver;

   Vector previousK;
   bool havePreviousK = false;


public:
   PCBTraceOperatorP(MPI_Comm comm_,
                     ParFiniteElementSpace &BFESpace_,
                     ParFiniteElementSpace &EFESpace_,
                     ParGridFunction &BGF_,
                     ParGridFunction &EGF_,
                     real_t dt_)
      : TimeDependentOperator(BFESpace_.GetTrueVSize() +
                              EFESpace_.GetTrueVSize(), 0.0),
        comm(comm_),
        myid(0),
        mesh(*BFESpace_.GetParMesh()),
        BFESpace(BFESpace_),
        EFESpace(EFESpace_),
        BGF(BGF_),
        EGF(EGF_),
        bTrueSize(BFESpace_.GetTrueVSize()),
        eTrueSize(EFESpace_.GetTrueVSize()),
        assembledDt(dt_),
        sourcePortArea(0.0),
        trueOffsets(3),
        sourceTrue(eTrueSize),
        RHS(nullptr)
   {
      MPI_Comm_rank(comm, &myid);

      Array<int> &attrsDielectric = mesh.attribute_sets.GetAttributeSet("dielectric");
      Array<int> &attrsTrace = mesh.attribute_sets.GetAttributeSet("trace");
      Array<int> &attrsGround = mesh.attribute_sets.GetAttributeSet("ground");
      Array<int> &attrsSource = mesh.attribute_sets.GetAttributeSet("source_port");
      Array<int> &attrsLoad = mesh.attribute_sets.GetAttributeSet("load_port");
      Array<int> abcMarker = mesh.bdr_attribute_sets.GetAttributeSetMarker("air_boundary");
   
      MFEM_VERIFY(attrsDielectric.Size() == 1 &&
                  attrsTrace.Size() == 1 &&
                  attrsGround.Size() == 1 &&
                  attrsSource.Size() == 1 &&
                  attrsLoad.Size() == 1,
                  "dielectric, trace, ground and port sets must each have one "
                     "attribute.");

      trueOffsets[0] = 0;
      trueOffsets[1] = bTrueSize;
      trueOffsets[2] = eTrueSize;
      trueOffsets.PartialSum();
      RHS = std::make_unique<BlockVector>(trueOffsets);
      *RHS = 0.0;
      sourceTrue = 0.0;

      sourcePortArea = ComputeAreaP(mesh, "source_port_top");
      MFEM_VERIFY(sourcePortArea > 0.0, "source_port_top has zero area.");
      const real_t loadPortArea = ComputeAreaP(mesh, "load_port_top");
      MFEM_VERIFY(loadPortArea > 0.0, "load_port_top has zero area.");
      MFEM_VERIFY(Rs > 0.0 && Rl > 0.0,
                  "Source and load impedances must be positive.");

      ConstantCoefficient minusOne(-1.0);
      ConstantCoefficient bScalingCoeff(BScaling);
      ConstantCoefficient oneOverMu(BScaling / mu_);

      Vector epsilon(mesh.attributes.Max());
      epsilon = epsilon_;
      epsilon[attrsDielectric[0] - 1] = 4.0 * epsilon_;
      PWConstCoefficient pwEpsilon(epsilon);

      Vector minusSigma(mesh.attributes.Max());
      minusSigma = 0.0;
      minusSigma[attrsTrace[0] - 1] = -sigma_;
      minusSigma[attrsGround[0] - 1] = -sigma_;
      minusSigma[attrsSource[0] - 1] = 0.0;
      minusSigma[attrsLoad[0] - 1] = 0.0;
      minusSigma[attrsDielectric[0] - 1] = 0.0;
      PWConstCoefficient pwMinusSigma(minusSigma);

      ConstantCoefficient airAdmittance(std::sqrt(epsilon_ / mu_));

      // Magnetic mass matrix.
      {
         ParBilinearForm form(&BFESpace);
         form.AddDomainIntegrator(new VectorFEMassIntegrator(bScalingCoeff));
         form.Assemble();
         form.Finalize();
         MB.reset(form.ParallelAssemble());
      }

      // Electric mass matrix.
      {
         ParBilinearForm form(&EFESpace);
         form.AddDomainIntegrator(new VectorFEMassIntegrator(pwEpsilon));
         form.Assemble();
         form.Finalize();
         ME.reset(form.ParallelAssemble());
      }

      // CEB: ND trial -> RT test.
      {
         ParMixedBilinearForm form(&EFESpace, &BFESpace);
         form.AddDomainIntegrator(new MixedVectorCurlIntegrator(minusOne));
         form.Assemble();
         form.Finalize();
         CEB.reset(form.ParallelAssemble());
      }

      // CBE: RT trial -> ND test.
      {
         ParMixedBilinearForm form(&BFESpace, &EFESpace);
         form.AddDomainIntegrator(new MixedVectorWeakCurlIntegrator(oneOverMu));
         form.Assemble();
         form.Finalize();
         CBE.reset(form.ParallelAssemble());
      }

      // Conductivity matrix Msigma, whose coefficient is -sigma.
      {
         ParMixedBilinearForm form(&EFESpace, &EFESpace);
         form.AddDomainIntegrator(new MixedVectorMassIntegrator(pwMinusSigma));
         form.Assemble();
         form.Finalize();
         Msigma.reset(form.ParallelAssemble());
      }

      // Silver-Mueller absorbing-boundary matrix.
      {
         ParBilinearForm form(&EFESpace);
         form.AddBoundaryIntegrator(new VectorFEMassIntegrator(airAdmittance), abcMarker);
         form.Assemble();
         form.Finalize();
         MABC.reset(form.ParallelAssemble());
      }

      // Assemble the fixed-Dt lower-right matrix directly, avoiding parallel
      // sparse-matrix additions with potentially different off-diagonal maps:
      // D = ME - dt*Msigma + dt*MABC.
      {
         Vector dDomainCoeff(epsilon);
         dDomainCoeff.Add(-assembledDt, minusSigma);
         PWConstCoefficient pwDDomain(dDomainCoeff);
         ConstantCoefficient dBoundaryCoeff(assembledDt * std::sqrt(epsilon_ / mu_));

         ParBilinearForm form(&EFESpace);
         form.AddDomainIntegrator(new VectorFEMassIntegrator(pwDDomain));
         form.AddBoundaryIntegrator(new VectorFEMassIntegrator(dBoundaryCoeff), abcMarker);
         form.Assemble();
         form.Finalize();
         Dapprox.reset(form.ParallelAssemble());
      }

      if (printMatrix)
      {
         MB->Print("out/MBp");
         ME->Print("out/MEp");
         CEB->Print("out/CEBp");
         CBE->Print("out/CBEp");
         Msigma->Print("out/Msigmap");
         MABC->Print("out/MABCp");
         Dapprox->Print("out/Dapproxp");
      }

      // Parallel true-DOF source vector.
      {
         Vector zero3(3); zero3 = 0.0;
         Vector zdir(3); zdir = 0.0; zdir(2) = 1.0;
         VectorConstantCoefficient zeroCoeff(zero3);
         VectorConstantCoefficient zCoeff(zdir);
         PWVectorCoefficient jSrcCoeff(3);

         for (int attr = 1; attr <= mesh.attributes.Max(); attr++)
         {
            jSrcCoeff.UpdateCoefficient(attr, zeroCoeff);
         }
         for (int i = 0; i < attrsSource.Size(); i++)
         {
            jSrcCoeff.UpdateCoefficient(attrsSource[i], zCoeff);
         }

         ParLinearForm lf(&EFESpace);
         lf.AddDomainIntegrator(new VectorFEDomainLFIntegrator(jSrcCoeff));
         lf.Assemble();
         LFS.reset(lf.ParallelAssemble());
      }

      // Parallel true-DOF load vector.
      {
         Vector zero3(3); zero3 = 0.0;
         Vector zdir(3); zdir = 0.0; zdir(2) = 1.0;
         VectorConstantCoefficient zeroCoeff(zero3);
         VectorConstantCoefficient zCoeff(zdir);
         PWVectorCoefficient jLoadCoeff(3);
         
         for (int attr = 1; attr <= mesh.attributes.Max(); attr++)
         {
            jLoadCoeff.UpdateCoefficient(attr, zeroCoeff);
         }
         for (int i = 0; i < attrsSource.Size(); i++)
         {
            jLoadCoeff.UpdateCoefficient(attrsLoad[i], zCoeff);
         }

         ParLinearForm lf(&EFESpace);
         lf.AddDomainIntegrator(new VectorFEDomainLFIntegrator(jLoadCoeff));
         lf.Assemble();
         LFL.reset(lf.ParallelAssemble());
      }

      M6 = std::make_unique<M6OperatorP>(comm, *Msigma, *MABC, *LFL, *LFS,
                                        Rl, loadPortArea,
                                        Rs, sourcePortArea);
      lhs11 = std::make_unique<Lhs11OperatorP>(*ME, *M6, assembledDt);

      ML = std::make_unique<BlockOperator>(trueOffsets);
      ML->SetBlock(0, 0, MB.get());
      ML->SetBlock(1, 1, ME.get());

      MR = std::make_unique<BlockOperator>(trueOffsets);
      MR->SetBlock(0, 1, CEB.get());
      MR->SetBlock(1, 0, CBE.get());
      MR->SetBlock(1, 1, M6.get());

      lhsOp = std::make_unique<LhsOperatorP>(*ML, *MR, *lhs11);
      lhsOp->SetDeltaT(assembledDt);

      previousK.SetSize(lhsOp->Height());
      previousK = 0.0;

      preconditioner = std::make_unique<SchurPreconditionerP>(
         comm, *lhsOp, *MB, *Dapprox);

      linearSolver = std::make_unique<FGMRESSolver>(comm);
      linearSolver->SetOperator(*lhsOp);
      linearSolver->SetPreconditioner(*preconditioner);
      linearSolver->SetRelTol(1e-4);
      linearSolver->SetAbsTol(1.0e-12);
      linearSolver->SetMaxIter(1000);
      linearSolver->SetKDim(150);
      linearSolver->SetPrintLevel(-1);
      linearSolver->iterative_mode = true;
   }

   const Array<int> &TrueOffsets() const { return trueOffsets; }

   void UpdateGridFunctions(const Vector &x)
   {
      Vector bTrue(const_cast<Vector &>(x), 0, bTrueSize);
      Vector eTrue(const_cast<Vector &>(x), bTrueSize, eTrueSize);
      BGF.SetFromTrueDofs(bTrue);
      EGF.SetFromTrueDofs(eTrue);
   }

   void ImplicitSolve(const real_t dt,
                      const Vector &x,
                      Vector &k) override
   {
      // Dapprox and its HypreSmoother are assembled for a fixed timestep.
      const real_t dt_error = std::abs(dt - assembledDt);
      MFEM_VERIFY(dt_error <= 1.0e-12 * std::max(assembledDt, real_t(1.0e-30)),
                  "PCBTraceOperatorP currently requires a fixed timestep.");

      lhsOp->SetDeltaT(dt);
      MR->Mult(x, *RHS);

      const real_t sourceVoltage = SourceFunction(GetTime() + dt);
      const real_t source = sourceVoltage / (Rs * sourcePortArea);
      RHS->GetBlock(1).Add(-source, *LFS);

      if (havePreviousK)
      {
         k = previousK;
      }
      else
      {
         k = 0.0;
      }
      linearSolver->Mult(*RHS, k);

      if (linearSolver->GetConverged())
      {
         previousK = k;
         havePreviousK = true;
      }

      if (myid == 0)
      {
         cout << "Outer iterations = " << linearSolver->GetNumIterations()
              << ", initial norm = " << linearSolver->GetInitialNorm()
              << ", residual = " << linearSolver->GetFinalNorm()
              << ", converged = " << linearSolver->GetConverged() << '\n';
      }

      MFEM_VERIFY(linearSolver->GetConverged(),
                  "Parallel outer solver failed to converge.");
   }
};

} // namespace

int main(int argc, char *argv[])
{
   Mpi::Init(argc, argv);
   Hypre::Init();

   MPI_Comm comm = MPI_COMM_WORLD;
   const int myid = Mpi::WorldRank();
   const int num_procs = Mpi::WorldSize();

   Device device("cpu");
   if (myid == 0) { device.Print(); }

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
   args.AddOption(&Rs, "-Rs", "--source-impedance",
                  "Source impedance [Ohm].");
   args.AddOption(&Rl, "-Rl", "--load-impedance",
                  "Load impedance [Ohm].");
   args.AddOption(&order, "-o", "--order",
                  "Finite element order.");
   args.AddOption(&deltaT, "-dt", "--deltaT", "Time step.");
   args.AddOption(&endTime, "-et", "--endTime", "Final time.");
   args.AddOption(&functionIndex, "-fi", "--functionIndex",
                  "Source: 0=Gaussian pulse, 1=step, 2=sine.");
   args.AddOption(&fp1, "-fp1", "--functionparam1",
                  "Source parameter 1: Gaussian width [s], step time "
                  "constant [s], or sine frequency [Hz].");
   args.AddOption(&fp2, "-fp2", "--functionparam2",
                  "Source parameter 2: Gaussian center time [s].");
   args.AddOption(&printMatrix,
                  "-prm", "--printmatrix",
                  "-dnprm", "--donotprintmatrix",
                  "Enable local matrix diagnostics.");
   args.AddOption(&vis, "-vis", "--visualisation",
                  "0: none, nonzero: parallel GLVis.");
   args.Parse();

   if (!args.Good())
   {
      if (myid == 0) { args.PrintUsage(cout); }
      return 1;
   }
   MFEM_VERIFY(functionIndex >= 0 && functionIndex <= 2,
               "functionIndex must be 0, 1, or 2.");
   MFEM_VERIFY(std::isnan(fp1) || fp1 > 0.0,
               "functionparam1 must be positive.");
   MFEM_VERIFY(std::isnan(fp2) || fp2 > 0.0,
               "functionparam2 must be positive.");
   if (myid == 0) { args.PrintOptions(cout); }

   CleanOutDirP(comm);

   Mesh serialMesh(mesh_file, 1, 1);
   MFEM_VERIFY(serialMesh.Dimension() == 3,
               "This software requires a three-dimensional mesh.");
               
   //serialMesh.UniformRefinement();


   if (myid == 0) { serialMesh.PrintInfo(); }

MPI_Barrier(comm);

   std::cout << "Rank " << myid
          << ": before ParMesh constructor\n"
          << std::flush;

ParMesh pmesh(comm, serialMesh);

std::cout << "Rank " << myid
          << ": after ParMesh constructor\n"
          << std::flush;

   

   MFEM_VERIFY(order >= 2, "Order must be at least two.");

   ND_FECollection EFEC(order, 3);
   RT_FECollection BFEC(order - 1, 3);

   ParFiniteElementSpace EFESpace(&pmesh, &EFEC);
   ParFiniteElementSpace BFESpace(&pmesh, &BFEC);

   std::cout << "Rank " << myid
          << ": after ParFiniteElementSpace constructor\n"
          << std::flush;


HYPRE_BigInt eGlobalDof = EFESpace.GlobalTrueVSize();
HYPRE_BigInt bGlobalDof = BFESpace.GlobalTrueVSize();

if (myid == 0)
{
   cout << eGlobalDof
        << " global E-field true DOFs\n";

   cout << bGlobalDof
        << " global B-field true DOFs\n";

   cout << num_procs
        << " MPI processes\n";
}

   Array<int> trueOffsets(3);
   trueOffsets[0] = 0;
   trueOffsets[1] = BFESpace.GetTrueVSize();
   trueOffsets[2] = EFESpace.GetTrueVSize();
   trueOffsets.PartialSum();

   BlockVector U(trueOffsets);
   U = 0.0;

   ParGridFunction BGF(&BFESpace);

   std::cout << "Rank " << myid
          << ": after ParGridFunction BFESpace constructor\n"
          << std::flush;

   ParGridFunction EGF(&EFESpace);

   std::cout << "Rank " << myid
          << ": after ParGridFunction EFESpace constructor\n"
          << std::flush;

   BGF = 0.0;
   EGF = 0.0;

   PCBTraceOperatorP traceOp(comm, BFESpace, EFESpace,
                             BGF, EGF, deltaT);
   traceOp.UpdateGridFunctions(U);

   BackwardEulerSolver odeSolver;
   odeSolver.Init(traceOp);

   ComputeVoltageP voltageInput(EGF, "plane_vin");
   ComputeVoltageP voltageOutput(EGF, "plane_vout");


   real_t time = 0.0;
   int plotCount = 1;
   const int nbrOfPlot = 10;
   const real_t plotTimeInterval = endTime / nbrOfPlot;

   real_t vin = voltageInput.GetVoltage();
   real_t vout = voltageOutput.GetVoltage();

   const real_t initialBmax = GlobalMax(BGF, comm);
   const real_t initialEmax = GlobalMax(EGF, comm);
   if (myid == 0)
   {
      cout << time << " time\n"
           << vin << " voltageInput\n"
           << vout << " voltageOutput\n"
           << initialBmax << " BGF Max\n"
           << initialEmax << " EGF Max\n\n";
   
   }


      std::time_t now = std::time(nullptr);
      std::tm *lt = std::localtime(&now);

      char filename[100];
      std::strftime(filename,
              sizeof(filename),
          //    "output_%Y%m%d_%H%M%S.txt",
              "output.txt",
              lt);

   std::ofstream file(filename);

   if(myid == 0)
   {

    if (!file)
    {
        std::cerr << "Could not open output.txt\n";
        MPI_Abort(comm, 1);
    }
   }

   if(myid == 0)
   {
      file << traceOp.GetTime() << ", " << vin << ", " << vout << ", 0" << endl;
   }

   mfem::StopWatch timer;


   while (time <= endTime)
   {

      timer.Clear();
      timer.Start();
      odeSolver.Step(U, time, deltaT);
      timer.Stop();

      traceOp.UpdateGridFunctions(U);

      vin = voltageInput.GetVoltage();
      vout = voltageOutput.GetVoltage();
      const real_t bmax = GlobalMax(BGF, comm);
      const real_t emax = GlobalMax(EGF, comm);

      if (myid == 0)
      {
         cout << time << " time\n"
              << vin << " voltageInput\n"
              << vout << " voltageOutput\n"
              << bmax << " BGF Max\n"
              << emax << " EGF Max\n"
              << timer.RealTime() << " RealTime()\n\n";

      }


   if(myid == 0)
   {
      file << traceOp.GetTime() << ", " << vin << ", " << vout << ", " << timer.RealTime() << endl;
   }



      if (vis != 0 && time / plotTimeInterval > plotCount)
      {
         PGlvis(plotCount, myid, num_procs, &pmesh, &EGF,
                "EGFp", 8, " keys 'caRR'");
         PGlvis(plotCount, myid, num_procs, &pmesh, &BGF,
                "BGFp", 8, " keys 'caRR'");
         plotCount++;
      }

      if (time >= endTime) { break; }
   }

   return 0;
}
