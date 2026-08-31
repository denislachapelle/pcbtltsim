//==============================================================================
//  pcbtltsimp.cpp
//==============================================================================
// Parallel 3D transient PCB trace simulation using MFEM, MPI and hypre.
//
// The time-dependent state is stored on parallel true DOFs. ParGridFunction
// objects are updated from that state after each time step for measurements and
// visualization.
//
// it use staggered approach.
//==============================================================================

#include <mfem.hpp>

#include "mytoolsp.hpp"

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

string mesh_file = "trace-2.msh";
bool printMatrix = false;
real_t deltaT = 0.001e-9;
real_t endTime = 3e-9;
int order = 2;
int vis = 0;
real_t refineDistance = 0.5e-3;
real_t solverRelTol = 1e-5;
real_t saveInterval = 0.01e-9;
bool exportRefinedMesh = false;

real_t Rs = 50.0;
real_t Rl = 25.0;

real_t mu_ = 1.256637061E-6;
real_t epsilon_ = 8.8541878188E-12;
real_t sigma_ = 59.59E6;

const real_t BScaling = std::sqrt(mu_ * 4.0 * epsilon_) / 75.0;
const real_t EScaling = 1.0 / epsilon_;

#include "mfem.hpp"

#include <set>
#include <vector>
#include <limits>
#include <cmath>
#include <algorithm>

class TraceDistanceRefiner
{
private:
    const mfem::Mesh &mesh_;
    int trace_attr_;

    std::vector<mfem::Vector> trace_vertices_;

public:

    TraceDistanceRefiner(const mfem::Mesh &mesh,
                         int trace_attr)
        : mesh_(mesh),
          trace_attr_(trace_attr)
    {
        BuildTraceVertices();
    }


    void BuildTraceVertices()
    {
        trace_vertices_.clear();

        std::set<int> trace_vertex_ids;

        // Find all vertices belonging to elements
        // having the trace attribute.
        for (int i = 0; i < mesh_.GetNE(); i++)
        {
            if (mesh_.GetAttribute(i) != trace_attr_)
            {
                continue;
            }

            const mfem::Element *el = mesh_.GetElement(i);

            const int *verts = el->GetVertices();

            for (int j = 0; j < el->GetNVertices(); j++)
            {
                trace_vertex_ids.insert(verts[j]);
            }
        }

        // Store their coordinates.
        for (int vid : trace_vertex_ids)
        {
            const double *v = mesh_.GetVertex(vid);

            mfem::Vector x(mesh_.SpaceDimension());

            for (int d = 0; d < mesh_.SpaceDimension(); d++)
            {
                x[d] = v[d];
            }

            trace_vertices_.push_back(x);
        }
    }


    double DistanceToTrace(const double *x) const
    {
        double dmin = std::numeric_limits<double>::max();

        for (const auto &xt : trace_vertices_)
        {
            double d2 = 0.0;

            for (int d = 0; d < mesh_.SpaceDimension(); d++)
            {
                double dx = x[d] - xt[d];
                d2 += dx * dx;
            }

            if (d2 < dmin * dmin)
            {
                dmin = std::sqrt(d2);
            }
        }

        return dmin;
    }


    double ElementDistanceToTrace(int elem) const
    {
        const mfem::Element *el = mesh_.GetElement(elem);

        const int *verts = el->GetVertices();

        double dmin = std::numeric_limits<double>::max();

        for (int j = 0; j < el->GetNVertices(); j++)
        {
            const double *x =
                mesh_.GetVertex(verts[j]);

            double d = DistanceToTrace(x);

            dmin = std::min(dmin, d);
        }

        return dmin;
    }


    void MarkElements(double refine_distance,
                      mfem::Array<int> &marked) const
    {
        marked.SetSize(0);

        for (int i = 0; i < mesh_.GetNE(); i++)
        {
            double d = ElementDistanceToTrace(i);

            if (d < refine_distance)
            {
                marked.Append(i);
            }
        }
    }


    int GetNumberOfTraceVertices() const
    {
        return static_cast<int>(trace_vertices_.size());
    }
};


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

class ComputeVoltageP
{
private:
   MPI_Comm comm;
   string planeName;
   ParLinearForm lf;
   ParGridFunction &eField;
   Vector yDirVec;
   std::unique_ptr<VectorConstantCoefficient> yDirConst;
   real_t width;

public:
   ComputeVoltageP(ParGridFunction &eField_, const string &planeName_)
      : comm(eField_.ParFESpace()->GetComm()),
        planeName(planeName_),
        lf(eField_.ParFESpace()),
        eField(eField_),
        yDirVec(3),
        yDirConst(nullptr),
        width(0.0)
   {
      yDirVec = 0.0;
      yDirVec(1) = 1.0;
      yDirConst = std::make_unique<VectorConstantCoefficient>(yDirVec);

      ParMesh *mesh = eField.ParFESpace()->GetParMesh();
      Array<int> marker =
         mesh->bdr_attribute_sets.GetAttributeSetMarker(planeName);

      lf.AddBoundaryIntegrator(
         new VectorFEBoundaryTangentLFIntegrator(*yDirConst), marker);
      lf.Assemble();

      real_t local_ymin = std::numeric_limits<real_t>::max();
      real_t local_ymax = -std::numeric_limits<real_t>::max();

      Array<int> bdr_verts;
      Array<int> &attrs =
         mesh->bdr_attribute_sets.GetAttributeSet(planeName);

      for (int be = 0; be < mesh->GetNBE(); be++)
      {
         const int battr = mesh->GetBdrAttribute(be);
         bool selected = false;
         for (int ai = 0; ai < attrs.Size(); ai++)
         {
            if (battr == attrs[ai])
            {
               selected = true;
               break;
            }
         }
         if (!selected) { continue; }

         mesh->GetBdrElementVertices(be, bdr_verts);
         for (int vi = 0; vi < bdr_verts.Size(); vi++)
         {
            const real_t *v = mesh->GetVertex(bdr_verts[vi]);
            local_ymin = std::min(local_ymin, v[1]);
            local_ymax = std::max(local_ymax, v[1]);
         }
      }

      real_t global_ymin = local_ymin;
      real_t global_ymax = local_ymax;
      MPI_Allreduce(&local_ymin, &global_ymin, 1,
                    MPITypeMap<real_t>::mpi_type, MPI_MIN, comm);
      MPI_Allreduce(&local_ymax, &global_ymax, 1,
                    MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);

      width = global_ymax - global_ymin;
      MFEM_VERIFY(width > 0.0,
                  "ComputeVoltageP: computed plane width is zero.");
   }

   real_t GetVoltage() const
   {
      // ParLinearForm::operator() includes the global MPI sum.
      return -lf(eField) / width;
   }

   real_t GetWidth() const { return width; }

   ParLinearForm *GetParLinearForm() { return &lf; }
};

class EFieldLHSOperator : public Operator
{
private:
   MPI_Comm comm;
   const HypreParMatrix &A0;
   const Vector &LFL;
   real_t loadFactor;
   const Vector &LFS;
   real_t RsourceFactor;

public:
   EFieldLHSOperator(MPI_Comm comm_,
                     const HypreParMatrix &A0_,
                     const Vector &LFL_,
                     const Vector &LFS_,
                     real_t dt,
                     real_t Rl,
                     real_t Rs,
                     real_t Al,
                     real_t As)
      : Operator(A0_.Height()),
        comm(comm_),
        A0(A0_),
        LFL(LFL_),
        LFS(LFS_),
        loadFactor(EScaling * dt / (Rl * Al * Al)),
        RsourceFactor(EScaling * dt / (Rs * As * As))
   {
   }

   void Mult(const Vector &x, Vector &y) const override
   {
      A0.Mult(x, y);

      // Compute both port integrals with one collective.  Calling the parallel
      // InnerProduct twice adds an avoidable global synchronization to every
      // CG iteration.
      real_t localIntegrals[2] = {LFS * x, LFL * x};
      real_t globalIntegrals[2];
      MPI_Allreduce(localIntegrals, globalIntegrals, 2,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);

      // Source resistance.  This is the linear, positive-semidefinite part
      // of the Thevenin source; the prescribed voltage is added to the RHS.
      y.Add(RsourceFactor * globalIntegrals[0], LFS);

      // Add the load term.
      y.Add(loadFactor * globalIntegrals[1], LFL);
   }
};

class EstepOperator
{
private:
   MPI_Comm comm;
   int myid;
   Vector &B, &E, *rhs;
   ParFiniteElementSpace &BFE, &EFE;
   real_t dt;
   std::unique_ptr<HypreParMatrix> ME, CBE, Msigma, MABC;
   std::unique_ptr<HypreParVector> LFS;
   std::unique_ptr<HypreParVector> LFL;
   real_t sourcePortArea;
   Mesh *mesh;
   std::unique_ptr<HypreParMatrix> lhsHPM;
   std::unique_ptr<ParGridFunction> EGF;
   std::unique_ptr<ComputeVoltageP> voltageOutput;
   std::unique_ptr<EFieldLHSOperator> lhsOp;
   std::unique_ptr<HypreParVector> pout;
   CGSolver *solver;
   HypreSmoother *prec;

public:
   EstepOperator(MPI_Comm comm_, ParFiniteElementSpace &BFE_,
                 ParFiniteElementSpace &EFE_, Vector &B_, Vector &E_,
                 real_t dt_)
      : comm(comm_),
        myid(0),
        B(B_),
        E(E_),
        rhs(nullptr),
        BFE(BFE_),
        EFE(EFE_),
        dt(dt_),
        mesh(BFE_.GetMesh()),
        solver(nullptr),
        prec(nullptr)
   {
      MPI_Comm_rank(comm, &myid);

      Array<int> &attrsDielectric = mesh->attribute_sets.GetAttributeSet("dielectric");
      Array<int> &attrsTrace = mesh->attribute_sets.GetAttributeSet("trace");
      Array<int> &attrsGround = mesh->attribute_sets.GetAttributeSet("ground");
      Array<int> &attrsSource = mesh->attribute_sets.GetAttributeSet("source_port");
      Array<int> &attrsLoad = mesh->attribute_sets.GetAttributeSet("load_port");
      Array<int> abcMarker = mesh->bdr_attribute_sets.GetAttributeSetMarker("air_boundary");
   
      MFEM_VERIFY(attrsDielectric.Size() == 1 && attrsTrace.Size() == 1 && attrsGround.Size() == 1 &&
                     attrsSource.Size() == 1 && attrsLoad.Size() == 1,
                     "dielectric, trace, ground and port sets must each have one "
                     "attribute.");


      // Electric mass matrix.
      {
         Vector epsilon(mesh->attributes.Max());
         epsilon = epsilon_;
         
         epsilon[attrsDielectric[0] - 1] = 4.0 * epsilon_;
         PWConstCoefficient pwEpsilon(epsilon);

         ParBilinearForm form(&EFE);
         form.AddDomainIntegrator(new VectorFEMassIntegrator(pwEpsilon));
         form.Assemble();
         form.Finalize();
         ME.reset(form.ParallelAssemble());
      }

      // M2: RT trial -> ND test.
      {
         ConstantCoefficient oneOverMu(BScaling / mu_);

         ParMixedBilinearForm form(&BFE, &EFE);
         form.AddDomainIntegrator(
            new MixedVectorWeakCurlIntegrator(oneOverMu));
         form.Assemble();
         form.Finalize();
         CBE.reset(form.ParallelAssemble());
      }

      // Conductivity matrix Msigma, whose coefficient is -sigma.
      {
         Vector minusSigma(mesh->attributes.Max());
         minusSigma = 0.0;

         
         minusSigma[attrsTrace[0] - 1] = -sigma_;
         minusSigma[attrsGround[0] - 1] = -sigma_;
         minusSigma[attrsSource[0] - 1] = 0.0;
         minusSigma[attrsLoad[0] - 1] = 0.0;
         minusSigma[attrsDielectric[0] - 1] = 0.0;
         PWConstCoefficient pwMinusSigma(minusSigma);
         ParMixedBilinearForm form(&EFE, &EFE);
         form.AddDomainIntegrator(new MixedVectorMassIntegrator(pwMinusSigma));
         form.Assemble();
         form.Finalize();
         Msigma.reset(form.ParallelAssemble());
      }

      // Silver-Mueller absorbing-boundary matrix.
      {
         ConstantCoefficient airAdmittance(std::sqrt(epsilon_ / mu_));
         ParBilinearForm form(&EFE);
         form.AddBoundaryIntegrator(new VectorFEMassIntegrator(airAdmittance), abcMarker);
         form.Assemble();
         form.Finalize();
         MABC.reset(form.ParallelAssemble());
      }

      sourcePortArea = ComputeAreaP(*(EFE.GetParMesh()), "source_port_top");
      MFEM_VERIFY(sourcePortArea > 0.0, "source_port_top has zero area.");

      // Parallel true-DOF source vector.
      {
         Vector zero3(3);
         zero3 = 0.0;
         Vector zdir(3);
         zdir = 0.0;
         zdir(2) = 1.0;
         VectorConstantCoefficient zeroCoeff(zero3);
         VectorConstantCoefficient zCoeff(zdir);
         PWVectorCoefficient jSrcCoeff(3);

         
         for (int attr = 1; attr <= mesh->attributes.Max(); attr++)
         {
            jSrcCoeff.UpdateCoefficient(attr, zeroCoeff);
         }
         for (int i = 0; i < attrsSource.Size(); i++)
         {
            jSrcCoeff.UpdateCoefficient(attrsSource[i], zCoeff);
         }

         ParLinearForm lf(&EFE);
         lf.AddDomainIntegrator(new VectorFEDomainLFIntegrator(jSrcCoeff));
         lf.Assemble();
         LFS.reset(lf.ParallelAssemble());
      }
      // Parallel true-DOF load vector.
      {
         Vector zero3(3);
         zero3 = 0.0;
         Vector zdir(3);
         zdir = 0.0;
         zdir(2) = 1.0;
         VectorConstantCoefficient zeroCoeff(zero3);
         VectorConstantCoefficient zCoeff(zdir);
         PWVectorCoefficient jLoadCoeff(3);

         
         for (int attr = 1; attr <= mesh->attributes.Max(); attr++)
         {
            jLoadCoeff.UpdateCoefficient(attr, zeroCoeff);
         }
         for (int i = 0; i < attrsSource.Size(); i++)
         {
            jLoadCoeff.UpdateCoefficient(attrsLoad[i], zCoeff);
         }

         ParLinearForm lf(&EFE);
         lf.AddDomainIntegrator(new VectorFEDomainLFIntegrator(jLoadCoeff));
         lf.Assemble();
         // MyPrintFile(&lf, printMatrix, "out/LFL.txt");
         LFL.reset(lf.ParallelAssemble());
      }

      // Assemble the complete electric left-hand matrix in one form. Parallel
      // matrices assembled by separate forms can have different off-diagonal
      // column maps, so adding their HypreParMatrix objects is not generally
      // valid when more than one MPI rank is used.
      {
         Vector lhsDomain(mesh->attributes.Max());
         lhsDomain = epsilon_;
         lhsDomain[attrsDielectric[0] - 1] = 4.0 * epsilon_;
         lhsDomain[attrsTrace[0] - 1] += dt * sigma_;
         lhsDomain[attrsGround[0] - 1] += dt * sigma_;
         lhsDomain[attrsLoad[0] - 1] += 0.0; // dt * sigma_;
         lhsDomain /= epsilon_;

         PWConstCoefficient lhsDomainCoeff(lhsDomain);
         ConstantCoefficient lhsBoundaryCoeff(EScaling * dt * std::sqrt(epsilon_ / mu_));
         
         ParBilinearForm form(&EFE);
         form.AddDomainIntegrator(new VectorFEMassIntegrator(lhsDomainCoeff));
         form.AddBoundaryIntegrator(new VectorFEMassIntegrator(lhsBoundaryCoeff), abcMarker);
         form.Assemble();
         form.Finalize();
         lhsHPM.reset(form.ParallelAssemble());
      }

      //
      // prepare the LHS Operator.
      //
      real_t loadPortArea = ComputeAreaP(*EFE.GetParMesh(), "load_port_top");
      EGF = std::make_unique<ParGridFunction>(&EFE);
      EGF->SetFromTrueDofs(E);
      voltageOutput = std::make_unique<ComputeVoltageP>(*EGF, "plane_vout");
      real_t width = voltageOutput->GetWidth();

      ParLinearForm *poutLocal = voltageOutput->GetParLinearForm();
      pout.reset(poutLocal->ParallelAssemble());

      lhsOp = std::make_unique<EFieldLHSOperator>(
         comm, *lhsHPM, *LFL, *LFS, dt, Rl, Rs, loadPortArea,
         sourcePortArea);

      rhs = new Vector(E.Size());

      // prec = new HypreSmoother(*lhsHPM, HypreSmoother::Jacobi);
      prec = new HypreSmoother(*lhsHPM, HypreSmoother::Jacobi, 1);

      solver = new CGSolver(comm);
      solver->SetOperator(*lhsOp);
      solver->SetPreconditioner(*prec);
      // solver->SetKDim(30);
      solver->SetRelTol(solverRelTol);
      solver->SetAbsTol(1e-12);
      solver->SetMaxIter(2000);
      solver->SetPrintLevel(0);
      solver->iterative_mode = true;
   }

   void Step(real_t time, real_t dt)
   {
      // Form the right-hand side.
      ME->Mult(E, *rhs);
      CBE->AddMult(B, *rhs, dt);

      const real_t tau = 200.0e-12;
      const real_t sourceVoltage = 1.0 - std::exp(-(time + 0.5*dt) / tau);

      // Independent part of the Thevenin source current.  The division by
      // epsilon_ is applied below together with the rest of the RHS.
      rhs->Add(-dt * sourceVoltage / (Rs * sourcePortArea), *LFS);

      (*rhs) *= EScaling;

      solver->Mult(*rhs, E);
      
      if (myid == 0  && false)
      {
         cout << "EstepOperator: "
              << "iterations = " << solver->GetNumIterations()
              << " initial = " << solver->GetInitialNorm()
              << " residual = " << solver->GetFinalNorm()
              << " converged = " << solver->GetConverged()
              << '\n';
      }

      MFEM_VERIFY(solver->GetConverged(), "E-Field solve failed to converge.");
   }
};

class BstepOperator
{
private:
   MPI_Comm comm;
   int myid;
   Vector &B, &E, *rhs;
   ParFiniteElementSpace &BFE, &EFE;
   real_t dt;
   std::unique_ptr<HypreParMatrix> MB, CEB;
   CGSolver *solver;
   HypreSmoother *prec;

public:
   BstepOperator(MPI_Comm comm_, ParFiniteElementSpace &BFE_,
                 ParFiniteElementSpace &EFE_, Vector &B_, Vector &E_,
                 real_t dt_)
      : comm(comm_),
        myid(0),
        B(B_),
        E(E_),
        rhs(nullptr),
        BFE(BFE_),
        EFE(EFE_),
        dt(dt_),
        solver(nullptr),
        prec(nullptr)
   {
      MPI_Comm_rank(comm, &myid);
      // Magnetic mass matrix.
      {
         ConstantCoefficient bScalingCoeff(BScaling);

         ParBilinearForm form(&BFE);
         form.AddDomainIntegrator(new VectorFEMassIntegrator(bScalingCoeff));
         form.Assemble();
         form.Finalize();
         MB.reset(form.ParallelAssemble());
      }

      // CEB: ND trial -> RT test.
      {
         ConstantCoefficient minusOne(-1.0);

         ParMixedBilinearForm form(&EFE, &BFE);
         form.AddDomainIntegrator(new MixedVectorCurlIntegrator(minusOne));
         form.Assemble();
         form.Finalize();
         CEB.reset(form.ParallelAssemble());
      }

      rhs = new Vector(MB->Height());

      // prec = new HypreSmoother(*MB, HypreSmoother::Jacobi);
      prec = new HypreSmoother(*MB, HypreSmoother::Jacobi, 1);
      solver = new CGSolver(comm);
      solver->SetOperator(*MB);
      solver->SetPreconditioner(*prec);
      solver->SetRelTol(solverRelTol);
      solver->SetAbsTol(1.0e-12);
      solver->SetMaxIter(1000);
      solver->SetPrintLevel(0);
      solver->iterative_mode = true;
   }

   void Step(real_t time, real_t dt)
   {
      MB->Mult(B, *rhs);
      CEB->AddMult(E, *rhs, dt);
      solver->Mult(*rhs, B);
      if (myid == 0 && false)
      {
         cout << "BstepOperator: "
              << "iterations = " << solver->GetNumIterations()
              << " initial = " << solver->GetInitialNorm()
              << " residual = " << solver->GetFinalNorm()
              << " converged = " << solver->GetConverged()
              << '\n';
      }

      MFEM_VERIFY(solver->GetConverged(), "B-Field solve failed to converge.");
   }
};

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
   args.AddOption(&refineDistance, "-rd", "--refine-distance",
                  "Refine elements this close to the trace; zero disables refinement.");
   args.AddOption(&solverRelTol, "-rtol", "--relative-tolerance",
                  "Relative tolerance for both CG solves.");
   args.AddOption(&saveInterval, "-si", "--save-interval",
                  "Diagnostic output interval; zero disables time-step output.");
   args.AddOption(&exportRefinedMesh,
                  "-erm", "--export-refined-mesh",
                  "-no-erm", "--no-export-refined-mesh",
                  "Export the refined mesh as MSH and VTK.");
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
   if (myid == 0) { args.PrintOptions(cout); }
   MFEM_VERIFY(refineDistance >= 0.0, "Refinement distance must be nonnegative.");
   MFEM_VERIFY(solverRelTol > 0.0, "Solver tolerance must be positive.");
   MFEM_VERIFY(saveInterval >= 0.0, "Save interval must be nonnegative.");

   CleanOutDirP(comm);

   Mesh serialMesh(mesh_file, 1, 1);
   MFEM_VERIFY(serialMesh.Dimension() == 3,
               "This software requires a three-dimensional mesh.");

   // serialMesh.UniformRefinement();

   if (myid == 0) { serialMesh.PrintInfo(); }

   MPI_Barrier(comm);

   //
   //distance refinement.
   //

   Array<int> &attrsTrace = serialMesh.attribute_sets.GetAttributeSet("trace");
   

   if (refineDistance > 0.0)
   {
      TraceDistanceRefiner refiner(serialMesh, attrsTrace[0]);
      mfem::Array<int> marked;
      refiner.MarkElements(refineDistance, marked);

      if (myid == 0)
      {
         cout << "Refining " << marked.Size() << " elements within "
              << refineDistance << " m of trace.\n";
      }
      serialMesh.GeneralRefinement(marked);
   }

   if (myid == 0) { serialMesh.PrintInfo(); }

   if (exportRefinedMesh && myid == 0)
   {
      serialMesh.Save("trace-2-ref.msh");
      std::ofstream ofs("trace-2-ref.vtk");
      ofs.precision(16);
      serialMesh.PrintVTK(ofs);
   }


   ParMesh pmesh(comm, serialMesh);

   MFEM_VERIFY(order >= 1, "Order must be at least one.");

   ND_FECollection EFEC(order, 3);
   RT_FECollection BFEC(order - 1, 3);

   ParFiniteElementSpace EFESpace(&pmesh, &EFEC);
   ParFiniteElementSpace BFESpace(&pmesh, &BFEC);

   HYPRE_BigInt eGlobalDof = EFESpace.GlobalTrueVSize();
   HYPRE_BigInt bGlobalDof = BFESpace.GlobalTrueVSize();

   // Distributed solver vectors: LOCAL true-DOF sizes
   Vector bVector(BFESpace.GetTrueVSize());
   Vector eVector(EFESpace.GetTrueVSize());

   bVector = 0.0;
   eVector = 0.0;

   if (myid == 0)
   {
      cout << eGlobalDof << " global E-field true DOFs\n";
      cout << bGlobalDof << " global B-field true DOFs\n";
      cout << num_procs << " MPI processes\n";
   }

   ParGridFunction BGF(&BFESpace);
   ParGridFunction EGF(&EFESpace);
   BGF = 0.0;
   EGF = 0.0;

   BstepOperator bOperator(comm, BFESpace, EFESpace, bVector, eVector, deltaT);
   EstepOperator eOperator(comm, BFESpace, EFESpace, bVector, eVector, deltaT);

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
                 // "output_%Y%m%d_%H%M%S.txt",
                 "output.txt",
                 lt);

   std::ofstream file(filename);

   if (myid == 0)
   {
      if (!file)
      {
         std::cerr << "Could not open output.txt\n";
         MPI_Abort(comm, 1);
      }
   }


   mfem::StopWatch timer;

   long int saveCount = 0;
   timer.Start();


   while (time <= endTime)
   {


      bOperator.Step(time, deltaT);
      eOperator.Step(time, deltaT);
      

      time += deltaT;

      if (saveInterval > 0.0 && time >= saveInterval * saveCount)
      {
         saveCount++;
         BGF.SetFromTrueDofs(bVector);
         EGF.SetFromTrueDofs(eVector);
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

            file << time << ", " << vin << ", " << vout << ", "
                 << timer.RealTime() << endl;
         }
         timer.Clear();
         timer.Start();
      }

      if (vis != 0 && time / plotTimeInterval > plotCount)
      {
         PGlvis(plotCount, myid, num_procs, &pmesh, &EGF,
                "EGFp", 8, " keys ''");
         PGlvis(plotCount, myid, num_procs, &pmesh, &BGF,
                "BGFp", 8, " keys ''");
         plotCount++;
      }
      if (time >= endTime) { break; }
   }

   return 0;
}
