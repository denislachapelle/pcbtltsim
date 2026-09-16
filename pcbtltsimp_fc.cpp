//==============================================================================
//  pcbtltsimp_fc.cpp
//==============================================================================
// Parallel 3D time-domain electromagnetic simulation of a PCB trace using
// MFEM finite elements, MPI domain decomposition, and hypre linear algebra.
// Models signal propagation through a dielectric with conductive trace/ground,
// resistive source and load ports, and an absorbing air boundary. The source
// can be a Gaussian pulse, an exponentially rising step, or a sinusoid.
//
// Loads a mesh with named material, port, and measurement regions, optionally
// refines near the trace, and partitions it across MPI ranks. Maxwell's
// equations are discretized with Nedelec elements for the electric field E
// and Raviart-Thomas elements for the magnetic flux density B. The coupled
// state [B, E] is stored on parallel true degrees of freedom and advanced with
// fixed-step backward Euler or Crank-Nicolson integration. Each implicit solve
// uses FGMRES with a Schur preconditioner (mass or AMS approximation) and
// checks the true residual separately for both field blocks.
//
// Measures all plane voltages from E on named planes and writes their time
// histories and compute timings to out/output.txt. Saves E and B for ParaView
// and offline GLVis, with optional live GLVis visualization and refined-mesh
// export. Command-line options control the mesh, element order, refinement,
// source waveform, port resistances, time stepping, solver, and output.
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
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace mfem;
using namespace std;

namespace
{

// Simulation defaults, overridden by command-line options in main.
// Times are in seconds and refinement distances are in meters.
string mesh_file = "trace-2.msh";
bool printMatrix = false;
string timeStep = "cn";
string schurPreconditioner = "mass";
bool crankNicolson = false;
real_t deltaT = 0.001e-9;
real_t endTime = 5e-9;
real_t outerSolverRelTol = 1e-4;
real_t refineDistance0 = 0.0;
real_t refineDistance1 = 0.0;
real_t refineDistance2 = 0.0;
real_t saveInterval = NAN;
bool exportRefinedMesh = false;
int order = 2;
int vis = 2;

// Lumped source and load resistances in ohms.
real_t Rs = 50.0;
real_t Rl = 50.0;

// Source waveform selection and optional parameters; NaN selects defaults.
int functionIndex = 1;
real_t fp1 = NAN;
real_t fp2 = NAN;

// Background permeability/permittivity and metal conductivity in SI units.
real_t mu_ = 1.256637061E-6;
real_t epsilon_ = 8.8541878188E-12;
real_t sigma_ = 59.59E6;


// Select mesh elements near the trace using vertex-to-vertex distances.
// This is a proximity heuristic, not an exact distance to the trace surface.
class TraceDistanceRefiner
{
private:
   const Mesh &mesh;
   int traceAttribute;
   vector<Vector> traceVertices;

public:
   TraceDistanceRefiner(const Mesh &mesh_, int traceAttribute_)
      : mesh(mesh_), traceAttribute(traceAttribute_)
   {
      // Collect unique vertices belonging to the trace material for this pass.
      set<int> vertexIds;
      for (int element = 0; element < mesh.GetNE(); element++)
      {
         if (mesh.GetAttribute(element) != traceAttribute) { continue; }
         const Element *el = mesh.GetElement(element);
         for (int i = 0; i < el->GetNVertices(); i++)
         {
            vertexIds.insert(el->GetVertices()[i]);
         }
      }

      for (int id : vertexIds)
      {
         Vector vertex(mesh.SpaceDimension());
         for (int d = 0; d < mesh.SpaceDimension(); d++)
         {
            vertex[d] = mesh.GetVertex(id)[d];
         }
         traceVertices.push_back(vertex);
      }
   }

   // Mark an element if any vertex lies within the requested distance of
   // a trace vertex. Squared distances avoid square roots in the search.
   void MarkElements(real_t distance, Array<int> &marked) const
   {
      marked.SetSize(0);
      for (int element = 0; element < mesh.GetNE(); element++)
      {
         const Element *el = mesh.GetElement(element);
         real_t minimumSquaredDistance =
            numeric_limits<real_t>::max();

         for (int i = 0; i < el->GetNVertices(); i++)
         {
            const real_t *vertex = mesh.GetVertex(el->GetVertices()[i]);
            for (const Vector &traceVertex : traceVertices)
            {
               real_t squaredDistance = 0.0;
               for (int d = 0; d < mesh.SpaceDimension(); d++)
               {
                  const real_t difference = vertex[d] - traceVertex[d];
                  squaredDistance += difference * difference;
               }
               minimumSquaredDistance =
                  min(minimumSquaredDistance, squaredDistance);
            }
         }

         if (minimumSquaredDistance < distance * distance)
         {
            marked.Append(element);
         }
      }
   }
};

real_t SourceFunctionGaussianPulse(real_t t)
{
   // Gaussian pulse of width tw centered at tc, tapered to zero at 2*tc.
   const real_t tw = isnan(fp1) ? 50e-9 : fp1;
   const real_t tc = isnan(fp2) ? 100e-9 : fp2;
   if (t >= 2.0 * tc) { return 0.0; }
   return 4.0 * t / (2.0 * tc) * (1.0 - t / (2.0 * tc)) *
          exp(-pow((t - tc) / tw, 2.0));
}

// Exponentially rising unit step with time constant fp1.
real_t SourceFunctionStep(real_t t)
{
   const real_t tau = isnan(fp1) ? 200e-12 : fp1;
   return 1.0 - exp(-t / tau);
}

// Unit-amplitude sinusoid with frequency fp1 in hertz.
real_t SourceFunctionSine(real_t t)
{
   const real_t frequency = isnan(fp1) ? 200e6 : fp1;
   return sin(2.0 * acos(-1.0) * frequency * t);
}

// Dispatch the selected source waveform at simulation time t.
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

// Integrate one over a named boundary set to obtain its global area.
real_t ComputeAreaP(ParMesh &mesh, const string &name)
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

// Read on rank zero and broadcast so every rank constructs the same measurements.
struct VoltagePlane
{
   string name;
   real_t xm, xp, ym, yp, zm, zp;
};

vector<VoltagePlane> ReadVoltagePlanes(const string &meshFile, MPI_Comm comm)
{
   const size_t slash = meshFile.find_last_of("/\\");
   const size_t dot = meshFile.find_last_of('.');
   const string path = meshFile.substr(0,
      dot != string::npos && (slash == string::npos || dot > slash)
      ? dot : meshFile.size()) + ".txt";
   int rank;
   MPI_Comm_rank(comm, &rank);
   string contents;
   if (rank == 0)
   {
      ifstream input(path);
      MFEM_VERIFY(input, "Could not open voltage plane file: " << path);
      ostringstream buffer;
      buffer << input.rdbuf();
      MFEM_VERIFY(!input.bad(), "Could not read voltage plane file: " << path);
      contents = buffer.str();
      MFEM_VERIFY(contents.size() <= static_cast<size_t>(numeric_limits<int>::max()),
                  "Voltage plane file is too large: " << path);
   }
   int length = static_cast<int>(contents.size());
   MPI_Bcast(&length, 1, MPI_INT, 0, comm);
   contents.resize(length);
   if (length > 0) { MPI_Bcast(&contents[0], length, MPI_CHAR, 0, comm); }

   vector<VoltagePlane> planes;
   set<string> names;
   istringstream input(contents);
   string line;
   int lineNumber = 0;
   while (getline(input, line))
   {
      ++lineNumber;
      line = line.substr(0, line.find('#'));
      istringstream row(line);
      VoltagePlane plane;
      if (!(row >> plane.name)) { continue; }
      MFEM_VERIFY(row >> plane.xm >> plane.xp >> plane.ym >> plane.yp
                      >> plane.zm >> plane.zp,
                  "Expected name xm xp ym yp zm zp in " << path << ":" << lineNumber);
      string extra;
      MFEM_VERIFY(!(row >> extra), "Unexpected value in " << path << ":" << lineNumber);
      MFEM_VERIFY(names.insert(plane.name).second,
                  "Duplicate voltage plane name in " << path << ": " << plane.name);
      planes.push_back(plane);
   }
   MFEM_VERIFY(!planes.empty(), "No voltage planes defined in " << path);
   return planes;
}

// Approximate -integral(E_z dy dz)/(yp-ym) using an n-by-m midpoint grid.
// Cache point locations once; GetVoltage reads the current E-field values.
// The mesh/FE space must remain unchanged during this object's lifetime.
class ComputeVoltageP
{
private:
   struct Sample
   {
      int element;
      IntegrationPoint ip;
   };

   ParGridFunction &eField;
   real_t width;
   real_t voltageWeight;
   vector<Sample> samples;

public:
   // p = plus (maximum), m = minus (minimum); coordinates are in meters.
   // Either xp == xm (yz plane) or yp == ym (xz plane).
   // n samples span the horizontal width, m samples span z; zp > zm.
   // Call collectively with identical bounds and counts on every MPI rank.
   ComputeVoltageP(ParGridFunction &eField_,
                   real_t xp, real_t xm, real_t yp, real_t ym,
                   real_t zp, real_t zm, int n = 32, int m = 32)
      : eField(eField_), width(0.0), voltageWeight(0.0)
   {
      ParMesh &mesh = *eField.ParFESpace()->GetParMesh();
      MFEM_VERIFY(mesh.Dimension() == 3 && mesh.SpaceDimension() == 3,
                  "Voltage measurement requires a 3D mesh.");
      MFEM_VERIFY(isfinite(xp) && isfinite(xm) && isfinite(yp) &&
                  isfinite(ym) && isfinite(zp) && isfinite(zm) &&
                  zp > zm,
                  "Voltage plane needs finite limits and zp > zm.");
      MFEM_VERIFY(n > 0 && m > 0 && n <= numeric_limits<int>::max() / 3 / m,
                  "Voltage sampling counts must be positive and 3*n*m must fit in an int.");
      const real_t scale = max({abs(xp), abs(xm), abs(yp), abs(ym),
                                abs(zp), abs(zm), xp - xm, yp - ym, zp - zm});
      const real_t tolerance = 128 * numeric_limits<real_t>::epsilon() * scale;
      const bool normalX = abs(xp - xm) <= tolerance && yp - ym > tolerance;
      const bool normalY = abs(yp - ym) <= tolerance && xp - xm > tolerance;
      MFEM_VERIFY(normalX || normalY,
                  "Voltage plane requires xp == xm and yp > ym (yz plane), "
                  "or yp == ym and xp > xm (xz plane).");
      width = normalX ? yp - ym : xp - xm;

      const int count = n * m;
      const real_t dw = width / n;
      const real_t dz = (zp - zm) / m;
      // Each point represents area dw*dz. Dividing by width leaves height/count.
      voltageWeight = -(zp - zm) / count;
      DenseMatrix points(3, count);
      for (int i = 0; i < n; ++i)
      {
         for (int j = 0; j < m; ++j)
         {
            const int q = i * m + j;
            points(0, q) = normalX ? 0.5 * (xp + xm) : xm + (i + 0.5) * dw;
            points(1, q) = normalX ? ym + (i + 0.5) * dw : 0.5 * (yp + ym);
            points(2, q) = zm + (j + 0.5) * dz;
         }
      }

      Array<int> elements;
      Array<IntegrationPoint> referencePoints;
      // FindPoints assigns a point found on multiple ranks to exactly one.
      // Non-owning ranks receive element -2, so shared points are not doubled.
      const int found = mesh.FindPoints(points, elements, referencePoints, false);
      MFEM_VERIFY(found == count,
                  "Could not locate all voltage sample points in the mesh: "
                  << found << " of " << count << " found.");
      for (int q = 0; q < count; ++q)
      {
         if (elements[q] >= 0)
         {
            samples.push_back({elements[q], referencePoints[q]});
         }
      }
   }

   real_t GetVoltage() const
   {
      real_t localSum = 0.0, globalSum;
      Vector field(3);
      for (const Sample &sample : samples)
      {
         eField.GetVectorValue(sample.element, sample.ip, field);
         localSum += field[2];
      }
      MPI_Allreduce(&localSum, &globalSum, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, eField.ParFESpace()->GetParMesh()->GetComm());
      return voltageWeight * globalSum;
   }

   real_t GetWidth() const { return width; }
};

// Electric RHS block: conductivity, absorbing boundary, and port losses.
// Apply port terms as rank-one products to avoid assembling dense matrices.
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
      // Msigma already contains -sigma; subtract the remaining loss terms.
      Msigma.Mult(x, y);
      MABC.AddMult(x, y, -1.0);

      // Port projections require a global sum before scaling local vectors.
      real_t localIntegrals[2] = {LFL * x, LFS * x};
      real_t globalIntegrals[2];
      MPI_Allreduce(localIntegrals, globalIntegrals, 2,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      y.Add(-loadFactor * globalIntegrals[0], LFL);
      y.Add(-sourceResistanceFactor * globalIntegrals[1], LFS);
   }

   // Accumulate y += a*M6*x without overwriting the existing y.
   void AddMult(const Vector &x, Vector &y,
                const real_t a = 1.0) const override
   {
      Msigma.AddMult(x, y, a);
      MABC.AddMult(x, y, -a);

      // Port projections require a global sum before scaling local vectors.
      real_t localIntegrals[2] = {LFL * x, LFS * x};
      real_t globalIntegrals[2];
      MPI_Allreduce(localIntegrals, globalIntegrals, 2,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      y.Add(-a * loadFactor * globalIntegrals[0], LFL);
      y.Add(-a * sourceResistanceFactor * globalIntegrals[1], LFS);
   }
};

// Apply the electric diagonal block ME - h*M6 of the implicit system.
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

// Build the coupled implicit operator ML - h*MR in block order [B, E].
// The inherited BlockOperator applies its diagonal and curl-coupling blocks.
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

   // Matrix-vector multiplication is handled by BlockOperator::Mult.
};

// Test the true residual: FGMRES's residual callback uses Arnoldi workspace.
class BlockResidualControllerP : public IterativeSolverController
{
private:
   MPI_Comm comm;
   const Operator &op;
   const BlockVector &rhs;
   BlockVector residual;
   real_t relativeTolerance;
   real_t absoluteTolerance;
   real_t rhsNorm[2];

public:
   BlockResidualControllerP(MPI_Comm comm_, const Operator &op_,
                            const BlockVector &rhs_, const Array<int> &offsets,
                            real_t rtol, real_t atol)
      : comm(comm_), op(op_), rhs(rhs_), residual(offsets),
        relativeTolerance(rtol), absoluteTolerance(atol)
   { }

   // Request the current iterate every iteration so the true residual can
   // be checked instead of relying on the combined Arnoldi residual estimate.
   bool RequiresUpdatedSolution() const override { return true; }

   void Reset() override
   {
      IterativeSolverController::Reset();
      // RHS changes at every time step; cache its global block norms per solve.
      for (int block = 0; block < 2; ++block)
      {
         const Vector &b = rhs.GetBlock(block);
         rhsNorm[block] = std::sqrt(InnerProduct(comm, b, b));
      }
   }

   // Recompute r = rhs - A*x and require BOTH global block norms to satisfy
   // ||r_i|| <= max(atol, rtol*||rhs_i||). A failed block prevents convergence.
   void MonitorSolution(int, real_t, const Vector &x, bool) override
   {
      op.Mult(x, residual);
      residual *= -1.0;
      residual += rhs;
      converged = true;
      for (int block = 0; block < 2; ++block)
      {
         const Vector &r = residual.GetBlock(block);
         const real_t norm = std::sqrt(InnerProduct(comm, r, r));
         const real_t tolerance = std::max(absoluteTolerance,
                                          relativeTolerance * rhsNorm[block]);
         // Do not short-circuit MPI reductions when one block fails.
         if (!(norm <= tolerance)) { converged = false; }
      }
   }
};

// Own the assembled spatial operators and solve for the stage derivative k.
// The semidiscrete equations are ML*u' = MR*u + source(t), with u = [B, E].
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

   // Distributed true-DOF matrices and port vectors assembled once per run.
   unique_ptr<HypreParMatrix> MB;
   unique_ptr<HypreParMatrix> ME;
   unique_ptr<HypreParMatrix> CEB;
   unique_ptr<HypreParMatrix> CBE;
   unique_ptr<HypreParMatrix> Msigma;
   unique_ptr<HypreParMatrix> MABC;
   unique_ptr<HypreParMatrix> Dbase;
   unique_ptr<HypreParVector> LFL;
   unique_ptr<HypreParVector> LFS;
   

   // Composite operators reference the assembled matrices without copying them.
   unique_ptr<M6OperatorP> M6;
   unique_ptr<Lhs11OperatorP> lhs11;
   unique_ptr<BlockOperator> ML;
   unique_ptr<BlockOperator> MR;
   unique_ptr<LhsOperatorP> lhsOp;

   Vector sourceTrue;
   unique_ptr<BlockVector> RHS;

   unique_ptr<SchurPreconditionerP> preconditioner;
   unique_ptr<BlockResidualControllerP> residualController;
   unique_ptr<FGMRESSolver> linearSolver;

   // Last accepted stage derivative, reused as the next FGMRES initial guess.
   Vector previousK;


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

      // Resolve named mesh regions into material attributes and boundary markers.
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

      // Partition this rank's coupled vector into magnetic and electric true DOFs.
      trueOffsets[0] = 0;
      trueOffsets[1] = bTrueSize;
      trueOffsets[2] = eTrueSize;
      trueOffsets.PartialSum();
      RHS = make_unique<BlockVector>(trueOffsets);
      *RHS = 0.0;
      sourceTrue = 0.0;

      // Port areas convert voltage/resistance into the distributed source and
      // normalize the rank-one source/load resistance terms.
      sourcePortArea = ComputeAreaP(mesh, "source_port_top");
      MFEM_VERIFY(sourcePortArea > 0.0, "source_port_top has zero area.");
      const real_t loadPortArea = ComputeAreaP(mesh, "load_port_top");
      MFEM_VERIFY(loadPortArea > 0.0, "load_port_top has zero area.");
      MFEM_VERIFY(Rs > 0.0 && Rl > 0.0,
                  "Source and load impedances must be positive.");

      // Set material coefficients: relative dielectric permittivity is four,
      // and only trace/ground regions carry bulk conductivity.
      ConstantCoefficient minusOne(-1.0);
      ConstantCoefficient oneOverMu(1.0 / mu_);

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

      ConstantCoefficient airAdmittance(sqrt(epsilon_ / mu_));

      // Magnetic mass matrix.
      {
         ParBilinearForm form(&BFESpace);
         form.AddDomainIntegrator(new VectorFEMassIntegrator);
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

      // Assemble the fixed implicit-step Schur preconditioning matrix.
      // Material part: ME - h*Msigma + h*MABC. The AMS option also includes
      // (h*h/mu)*(curl E, curl v), approximating -h*h*CBE*MB^-1*CEB.
      // Here h is deltaT for BE and deltaT/2 for CN. The system itself is
      // unchanged; the two port terms are handled by the low-rank correction.
      {
         Vector dDomainCoeff(epsilon);
         dDomainCoeff.Add(-assembledDt, minusSigma);
         PWConstCoefficient pwDDomain(dDomainCoeff);
         ConstantCoefficient dBoundaryCoeff(assembledDt * sqrt(epsilon_ / mu_));
         ConstantCoefficient curlCoeff(assembledDt * assembledDt / mu_);

         ParBilinearForm form(&EFESpace);
         if (schurPreconditioner == "ams")
         {
            form.AddDomainIntegrator(new CurlCurlIntegrator(curlCoeff));
         }
         form.AddDomainIntegrator(new VectorFEMassIntegrator(pwDDomain));
         form.AddBoundaryIntegrator(new VectorFEMassIntegrator(dBoundaryCoeff), abcMarker);
         form.Assemble();
         form.Finalize();
         Dbase.reset(form.ParallelAssemble());
      }

      // Optionally write assembled matrices for offline inspection.
      if (printMatrix)
      {
         MB->Print("out/MBp");
         ME->Print("out/MEp");
         CEB->Print("out/CEBp");
         CBE->Print("out/CBEp");
         Msigma->Print("out/Msigmap");
         MABC->Print("out/MABCp");
         Dbase->Print("out/Dbasep");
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

      // Combine electric losses and build mass/spatial blocks for ML*u' = MR*u+s.
      M6 = make_unique<M6OperatorP>(comm, *Msigma, *MABC, *LFL, *LFS,
                                        Rl, loadPortArea,
                                        Rs, sourcePortArea);
      lhs11 = make_unique<Lhs11OperatorP>(*ME, *M6, assembledDt);

      ML = make_unique<BlockOperator>(trueOffsets);
      ML->SetBlock(0, 0, MB.get());
      ML->SetBlock(1, 1, ME.get());

      MR = make_unique<BlockOperator>(trueOffsets);
      MR->SetBlock(0, 1, CEB.get());
      MR->SetBlock(1, 0, CBE.get());
      MR->SetBlock(1, 1, M6.get());

      // Form the fixed-step implicit system used by every ODE stage solve.
      lhsOp = make_unique<LhsOperatorP>(*ML, *MR, *lhs11);
      lhsOp->SetDeltaT(assembledDt);

      previousK.SetSize(lhsOp->Height());
      previousK = 0.0;

      // Precondition the coupled solve using a Schur approximation and port
      // corrections; provide the electric FE space when AMS is selected.
      preconditioner = make_unique<SchurPreconditionerP>(
         comm, *lhsOp, *MB, *Dbase, *LFL, *LFS,
         assembledDt / (Rl * loadPortArea * loadPortArea),
         assembledDt / (Rs * sourcePortArea * sourcePortArea),
         schurPreconditioner == "ams" ? &EFESpace : nullptr);

      // Configure restarted flexible GMRES with independent block convergence
      // checks, a 1000-iteration cap, and restart dimension 150.
      linearSolver = make_unique<FGMRESSolver>(comm);
      linearSolver->SetOperator(*lhsOp);
      linearSolver->SetPreconditioner(*preconditioner);
      residualController = make_unique<BlockResidualControllerP>(
         comm, *lhsOp, *RHS, trueOffsets, outerSolverRelTol, 1.0e-12);
      linearSolver->SetController(*residualController);
      // The controller governs convergence for both equation blocks.
      linearSolver->SetRelTol(0.0);
      linearSolver->SetAbsTol(0.0);
      linearSolver->SetMaxIter(1000);
      linearSolver->SetKDim(150);
      linearSolver->SetPrintLevel(-1);
      linearSolver->iterative_mode = true;
   }

   // Expose the [B, E] block layout to callers.
   const Array<int> &TrueOffsets() const { return trueOffsets; }

   // Expand true DOFs to local FE grid functions, including shared DOFs,
   // for voltage measurements, field diagnostics, and visualization.
   void UpdateGridFunctions(const Vector &x)
   {
      Vector bTrue(const_cast<Vector &>(x), 0, bTrueSize);
      Vector eTrue(const_cast<Vector &>(x), bTrueSize, eTrueSize);
      BGF.SetFromTrueDofs(bTrue);
      EGF.SetFromTrueDofs(eTrue);
   }

   // Solve (ML - h*MR)*k = MR*x + source for the ODE stage derivative.
   // The ODE solver uses k to update the state; k is not the state itself.
   void ImplicitSolve(const real_t dt,
                      const Vector &x,
                      Vector &k) override
   {
      // The material smoother and port correction use a fixed implicit timestep.
      const real_t dt_error = abs(dt - assembledDt);
      MFEM_VERIFY(dt_error <= 1.0e-12 * max(assembledDt, real_t(1.0e-30)),
                  "PCBTraceOperatorP currently requires a fixed timestep.");

      lhsOp->SetDeltaT(dt);
      MR->Mult(x, *RHS);

      // MFEM supplies the endpoint for backward Euler and the midpoint for
      // ImplicitMidpointSolver, whose implicit dt is half the full step.
      // Endpoint-averaged forcing makes the latter exactly Crank-Nicolson
      // for ML*u' = MR*u + source(t), including a nonlinear source waveform.
      const real_t sourceVoltage = crankNicolson
         ? 0.5 * (SourceFunction(GetTime() - dt)
                  + SourceFunction(GetTime() + dt))
         : SourceFunction(GetTime());
      const real_t source = sourceVoltage / (Rs * sourcePortArea);
      RHS->GetBlock(1).Add(-source, *LFS);

      // Warm-start from the last converged derivative and solve the coupled system.
      k = previousK;
      linearSolver->Mult(*RHS, k);

      // Independently recompute the final true residual for diagnostic output.
      BlockVector residual(trueOffsets);
      lhsOp->Mult(k, residual);
      residual *= -1.0;
      residual += *RHS;

      for (int block = 0; block < 2; ++block)
      {
         const Vector &r = residual.GetBlock(block);
         // Report each equation block's residual, RHS scale, and derivative norm.
         const Vector &rhsBlock = RHS->GetBlock(block);
         const Vector solutionBlock(k, trueOffsets[block],
                                    trueOffsets[block + 1] - trueOffsets[block]);
         // These reductions must run on every MPI rank.
         const real_t residualNorm = std::sqrt(InnerProduct(comm, r, r));
         const real_t rhsNorm = std::sqrt(
            InnerProduct(comm, rhsBlock, rhsBlock));
         const real_t solutionNorm = std::sqrt(
            InnerProduct(comm, solutionBlock, solutionBlock));

         if (myid == 0)
         {
            cout << (block == 0 ? "B-row" : "E-row")
                 << " absolute residual = " << residualNorm
                 << ", RHS norm = " << rhsNorm
                 << (block == 0 ? ", B-block norm (k) = "
                     : ", E-block norm (k) = ")
                 << solutionNorm << '\n';
         }
      }

      // Retain the derivative only after both block tolerances have passed.
      const bool blocksConverged = residualController->HasConverged();
      if (blocksConverged)
      {
         previousK = k;
      }

      if (myid == 0)
      {
         cout << "Outer iterations = " << linearSolver->GetNumIterations()
              << ", initial norm = " << linearSolver->GetInitialNorm()
              << ", residual = " << linearSolver->GetFinalNorm()
              << ", converged = " << linearSolver->GetConverged() << '\n';
      }

      // Reject an unconverged stage rather than advancing with an inaccurate solve.
      MFEM_VERIFY(blocksConverged,
                  "Parallel outer solver failed the per-block residual tolerance.");
   }
};

} // namespace

int main(int argc, char *argv[])
{
   // Initialize distributed execution and hypre before creating MFEM objects.
   Mpi::Init(argc, argv);
   Hypre::Init();

   MPI_Comm comm = MPI_COMM_WORLD;
   const int myid = Mpi::WorldRank();
   const int num_procs = Mpi::WorldSize();

   if (myid == 0)
   {
      cout << "CPU workers (MPI processes): " << num_procs << endl;
   }

   // Use the CPU execution backend on every MPI rank.
   Device device("cpu");
   if (myid == 0) { device.Print(); }

   // Register mesh, physics, solver, refinement, and output command-line options.
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
   args.AddOption(&Rs, "-Rs", "--source-impedance",
                  "Source impedance [Ohm].");
   args.AddOption(&Rl, "-Rl", "--load-impedance",
                  "Load impedance [Ohm].");
   args.AddOption(&order, "-o", "--order",
                  "Finite element order.");
   args.AddOption(&schurPreconditioner, "-sp", "--schur-preconditioner",
                  "Schur approximation: mass (material smoothing) or "
                  "ams (curl coupling with auxiliary-space multigrid).");
   args.AddOption(&timeStep, "-ts", "--time-step",
                  "Time integration method: be (backward Euler, default) or "
                  "cn (Crank-Nicolson).");
   args.AddOption(&deltaT, "-dt", "--deltaT", "Time step.");
   args.AddOption(&endTime, "-et", "--endTime", "Final time.");
   args.AddOption(&outerSolverRelTol, "-rtol", "--relative-tolerance",
                  "Relative RHS-based tolerance for each outer FGMRES block.");
   args.AddOption(&refineDistance0, "-rd0", "--refine-distance0",
                  "First refinement distance from the trace; zero skips "
                  "this step.");
   args.AddOption(&refineDistance1, "-rd1", "--refine-distance1",
                  "Second refinement distance from the trace; zero skips "
                  "this step.");
   args.AddOption(&refineDistance2, "-rd2", "--refine-distance2",
                  "Third refinement distance from the trace; zero skips "
                  "this step.");
   args.AddOption(&saveInterval, "-si", "--save-interval",
                  "Output interval; zero disables time-step output. The "
                  "default is one timestep.");
   args.AddOption(&exportRefinedMesh,
                  "-erm", "--export-refined-mesh",
                  "-no-erm", "--no-export-refined-mesh",
                  "Export the refined mesh as MSH and VTK.");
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

   // Validate parsed options and resolve dependent defaults before assembly.
   if (!args.Good())
   {
      if (myid == 0) { args.PrintUsage(cout); }
      return 1;
   }
   if (timeStep != "be" && timeStep != "cn")
   {
      if (myid == 0)
      {
         cerr << "--time-step must be be or cn.\n";
      }
      return 1;
   }
   if (schurPreconditioner != "mass" && schurPreconditioner != "ams")
   {
      if (myid == 0) { cerr << "--schur-preconditioner must be mass or ams.\n"; }
      return 1;
   }
   crankNicolson = (timeStep == "cn");
   MFEM_VERIFY(functionIndex >= 0 && functionIndex <= 2,
               "functionIndex must be 0, 1, or 2.");
   MFEM_VERIFY(outerSolverRelTol > 0.0,
               "relative-tolerance must be positive.");
   MFEM_VERIFY(refineDistance0 >= 0.0,
               "refine-distance0 must be nonnegative.");
   MFEM_VERIFY(refineDistance1 >= 0.0,
               "refine-distance1 must be nonnegative.");
   MFEM_VERIFY(refineDistance2 >= 0.0,
               "refine-distance2 must be nonnegative.");
   if (isnan(saveInterval)) { saveInterval = deltaT; }
   MFEM_VERIFY(saveInterval >= 0.0,
               "save-interval must be nonnegative.");
   MFEM_VERIFY(isnan(fp1) || fp1 > 0.0,
               "functionparam1 must be positive.");
   MFEM_VERIFY(isnan(fp2) || fp2 > 0.0,
               "functionparam2 must be positive.");
   if (myid == 0) { args.PrintOptions(cout); }

   // Prepare the output directory using the parallel cleanup helper.
   CleanOutDirP(comm);

   // Load the serial mesh on each rank before refinement and partitioning.
   Mesh serialMesh(mesh_file, 1, 1);
   MFEM_VERIFY(serialMesh.Dimension() == 3,
               "This software requires a three-dimensional mesh.");
   if (myid == 0) 
   {
      cout << "**** Original Mesh" << endl;
      serialMesh.PrintInfo(); 
   }

   Array<int> &traceAttributes =
      serialMesh.attribute_sets.GetAttributeSet("trace");
   MFEM_VERIFY(traceAttributes.Size() == 1,
               "trace attribute set must have one attribute.");
   const int traceAttribute = traceAttributes[0];

   // Apply up to three refinement passes; rebuild trace vertices each pass
   // so later selections reflect the already refined mesh.
   const real_t refineDistances[] =
   {
      refineDistance0, refineDistance1, refineDistance2
   };
   for (int step = 0; step < 3; step++)
   {
      if (refineDistances[step] <= 0.0) { continue; }

      TraceDistanceRefiner refiner(serialMesh, traceAttribute);
      Array<int> marked;
      refiner.MarkElements(refineDistances[step], marked);
      if (myid == 0)
      {
         cout << "Refinement step " << step << ": refining "
              << marked.Size() << " elements within "
              << refineDistances[step] << " m of trace.\n";
      }
      serialMesh.GeneralRefinement(marked);
   }

   if (myid == 0) 
   {
      cout << "**** Refined Mesh" << endl;
      serialMesh.PrintInfo(); 
   }
  

   // Optionally export the complete refined mesh from rank zero.
   if (exportRefinedMesh && myid == 0)
   {
      serialMesh.Save("out/trace-2-ref.msh");
      ofstream vtk("out/trace-2-ref.vtk");
      vtk.precision(16);
      serialMesh.PrintVTK(vtk);
   }

   MPI_Barrier(comm);

   // Partition the refined mesh across MPI ranks for assembly and solves.
   ParMesh pmesh(comm, serialMesh);

   // Save one parallel mesh partition per MPI rank for offline GLVis use.
   // Load these together with fields written using the same rank suffix.
   {
      const string pmeshFile = RankFileName("out/pmesh", myid);
      ofstream pmeshOut(pmeshFile);
      MFEM_VERIFY(pmeshOut, "Could not open parallel mesh output file.");
      pmeshOut.precision(16);
      pmesh.Print(pmeshOut);
   }

   MFEM_VERIFY(order >= 1, "Order must be at least one.");

   // Use curl-conforming Nedelec elements for E and divergence-conforming
   // Raviart-Thomas elements for B, with compatible polynomial orders.
   ND_FECollection EFEC(order, 3);
   RT_FECollection BFEC(order - 1, 3);

   ParFiniteElementSpace EFESpace(&pmesh, &EFEC);
   ParFiniteElementSpace BFESpace(&pmesh, &BFEC);

   // Report global independent unknown counts, excluding shared-DOF duplicates.
   HYPRE_BigInt eGlobalDof = EFESpace.GlobalTrueVSize();
   HYPRE_BigInt bGlobalDof = BFESpace.GlobalTrueVSize();

   if (myid == 0)
   {
      cout << eGlobalDof << " global E-field true DOFs\n";
      cout << bGlobalDof << " global B-field true DOFs\n";
   }

   // Initialize the distributed state U = [B, E] and its output grid functions
   // to zero fields. Each rank stores its own true-DOF blocks.
   Array<int> trueOffsets(3);
   trueOffsets[0] = 0;
   trueOffsets[1] = BFESpace.GetTrueVSize();
   trueOffsets[2] = EFESpace.GetTrueVSize();
   trueOffsets.PartialSum();

   BlockVector U(trueOffsets); U = 0.0;

   ParGridFunction BGF(&BFESpace); BGF = 0.0;

   ParGridFunction EGF(&EFESpace); EGF = 0.0;

   // Assemble with the implicit stage size: full step for BE, half step for CN.
   PCBTraceOperatorP traceOp(comm, BFESpace, EFESpace,
                             BGF, EGF, crankNicolson ? deltaT / 2 : deltaT);
   traceOp.UpdateGridFunctions(U);

   // Register both fields and save the initial state in binary ParaView format.
   ParaViewDataCollection paraview("pcbtltsimp_fc", &pmesh);
   paraview.SetPrefixPath("out/ParaView");
   paraview.SetLevelsOfDetail(order);
   paraview.SetDataFormat(VTKFormat::BINARY);
   paraview.RegisterField("E", &EGF);
   paraview.RegisterField("B", &BGF);
   paraview.SetCycle(0);
   paraview.SetTime(0.0);
   paraview.Save();

   // Use backward Euler or implicit midpoint with endpoint-averaged forcing
   // inside ImplicitSolve to implement Crank-Nicolson for this linear system.
   unique_ptr<ODESolver> odeSolver;
   if (crankNicolson) { odeSolver = make_unique<ImplicitMidpointSolver>(); }
   else { odeSolver = make_unique<BackwardEulerSolver>(); }
   odeSolver->Init(traceOp);

   const vector<VoltagePlane> voltagePlanes = ReadVoltagePlanes(mesh_file, comm);
   vector<unique_ptr<ComputeVoltageP>> voltageMeasurements;
   for (const VoltagePlane &plane : voltagePlanes)
   {
      voltageMeasurements.push_back(make_unique<ComputeVoltageP>(EGF,
         plane.xp, plane.xm, plane.yp, plane.ym, plane.zp, plane.zm));
   }
   vector<real_t> voltages(voltageMeasurements.size());
   auto measureVoltages = [&]()
   {
      for (size_t i = 0; i < voltageMeasurements.size(); ++i)
      {
         voltages[i] = voltageMeasurements[i]->GetVoltage();
      }
   };
   auto printVoltages = [&]()
   {
      for (size_t i = 0; i < voltages.size(); ++i)
      {
         cout << voltages[i] << " " << voltagePlanes[i].name << "\n";
      }
   };

   // Track simulation steps and a separate schedule for live GLVis updates.
   real_t time = 0.0;
   int cycle = 0;
   int plotCount = 1;
   const int nbrOfPlot = 10;
   const real_t plotTimeInterval = endTime / nbrOfPlot;

   measureVoltages();

   // Measure and print the initial field state using global reductions.
   const real_t initialBmax = GlobalMax(BGF, comm);
   const real_t initialEmax = GlobalMax(EGF, comm);
   if (myid == 0)
   {
      cout << time << " time\n";
      printVoltages();
      cout << initialBmax << " BGF Max\n"
           << initialEmax << " EGF Max\n\n";
   }

   // Only rank zero may open this shared file: opening on every rank can
   // truncate rows already written by rank zero.
   ofstream file;

   if(myid == 0)
   {
    file.open("out/output.txt");
    if (!file)
    {
        cerr << "Could not open out/output.txt\n";
        MPI_Abort(comm, 1);
    }
   }

   if(myid == 0)
   {
      file << "# time";
      for (const VoltagePlane &plane : voltagePlanes) { file << ", " << plane.name; }
      file << ", RealTime\n";
      file << traceOp.GetTime();
      for (real_t voltage : voltages) { file << ", " << voltage; }
      file << ", 0" << endl;
   }

   // Measure compute time between saved outputs, excluding the save block.
   StopWatch timer;
   real_t nextSaveTime = saveInterval;
   timer.Start();

   // Advance fixed-size steps until reaching or passing endTime; the last
   // step is not shortened when endTime is not a multiple of deltaT.
   while (time <= endTime)
   {

      odeSolver->Step(U, time, deltaT);
      traceOp.SetTime(time);
      cycle++;

      

      // At each save threshold, refresh grid functions from U, write fields,
      // and record time, all plane voltages, and elapsed compute time.
      if (saveInterval > 0.0 && time >= nextSaveTime)
      {
         timer.Stop();
         traceOp.UpdateGridFunctions(U);
         paraview.SetCycle(cycle);
         paraview.SetTime(time);
         paraview.Save();
         measureVoltages();
         const real_t bmax = GlobalMax(BGF, comm);
         const real_t emax = GlobalMax(EGF, comm);

         if (myid == 0)
         {
            cout << time << " time\n";
            printVoltages();
            cout << bmax << " BGF Max\n"
                 << emax << " EGF Max\n"
                 << timer.RealTime() << " RealTime()\n\n";
            file << traceOp.GetTime();
            for (real_t voltage : voltages) { file << ", " << voltage; }
            file << ", " << timer.RealTime() << endl;
         }

         // Move the next threshold beyond the current time if a step crossed
         // multiple save intervals, then restart the compute timer.
         do { nextSaveTime += saveInterval; }
         while (nextSaveTime <= time);
         timer.Clear();
         timer.Start();
      }

      // Send the current grid functions to GLVis at the plot schedule.
      // These fields were last refreshed by the save block above.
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
