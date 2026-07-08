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

//  Purpose
//  -------
//  This program simulates the transient electromagnetic behavior of a 3D
//  printed-circuit-board trace using MFEM. It builds the finite-element
//  discretization, solves the coupled field equations over time, and computes
//  the voltage/current response at the source and load ports.
//
//  Mathematical model
//  ------------------
//  The solver discretizes a time-dependent Maxwell-type formulation in the
//  electric-field and magnetic-field unknowns. In compact form, the system is
//  written as M_e dE/dt + K E = J(t) and M_b dB/dt + C B = 0, where the
//  operators represent the electric and magnetic field couplings, material
//  parameters, and the source/load excitation. The time stepping uses an
//  implicit update over the chosen time step deltaT.
//
//  Input and output ports
//  ----------------------
//  The source and load are modeled as boundary ports on the mesh. The code
//  assigns current excitation to the input port and load behavior to the
//  output port, then evaluates the resulting electric field and converts it
//  into voltages by integrating along the port path and dividing by the port
//  width.
//
//
//==============================================================================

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
real_t deltaT = 0.05e-9;  //time stepping delta.
real_t endTime = 1000e-9;

int order = 2;    // basis functions order.

   
// source and load impedance.
real_t Rs = 50.0;    // source impedance.
real_t Rl = 50.0;    // load impedance.

int functionIndex=0;    // select the source function.

int vis = 2; //glvis or gnuplot.

real_t fp1=NAN, fp2=NAN;   //source function parameters.

real_t mu_ = 1.256637061E-6;        //permeability, air and copper.
real_t epsilon_ = 8.8541878188e-12; //permittivity air and copper
real_t sigma_ = 59.59E6;            //copper conductivity at 20C.



void ExportForGnuplot(GridFunction &u, int ref_points, std::string &out) {

    Mesh *mesh = u.FESpace()->GetMesh();
   std::ostringstream ssout;
    // Integration rules can give us a uniform lattice of points
    // Or we can manually loop through the reference space
    for (int i = 0; i < mesh->GetNE(); i++) {
        ElementTransformation *T = mesh->GetElementTransformation(i);
        
        for (int j = 0; j < ref_points; j++) {
            // Create a local coordinate xi from -1 to 1
            double xi_val = -1.0 + 2.0 * j / (ref_points - 1);
            IntegrationPoint ip;
            ip.x = xi_val; // For 1D; for 2D use ip.y as well

            Vector phys_x;
            T->Transform(ip, phys_x); // Get physical coordinates
            
            double val = u.GetValue(i, ip); // Get the H2 interpolated value
            
            ssout << phys_x(0) << " " << val << "\n";
        }
        // Separate elements by a blank line for Gnuplot "with lines"
        ssout << "\n"; 
    }
    out = ssout.str();
}


FILE* CreatePlot5x2()
{
    FILE *gnuplotPipe = popen("gnuplot -persistent", "w");
    if (gnuplotPipe) {
      fprintf(gnuplotPipe, "set terminal qt size 1000,800 noraise title 'MFEM Simulation: V left, I right'\n");
      fprintf(gnuplotPipe, "set multiplot layout 5,2\n");
      
      // GLOBAL SETTINGS to save space
      fprintf(gnuplotPipe, "unset key\n");            // Fixes the "plot titles into key" warning
      
      // Enable secondary y-axis
      fprintf(gnuplotPipe, "set y2range [*:*]\n");
      fprintf(gnuplotPipe, "set yrange [-0.6:0.6]\n");
      fprintf(gnuplotPipe, "set y2range [-0.012:0.012]\n");

      fprintf(gnuplotPipe, "set rmargin 12\n"); 
      fprintf(gnuplotPipe, "set lmargin 10\n");     // optional symmetry / avoid clipping
      fprintf(gnuplotPipe, "set ytics nomirror\n"); // don't mirror left ticks to right
      fprintf(gnuplotPipe, "set y2tics\n");         // enable right axis ticks/labels
      fprintf(gnuplotPipe, "set y2tics nomirror\n");// keep right ticks independent
      fprintf(gnuplotPipe, "set y2format '%%.3g'\n");// ensure numeric labels show
    }
    return gnuplotPipe;
}

void PlotRow(FILE* gnuplotPipe, Mesh *mesh, std::string &VS, std::string &IS, double time)
{
   if (!gnuplotPipe) return;

    // Optional titles per row
    fprintf(gnuplotPipe,
        "set title 't = %.1f ns'\n", time * 1e9);

    // Plot V on left axis, I on right axis
    fprintf(gnuplotPipe,
        "plot '-' with lines lw 1.5 lc 'blue' axes x1y1, "
        "'-' with lines lw 1.5 lc 'red'  axes x1y2\n");

    // Voltage data
    fprintf(gnuplotPipe, "%s", VS.c_str());
    fprintf(gnuplotPipe, "e\n");

    // Current data
    fprintf(gnuplotPipe, "%s", IS.c_str());
    fprintf(gnuplotPipe, "e\n");

    fflush(gnuplotPipe);
}

void ClosePlot5x2(FILE* gnuplotPipe)
{
    if (gnuplotPipe) {
        fprintf(gnuplotPipe, "unset multiplot\n");
        pclose(gnuplotPipe); // Properly close the pipe
    }
}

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

typedef double (*SourceFunctionType)(const Vector x, double time);

class VsRsCoefficient : public Coefficient
{
   private:
      Vector zeroVec;
      double t, k;
      SourceFunctionType vs;
      
   public:
      VsRsCoefficient(double k_, SourceFunctionType vs_)
      : k(k_), vs(vs_)
      {
         zeroVec.SetSize(3);
         zeroVec=0.0;
      }

      void SetTime(real_t t_) {t = t_;}

    virtual double Eval(ElementTransformation &T, const IntegrationPoint &ip)
    {
      return k * vs(zeroVec, t);  // forcing term
    }
};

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


/*
class ComputeVoltage
{
private:
   

   string planeName;
   SubMesh port_submesh;
   string planeAttribute;
   ND_FECollection *FEC;
   FiniteElementSpace *FESpace;
   LinearForm *sub_lf, *parent_lf;
   GridFunction *eField, *portEField;
   TransferMap *transferMap, *reverseTransferMap;
   GridFunction *sub_gf, * parent_gf;
   real_t width;

   static SubMesh CreatePortSubMesh(Mesh *parentMesh, const string &planeName)
   {
      Array<int> &attrs = parentMesh->bdr_attribute_sets.GetAttributeSet(planeName);
      // not really a boundary but a 2d physical group in the 3d mesh domain,
      // but we can use CreateFromBoundary function.
      return SubMesh::CreateFromBoundary(*parentMesh, attrs);
   }

public:
   ComputeVoltage(GridFunction &eField_, const string &planeName_)
      : eField(&eField_), planeName(planeName_),
        port_submesh(CreatePortSubMesh(eField_.FESpace()->GetMesh(), planeName_)) 
   {
 
      cout << port_submesh.GetNE() << " " << planeName << " submesh number of element.\n";   

      FEC = new ND_FECollection(order, 3);
      FESpace = new FiniteElementSpace(&port_submesh, FEC);
      cout << FESpace->GetTrueVSize() << " FESpace->GetTrueVSize()." << "\n";



      sub_lf = new LinearForm(FESpace);
      Vector zDirVec(3); zDirVec(0) = 0.0; zDirVec(1) = 0.0; zDirVec(2) = 1.0;
      VectorConstantCoefficient zDir(zDirVec);
      sub_lf->AddDomainIntegrator(new VectorFEDomainLFIntegrator(zDir));
      sub_lf->Assemble();
      cout << sub_lf->Size() << " sub_lf->Size()." << "\n";
      MyPrintFile(sub_lf, printMatrix, "out/"+planeName+"_sub.txt");

      portEField = new GridFunction(FESpace);
      transferMap = new TransferMap(eField->FESpace(), FESpace);

      reverseTransferMap = new TransferMap(FESpace, eField->FESpace());
      sub_gf = new GridFunction(FESpace); *sub_gf = 0.0;
      parent_gf = new GridFunction(eField->FESpace()); *parent_gf = 0.0;
      *sub_gf = *sub_lf;
      reverseTransferMap->Transfer(*sub_gf, *parent_gf);
      parent_lf = new LinearForm(eField->FESpace());
      *parent_lf = 0.0;
      *parent_lf = *parent_gf;
      cout << parent_lf->Size() << " parent_lf->Size()." << "\n";
      MyPrintFile(parent_lf, printMatrix, "out/"+planeName+"_parent.txt");

      // Compute the plane width in the y direction.
      double ymin = std::numeric_limits<double>::max();
      double ymax = -std::numeric_limits<double>::max();
      for (int i = 0; i < port_submesh.GetNV(); i++)
      {
         const double *v = port_submesh.GetVertex(i);
         ymin = std::min(ymin, v[1]);
         ymax = std::max(ymax, v[1]);
      }
      width = ymax - ymin;

   }

   real_t GetVoltage()
   {
      // The voltage is the line integral between the ground plane and the trace.
      // the path is widen and convert to a surface integral and then divided by
      // the path width to get the voltage.

      transferMap->Transfer(*eField, *portEField);
      real_t result = InnerProduct(*sub_lf, *portEField) / width;
      return result;
   }

   LinearForm *GetSubmeshLinearForm() { return sub_lf; }

   LinearForm *GetParentLinearForm() { return parent_lf; }
   
   real_t GetWidth() { return width; }

};
*/


class ComputeVoltage
{
private:
   string planeName;
   LinearForm *lf;
   GridFunction *eField;
   PWVectorCoefficient *zDirCoeff;
   real_t width;
   Mesh *mesh;

public:
   ComputeVoltage(GridFunction &eField_, const string &planeName_)
      : eField(&eField_), planeName(planeName_)
   {
      mesh = eField_.FESpace()->GetMesh();

      lf = new LinearForm(eField_.FESpace());
      zDirCoeff = new PWVectorCoefficient(3);

      Vector yDirVec(3); yDirVec = 0.0; yDirVec(1) = 1.0;
      VectorConstantCoefficient yDirConst(yDirVec);

      Vector zeroVec(3); zeroVec = 0.0;
      VectorConstantCoefficient zeroConst(zeroVec);
 

      int max_attr = mesh->bdr_attributes.Max();
      for (int attr = 1; attr <= max_attr; attr++)
      {
         zDirCoeff->UpdateCoefficient(attr, zeroConst);
      }

      Array<int> attrs = mesh->bdr_attribute_sets.GetAttributeSet(planeName_);
      for (int i = 0; i < attrs.Size(); i++)
      {
         zDirCoeff->UpdateCoefficient(attrs[i], yDirConst);
      }

      Array<int> attrs_marker = mesh->bdr_attribute_sets.GetAttributeSetMarker(planeName_);
      lf->AddBoundaryIntegrator(new VectorFEBoundaryTangentLFIntegrator(*zDirCoeff));
      lf->Assemble();
      MyPrintFile(lf, printMatrix, "out/" + planeName + ".txt");

      double ymin = std::numeric_limits<double>::max();
      double ymax = -std::numeric_limits<double>::max();
      Array<int> bdr_verts;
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
      delete zDirCoeff;
   }

   real_t GetVoltage()
   {
      return InnerProduct(*lf, *eField) / width;
   }

   LinearForm *GetLinearForm() { return lf; }
   real_t GetWidth() { return width; }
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
   MixedBilinearForm  *M1, *M2, *M3;
   SparseMatrix M6;
   LinearForm *M4, *M5;
   Vector *POUT, *PIN;
   real_t areaGground, areaTrace;
   const real_t traceWidth = 1e-3; // 1mm trace width.
   Vector *oneIn, *oneOut;
   real_t Js, Jl; 
   Vector *bRhs, *eRhs, *bLhs, *eLhs;
   GMRESSolver *bSolver, *eSolver;
   GSSmoother *bPrec, *ePrec;

   ComputeVoltage *voltageInput, *voltageOutput;


  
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
      epsilon[attrs[0] - 1] = 4.0*epsilon_; // dielectric permittivity.
      PWConstCoefficient PWCCEpsilon(epsilon);
//
// conductivity.
//
      Vector minusSigma(BFESpace->GetMesh()->attributes.Max());
      minusSigma = 0.0;
      attrs = mesh->attribute_sets.GetAttributeSet("trace");
      minusSigma[attrs[0]-1] = - sigma_;
      attrs = mesh->attribute_sets.GetAttributeSet("ground");
      minusSigma[attrs[0]-1] = - sigma_;
      attrs = mesh->attribute_sets.GetAttributeSet("source_port");
      minusSigma[attrs[0]-1] = 0.0; // since J is forced.
      attrs = mesh->attribute_sets.GetAttributeSet("load_port");
      minusSigma[attrs[0]-1] = 0.0; // since J is forced.
      attrs = mesh->attribute_sets.GetAttributeSet("dielectric");
      minusSigma[attrs[0]-1] = - 1e-6;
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

Array<int> &attrs_load = BFESpace->GetMesh()->attribute_sets.GetAttributeSet("load_port");

for (int i = 0; i < attrs_load.Size(); i++)
{
    jLoadCoeff->UpdateCoefficient(attrs_load[i], *zDirCoeff);     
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

      voltageInput = new ComputeVoltage(*EGF, "plane_vin");
      voltageOutput = new ComputeVoltage(*EGF, "plane_vout");

      M6 = M3->SpMat();
      MFEM_VERIFY(M6.Height() == M3->Height(), "M6.Height() != M3->Height()");
      MFEM_VERIFY(M6.Width() == M3->Width(), "M6.Width() != M3->Width()");
      SparseMatrix temp1(M6.Height(), M6.Width());
      OuterProduct(*M4, *(voltageInput->GetLinearForm()), temp1);
      M6.Add(1.0/(ComputeArea(*mesh, "port_in") * Rs * voltageInput->GetWidth()), temp1);
      SparseMatrix temp2(M6.Height(), M6.Width());
      OuterProduct(*M5, *(voltageOutput->GetLinearForm()), temp2);
      M6.Add(1.0/(ComputeArea(*mesh, "port_out") * Rl * voltageOutput->GetWidth()), temp2);

      bPrec = new GSSmoother(MB->SpMat());
      bSolver = new GMRESSolver;
      bSolver->SetOperator(MB->SpMat());
      bSolver->SetPreconditioner(*bPrec);
      bSolver->SetRelTol(1e-8);
      bSolver->SetAbsTol(0.0);
      bSolver->SetMaxIter(5000);
      bSolver->SetPrintLevel(1);

      ePrec = new GSSmoother(ME->SpMat());
      eSolver = new GMRESSolver;
      eSolver->SetOperator(ME->SpMat());
      eSolver->SetPreconditioner(*ePrec);
      eSolver->SetRelTol(1e-8);
      eSolver->SetAbsTol(0.0);
      eSolver->SetMaxIter(5000);
      eSolver->SetPrintLevel(1);
   }

   virtual void ImplicitSolve(const real_t dt, const Vector &x, Vector &k)
   {

      Vector bIn(const_cast<Vector&>(x), 0, bNbrDof);
      Vector eIn(const_cast<Vector&>(x), bNbrDof, eNbrDof);
      Vector bOut(k, 0, bNbrDof); bOut=0.0;
      Vector eOut(k, bNbrDof, eNbrDof); eOut=0.0;  
            
      //
      // Compute dB/dt.
      //
      M1->Mult(eIn, *bRhs);
      bSolver->Mult(*bRhs, bOut);

      //
      // Compute Js and Jl.
      //
      real_t SourceCurrent = (SourceFunction(*zero3D, GetTime()) - voltageInput->GetVoltage()) / Rs ; 
      Js = SourceCurrent / sourcePortArea;
      
      // The load current is taken as negative because the load current density
      // is directed along -z, opposite to the source injection direction.
      real_t LoadCurrent = (voltageOutput->GetVoltage()) / Rl ; 
      Jl = - LoadCurrent / loadPortArea;

      //
      // Compute dE/dt.
      //
      M2->Mult(bIn, *eRhs);
      M3->AddMult(eIn, *eRhs);

      eRhs->Add(Js, *M4);
      
      eRhs->Add(Jl, *M5);

      eSolver->Mult(*eRhs, eOut);

      cout << GetTime() << " GetTime()\n";
      cout << voltageInput->GetVoltage() << " voltageInput->GetVoltage()\n";
      cout << voltageOutput->GetVoltage() << " voltageOutput->GetVoltage()\n";
      cout << "\n";
      getchar();
      
        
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
   args.AddOption(&testComputeVoltageClass, "-tcvp", "--tcvp", "-notcvp", "--notcvp",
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
   int eNbrDof = EFESpace->GetTrueVSize(); 
   cout << eNbrDof << " E-field degree of freedom\n";   

   RT_FECollection *BFEC;
   BFEC = new RT_FECollection(order-1, 3);
   FiniteElementSpace *BFESpace;
   BFESpace = new FiniteElementSpace(&mesh, BFEC);
   int bNbrDof = BFESpace->GetTrueVSize(); 
   cout << bNbrDof << " B-field degree of freedom\n";   

   //
   //prepare the unknow U vector [B E]^T and GridFunction for E and B.
   //
   Vector U(bNbrDof + eNbrDof);
   U = 0.0;
   
   GridFunction *BGF, *EGF;
   EGF = new GridFunction(EFESpace);
   BGF = new GridFunction(BFESpace);
   // rebuild GFR and GFI from x.
   BGF->MakeRef(BFESpace, U, 0);
   EGF->MakeRef(EFESpace, U, bNbrDof);


   if(testComputeVoltageClass)
   {
      ComputeVoltage *voltageInput, *voltageOutput;
      voltageInput = new ComputeVoltage(*EGF, "plane_vin");
      voltageOutput = new ComputeVoltage(*EGF, "plane_vout");

      mfem::Vector v(3); v = 0.0; v(2) = 1.0;   // z direction
      mfem::VectorConstantCoefficient v_coeff(v);
      EGF->ProjectCoefficient(v_coeff);
      cout << "Test report\n";
      cout << voltageInput->GetVoltage() << " voltageInput->GetVoltage()\n";
      cout << voltageOutput->GetVoltage() << " voltageOutput->GetVoltage()\n";
      cout << "\n";
/*
      //test using parent linear form.
      cout << "Test report using parent linear form\n";
      cout << InnerProduct(*(voltageInput->GetParentLinearForm()), *EGF) / voltageInput->GetWidth() << " voltageInput->GetVoltage()\n";
      cout << InnerProduct(*(voltageOutput->GetParentLinearForm()), *EGF) / voltageOutput->GetWidth() << " voltageOutput->GetVoltage()\n";
      cout << "\n";
*/
      return 0; //stop the program.
   }


   if(testOuterProduct)
   {
      Vector v1(3); v1 = 0.0; v1(0) = 1.0; v1(1) = 3.0; v1(2) = 5.0; 
      Vector v2(4); v2 = 0.0; v2(0) = 7.0; v2(1) = 11.0; v2(3) = 13.0;
      SparseMatrix M(v1.Size(), v2.Size());
      OuterProduct(v1, v2, M);
      MyPrintFile(&M, printMatrix, "out/OuterProduct.txt");
      return 0; //stop the program.
   }
      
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
   
   FILE* gnuplotPipe;
   if(vis==2) gnuplotPipe = CreatePlot5x2();

   BackwardEulerSolver solver;
   solver.Init(*traceOp);

   while(1)
   {
      //Save in a Vector for testing SourceFunction.
      if(sourceFunctionCounter<sourceFunctionVector.Size())
      {
         sourceFunctionVector[sourceFunctionCounter++] = SourceFunction(Zero, time);  
      }

      real_t dt = deltaT;
      solver.Step(U, time,  dt);


      
      if(time/plotTimeInterval > 1.0*plotCount)
      {
         Glvis(&mesh, EGF, "EGF", 8, "keys 'caRR'" );
         Glvis(&mesh, BGF, "BGF", 8, "keys 'caRR'" );
         
        
         plotCount++;
         if (time>endTime) break;
        
      }

   }

      //  if(vis==2) ClosePlot5x2(gnuplotPipe);

         delete BGF;
         delete EGF;
      
         MyPrintFile(&sourceFunctionVector, printMatrix, "out/sourcefunction.txt" );
   
   return 0;
}
