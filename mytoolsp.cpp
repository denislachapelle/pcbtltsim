#include "mytoolsp.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

using namespace mfem;

std::string RankFileName(const std::string &base, int rank)
{
   std::ostringstream os;
   os << base << '.' << std::setfill('0') << std::setw(6) << rank;
   return os.str();
}

void CleanOutDirP(MPI_Comm comm, const std::string &directory)
{
   int myid = 0;
   MPI_Comm_rank(comm, &myid);

   if (myid == 0)
   {
      const std::string command = "rm -f " + directory + "/*";
      int ret = std::system(command.c_str());
   }
   MPI_Barrier(comm);
}

void PGlvis(int plotCount, int myid,
            int num_procs,
            ParMesh *mesh,
            ParGridFunction *gf,
            const std::string &title,
            int precision,
            const std::string &keys)
{
   char vishost[] = "localhost";
   const int visport = 19916;

   socketstream sol_sock(vishost, visport);
   sol_sock.precision(precision);
   sol_sock << "parallel " << num_procs << ' ' << myid << '\n';
   sol_sock << "solution\n" << *mesh << *gf
            << "window_title '" << title << "'"
            << keys << std::flush;

   // used with glvis -np x -m <mesh file> -g <solution file>

   const std::string filename = RankFileName("glvis/" + title + std::to_string(plotCount) + ".gf", myid);
   std::ofstream out(filename);
   out.precision(precision);
   gf->Save(out);
}

real_t GlobalMax(const ParGridFunction &gf, MPI_Comm comm)
{
   const real_t local_max = gf.Max();
   real_t global_max = local_max;
   MPI_Allreduce(&local_max, &global_max, 1,
                 MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);
   return global_max;
}
