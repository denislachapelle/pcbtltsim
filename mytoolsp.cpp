#include "mytoolsp.hpp"

#include <filesystem>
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
      try
      {
         // Keep the output directory, but remove all entries recursively,
         // including hidden files and directories from previous runs.
         std::filesystem::create_directories(directory);
         for (const auto &entry : std::filesystem::directory_iterator(directory))
         {
            std::filesystem::remove_all(entry.path());
         }
      }
      catch (const std::filesystem::filesystem_error &error)
      {
         MFEM_ABORT("Could not clear output directory: " << error.what());
      }
   }
   MPI_Barrier(comm);
}

void PGlvis(int plotCount,
            int myid,
            int num_procs,
            ParMesh *mesh,
            ParGridFunction *gf,
            const std::string &title,
            int precision,
            const std::string &keys,
            const std::string &directory)
{
   char vishost[] = "localhost";
   const int visport = 19916;

   socketstream sol_sock(vishost, visport);
   sol_sock.precision(precision);
   sol_sock << "parallel " << num_procs << ' ' << myid << '\n';
   sol_sock << "solution\n" << *mesh << *gf
            << "window_title '" << title << "'"
            << keys << std::flush;

   const std::string filename = RankFileName(
      directory + "/" + title + std::to_string(plotCount) + ".gf", myid);
   std::ofstream out(filename);
   MFEM_VERIFY(out, "Could not open grid function output file: " << filename);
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
