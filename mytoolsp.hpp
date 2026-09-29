#ifndef MYTOOLSP_HPP
#define MYTOOLSP_HPP

#include "mfem.hpp"

#include <string>

std::string RankFileName(const std::string &base, int rank);

void CleanOutDirP(MPI_Comm comm, const std::string &directory = "out");

void PGlvis(int plotCount,
            int myid,
            int num_procs,
            mfem::ParMesh *mesh,
            mfem::ParGridFunction *gf,
            const std::string &title,
            int precision = 8,
            const std::string &keys = " keys 'mmcj'",
            const std::string &directory = "out");

mfem::real_t GlobalMax(const mfem::ParGridFunction &gf, MPI_Comm comm);

#endif // MYTOOLSP_HPP
