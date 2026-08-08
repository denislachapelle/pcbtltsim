#
# DL260612
# this file compile all programs developped while experimenting with mfem.
#

MFEM_DIR48 ?= /mnt/c/mfem/mfem-4.8
MFEM_BUILD_DIR48 ?= /mnt/c/mfem/mfem-4.8

MFEM_P_DIR48 ?= /mnt/c/mfem/mfem-4.8p
MFEM_P_BUILD_DIR48 ?= /mnt/c/mfem/mfem-4.8p

GMSH_DIR ?= /

all: pcbtltsim pcbtltsimp

pcbtltsim: pcbtltsim.cpp mytools.cpp schurprec.cpp
	g++ -g -O0 -std=c++17 -fmax-errors=5 \
  -I$(MFEM_DIR48) \
  -I$(MFEM_DIR48)/../SuiteSparse/include \
  -I$(MFEM_DIR48)/../hypre-2.33.0/src/hypre/include \
  pcbtltsim.cpp mytools.cpp schurprec.cpp \
  -L$(MFEM_DIR48) -lmfem \
  -L/usr/lib/x86_64-linux-gnu \
  -lumfpack -lcholmod -lcamd -lccolamd -lcolamd -lamd -lklu -lsuitesparseconfig \
  -L$(MFEM_DIR48)/../hypre-2.33.0/src/hypre/lib -lHYPRE -L$(MFEM_DIR48)/../metis-4.0.3 -lmetis \
  -lblas -llapack -lmetis \
  -o pcbtltsim


pcbtltsimp: pcbtltsimp.cpp mytoolsp.cpp schurprecp.cpp
	mpicxx -g -O3 -std=c++17 -fmax-errors=5 \
  -I/mnt/c/mfem/mfem-4.8p \
  -I/mnt/c/mfem/SuiteSparse/include \
  -I/mnt/c/mfem/hypre-2.33.0/src/hypre/include \
  pcbtltsimp.cpp mytoolsp.cpp schurprecp.cpp \
  -L/mnt/c/mfem/mfem-4.8p -lmfem \
  -L/mnt/c/mfem/hypre-2.33.0/src/hypre/lib -lHYPRE \
  /mnt/c/mfem/metis-4.0.3/libmetis.a \
  -L/usr/lib/x86_64-linux-gnu \
  -lumfpack -lcholmod -lcamd -lccolamd -lcolamd \
  -lamd -lklu -lsuitesparseconfig \
  -lblas -llapack \
  -o pcbtltsimp




