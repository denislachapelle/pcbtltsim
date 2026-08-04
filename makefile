#
# DL260612
# this file compile all programs developped while experimenting with mfem.
#

MFEM_DIR ?= /mnt/c/mfem-4.7
MFEM_DIR48 ?= /mnt/c/mfem/mfem-4.8
MFEM_BUILD_DIR ?= /mnt/c/mfem-4.7
MFEM_BUILD_DIR48 ?= /mnt/c/mfem/mfem-4.8

GMSH_DIR ?= /
#MFEM_DIR ?= /home/denislachapelle2003/fem/mfem-4.6
#MFEM_BUILD_DIR ?= /home/denislachapelle2003/fem/mfem-4.6

#COMMON_LIB = -L$(MFEM_BUILD_DIR)/miniapps/common -lmfem-common

all: pcbtltsim 

pcbtltsim: pcbtltsim.cpp mytools.cpp schurprec.cpp
	g++ -g -O0 -std=c++17 -fmax-errors=5 \
  -I/mnt/c/mfem/mfem-4.8 \
  -I/mnt/c/mfem/mfem-4.8/../SuiteSparse/include \
  -I$(MFEM_DIR48)/../hypre-2.33.0/src/hypre/include \
  pcbtltsim.cpp mytools.cpp schurprec.cpp \
  -L/mnt/c/mfem/mfem-4.8 -lmfem \
  -L/usr/lib/x86_64-linux-gnu \
  -lumfpack -lcholmod -lcamd -lccolamd -lcolamd -lamd -lklu -lsuitesparseconfig \
  -L$(MFEM_DIR48)/../hypre-2.33.0/src/hypre/lib -lHYPRE -L$(MFEM_DIR48)/../metis-4.0.3 -lmetis \
  -lblas -llapack -lmetis \
  -o pcbtltsim



