FC ?= gfortran
FFLAGS ?= -O3 -fopenmp -ffree-line-length-none
SRC = src/mod.f90 src/allocate.f90 src/params.f90 src/rng.f90 src/FFT.f90 src/num_meth.f90 src/input_output.f90 src/postproc.f90 src/main.f90
spectralbars: $(SRC)
	$(FC) $(FFLAGS) -Jsrc -o $@ $(SRC)
clean:
	rm -f spectralbars src/*.mod
