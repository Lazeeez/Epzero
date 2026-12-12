FROM ann-benchmarks

# Epzero picks its SIMD kernels (AVX2, AVX-512, NEON) at run time, so the published wheel is fast on
# any CPU. Pinned, so a run can be reproduced.
RUN pip install epzero==1.3.0
RUN python3 -c "import epzero; assert epzero.__version__ == '1.3.0'; print('epzero', epzero.__version__, epzero.simd_level())"
