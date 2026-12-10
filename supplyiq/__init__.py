"""SupplyIQ – AI-powered demand forecasting & inventory optimisation platform."""
import os

# Statsmodels/numpy fits are tiny; multi-threaded BLAS only adds contention when we
# parallelise across SKUs with processes. Must be set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

__version__ = "1.0.0"
