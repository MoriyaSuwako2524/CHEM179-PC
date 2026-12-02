# Chem179 HF performance module: one Linux toolchain for every stage that runs on a laptop.
# Builds natively on x86-64 and on Apple Silicon (arm64) from the same file.
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential make git curl ca-certificates \
        openmpi-bin libopenmpi-dev \
        linux-perf \
    && rm -rf /var/lib/apt/lists/*

# Rust toolchain (stage 2b, stage 4 Rayon)
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path \
    && chmod -R a+rwX /opt/rustup /opt/cargo

# A virtual environment: `maturin develop` refuses to install into a Python without one
ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:/opt/cargo/bin:${PATH}
RUN python -m venv /opt/venv \
    && pip install --no-cache-dir numpy scipy pandas pytest ruff pybind11 maturin mpi4py

# The container user is root; Open MPI refuses to start as root unless told it is fine,
# and a laptop container may have fewer cores than the ranks we ask for.
ENV OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_rmaps_base_oversubscribe=1

# Single-threaded BLAS unless a stage asks for more threads
ENV OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
