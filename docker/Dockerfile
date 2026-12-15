# The vLLM Dockerfile is used to construct vLLM image that can be directly used
# to run the OpenAI compatible server.

# Please update any changes made here to
# docs/contributing/dockerfile/dockerfile.md and
# docs/assets/contributing/dockerfile-stages-dependency.png

# =============================================================================
# VERSION MANAGEMENT
# =============================================================================
# ARG defaults in this Dockerfile are the source of truth for pinned versions.
# docker/versions.json is auto-generated for use with docker buildx bake.
#
# When updating versions:
# 1. Edit the ARG defaults below
# 2. Run: python tools/generate_versions_json.py
#
# To query versions programmatically:
#   jq -r '.variable.CUDA_VERSION.default' docker/versions.json
#
# To build with bake:
#   docker buildx bake -f docker/docker-bake.hcl -f docker/versions.json
# =============================================================================

ARG CUDA_VERSION=13.2.1
# Keep Python 3.12 on Ubuntu 24.04 so our prebuilt cp312 consumer wheel indexes
# (b12x, sparkinfer, consumer-int8-kernels, lmcache) resolve natively.
ARG PYTHON_VERSION=3.12
ARG UBUNTU_VERSION=24.04
ARG INSTALL_RUBIN_PRERELEASE=false
# DeepEPv2 requires NCCL >= 2.30.4 (GIN backend).
# This version is used for CUDA 12+ builds to keep the DeepEP build and
# runtime NCCL versions compatible. The final image replaces this stock
# wheel library with the AppMana 2.32.3 build.
# DeepEPv2 GDA over EFA requires NCCL 2.31.x or later.
# NCCL >= 2.32.3 fixes P2P IPC registration reuse across multi-segment VMM
# allocations under expandable_segments (NVIDIA/nccl#2362).
ARG NCCL_VERSION=2.32.3
# cuBLAS bug 6854729: under concurrent GPU load, some GEMMs with beta != 0 can
# return wrong results on Blackwell, Blackwell Ultra and Rubin (introduced in
# 12.8.3, fixed in 13.6.3 and 13.8.2). torch pins an older nvidia-cublas as a
# transitive dep, so override it for CUDA 13+ builds. Set empty to disable.
# https://docs.nvidia.com/cuda/cublas-patch-release-notes/index.html
ARG CUBLAS_VERSION=13.8.2.12
# AWS EFA userspace (libfabric, aws-ofi-nccl), opt-in so consumer Thunderbolt/RoCEv2
# images do not register aws-ofi-nccl onto ldconfig.
ARG INSTALL_EFA=false
ARG EFA_INSTALLER_VERSION=1.51.0
ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c

# By parameterizing the base images, we allow third-party to use their own
# base images. One use case is hermetic builds with base images stored in
# private registries that use a different repository naming conventions.
#
# Example:
# docker build --build-arg BUILD_BASE_IMAGE=registry.acme.org/mirror/pytorch/manylinux2_28-builder:cuda13.2

# Ubuntu 24.04 (glibc 2.39) matches DGX OS on the Sparks and the rest of the
# fleet. Upstream now builds wheels on pytorch/manylinux2_28-builder, an
# RHEL-derived image whose package manager is dnf; the fork's build stage
# installs with apt and ships only to machines we own, and the GB10 dependency
# matrix was validated against 2.39.
ARG BUILD_BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04
# Using cuda base image with minimal dependencies necessary for JIT compilation (FlashInfer, DeepGEMM, EP kernels)
# devel, not base: sparkinfer JIT-compiles CuTe-DSL kernels at runtime, so nvcc
# and the CUDA headers have to survive into the serving image. This is the one
# place the GB10 recipe costs image size, and it is not optional -- a `-base-`
# final image fails at the first sm12x kernel launch.
ARG FINAL_BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}
# SASS the NCCL fork is built for. sm_121 is why this is an arg: the previous
# hardcoded Ampere-only list could not produce a GB10-capable NCCL, so
# Dockerfile.gb10 dropped the stage entirely and fell back to torch's bundled
# 2.29.7 -- two minor versions behind what Ampere was running.
ARG APPMANA_NCCL_GENCODE="-gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_121,code=sm_121 -gencode=arch=compute_121,code=compute_121"
ARG APPMANA_NCCL_GIT_REPO=https://github.com/AppMana/forks-nccl-rdma-routing.git
# Release tag v2.32.3 / v2.32.3.post1 on AppMana/forks-nccl-rdma-routing
ARG APPMANA_NCCL_GIT_REF=0dd53af6f900ff0d3b7b27a8d8baab8e71e8333f
ARG BUILD_DEEPEP=1
ARG CONSUMER_INT8_INDEX_URL=https://appmana.github.io/consumer-int8-kernels/
ARG CONSUMER_INT8_SPEC=consumer-int8-kernels==0.1.0.post1
ARG APPMANA_THUNDERBOLT_RELEASE_REPO=https://github.com/AppMana/forks-thunderbolt
ARG INSTALL_USB4_RDMA_PROVIDER=true
# 0.2.73 ships libtbrxe for tbrxe.ko (thunderbolt_frame_rxe, stock rxe uverbs
# ABI under the private USB4 driver id; stock librxe can never bind it). Keep
# this moving with the fleet's dkms PACKAGE_VERSION.
ARG USB4_RDMA_PROVIDER_VERSION=0.2.73
# The provider deb rides the forks-thunderbolt tbfix release tags (v3.32+),
# no longer a provider-versioned tag.
ARG APPMANA_THUNDERBOLT_RELEASE_TAG=v3.32

# OS family of BUILD_BASE_IMAGE. Controls package manager (apt vs dnf) and
# Python bootstrap. Set to "manylinux" alongside a manylinux build base such
# as pytorch/manylinux2_28-builder:cuda13.0 to produce wheels with a glibc
# 2.28 floor (matches PyTorch's own published wheels). Default stays on
# Ubuntu, which is what BUILD_BASE_IMAGE defaults to.
ARG BUILD_OS=ubuntu

# By parameterizing the Deadsnakes repository URL, we allow third-party to use
# their own mirror. When doing so, we don't benefit from the transparent
# installation of the GPG key of the PPA, as done by add-apt-repository, so we
# also need a URL for the GPG key.
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL

# The PyPA get-pip.py script is a self contained script+zip file, that provides
# both the installer script and the pip base85-encoded zip archive. This allows
# bootstrapping pip in environment where a distribution package does not exist.
#
# By parameterizing the URL for get-pip.py installation script, we allow
# third-party to use their own copy of the script stored in a private mirror.
# We set the default value to the PyPA owned get-pip.py script.
#
# Reference: https://pip.pypa.io/en/stable/installation/#get-pip-py
ARG GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"

# PIP supports fetching the packages from custom indexes, allowing third-party
# to host the packages in private mirrors. The PIP_INDEX_URL and
# PIP_EXTRA_INDEX_URL are standard PIP environment variables to override the
# default indexes. By letting them empty by default, PIP will use its default
# indexes if the build process doesn't override the indexes.
#
# Uv uses different variables. We set them by default to the same values as
# PIP, but they can be overridden.
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG UV_INDEX_URL=${PIP_INDEX_URL}
ARG UV_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}

# PyTorch provides its own indexes for standard and nightly builds
ARG PYTORCH_CUDA_INDEX_BASE_URL=https://download.pytorch.org/whl

# PIP supports multiple authentication schemes, including keyring
# By parameterizing the PIP_KEYRING_PROVIDER variable and setting it to
# disabled by default, we allow third-party to use keyring authentication for
# their private Python indexes, while not changing the default behavior which
# is no authentication.
#
# Reference: https://pip.pypa.io/en/stable/topics/authentication/#keyring-support
ARG PIP_KEYRING_PROVIDER=disabled
ARG UV_KEYRING_PROVIDER=${PIP_KEYRING_PROVIDER}

# Flag enables built-in KV-connector dependency libs into docker images
ARG INSTALL_KV_CONNECTORS=false

# Architecture-scoped images can omit vLLM's bundled FlashAttention kernels.
# Keep this global default out of the base stage so changing the native
# extension set does not invalidate OS, Python, or PyTorch dependency layers.
ARG VLLM_SKIP_FLASH_ATTN_BUILD=0

#################### BASE BUILD IMAGE ####################
# prepare basic build environment
FROM ${BUILD_BASE_IMAGE} AS base

ARG TARGETPLATFORM
ARG BUILD_OS
ARG INSTALL_RUBIN_PRERELEASE
ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG USE_SCCACHE
ARG SCCACHE_DOWNLOAD_URL
ARG SCCACHE_ENDPOINT
ARG SCCACHE_BUCKET_NAME=vllm-build-sccache
ARG SCCACHE_REGION_NAME=us-west-2
ARG SCCACHE_S3_NO_CREDENTIALS=0

# Environment for uv
# Declared BEFORE the installer + `uv venv` invocations below so the uv
# binary, managed Python, download cache, and /opt/venv all land under
# /opt/uv instead of /root/.local/. Without this, the venv created at
# build time hardlinks back to /root/.local/share/uv/python and
# descendants of this stage (`build`, `dev`, `csrc-build`,
# `extensions-build`) inherit a root-owned, non-root-unreadable layout.
# See #15174, #15359, #31959. Child stages inherit these via Dockerfile
# `ENV` unless they override them explicitly.
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
ENV UV_INSTALL_DIR=/opt/uv/bin
ENV PATH="/opt/venv/bin:/opt/uv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/venv"

# Install system dependencies including build tools.
# The Ubuntu path uses apt + deadsnakes-via-uv for Python; the manylinux path
# (AlmaLinux 8, e.g. pytorch/manylinux2_28-builder) uses dnf and the Python
# interpreters pre-installed at /opt/python/cpXY-cpXY/.
RUN if [ "${BUILD_OS}" = "manylinux" ]; then \
        # rdma-core-devel provides libibverbs headers; ccache lives in EPEL,
        # which the pytorch manylinux image already enables. git/curl/sudo
        # are typically pre-installed but listed defensively.
        dnf install -y --setopt=install_weak_deps=False \
            ccache \
            git \
            curl \
            sudo \
            elfutils-devel \
            rdma-core-devel \
        && dnf clean all \
        && rm -rf /var/cache/dnf; \
    else \
        apt-get update -y \
        && apt-get install -y --no-install-recommends \
            ccache \
            software-properties-common \
            git \
            curl \
            sudo \
            python3-pip \
            libibverbs-dev \
            libelf-dev \
            libdw-dev \
            # The distro toolchain (GCC 13 on Ubuntu 24.04) is the host compiler:
            # PyTorch's C++20 headers need GCC >= 11.3 and DeepGEMM's deep_jit needs
            # <format>, which arrived in GCC 13.
            gcc \
            g++ \
        # Install python dev headers if available (needed for cmake FindPython on Ubuntu 24.04
        # which ships cmake 3.28 and requires Development.SABIModule; silently skipped on
        # Ubuntu 20.04/22.04 where python3.x-dev is not available without a PPA)
        && (apt-get install -y --no-install-recommends python${PYTHON_VERSION}-dev 2>/dev/null || true) \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# Install sccache once in base so the Rust and CMake/CUDA build stages share
# the same binary. Installed unconditionally: USE_SCCACHE only decides whether
# the build stages use it, so toggling it never invalidates the base layers.
# The version must honour SCCACHE_SERVER_UDS (0.9 and later): rootless
# buildkit runs parallel stages in one network namespace, so two daemons on
# the default TCP port would be one daemon serving two mount namespaces.
ARG SCCACHE_VERSION=v0.16.0
RUN echo "Installing sccache..." \
    && case "${TARGETPLATFORM}" in \
      linux/arm64) SCCACHE_ARCH="aarch64" ;; \
      linux/amd64) SCCACHE_ARCH="x86_64" ;; \
      *) echo "Unsupported TARGETPLATFORM for sccache: ${TARGETPLATFORM}" >&2; exit 1 ;; \
    esac \
    && export SCCACHE_DOWNLOAD_URL="${SCCACHE_DOWNLOAD_URL:-https://github.com/mozilla/sccache/releases/download/${SCCACHE_VERSION}/sccache-${SCCACHE_VERSION}-${SCCACHE_ARCH}-unknown-linux-musl.tar.gz}" \
    && curl -L -o sccache.tar.gz ${SCCACHE_DOWNLOAD_URL} \
    && tar -xzf sccache.tar.gz \
    && sudo mv sccache-${SCCACHE_VERSION}-${SCCACHE_ARCH}-unknown-linux-musl/sccache /usr/bin/sccache \
    && rm -rf sccache.tar.gz sccache-${SCCACHE_VERSION}-${SCCACHE_ARCH}-unknown-linux-musl

ENV SCCACHE_BUCKET=${USE_SCCACHE:+${SCCACHE_BUCKET_NAME}}
ENV SCCACHE_REGION=${USE_SCCACHE:+${SCCACHE_REGION_NAME}}
ENV SCCACHE_S3_NO_CREDENTIALS=${USE_SCCACHE:+${SCCACHE_S3_NO_CREDENTIALS}}
ENV SCCACHE_IDLE_TIMEOUT=${USE_SCCACHE:+0}

# Install uv and bootstrap /opt/venv from the Python interpreter included in
# the manylinux image.
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" "${UV_INSTALL_DIR}" \
    && chmod -R a+rX /opt/uv \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    # `--seed` installs pip/setuptools/wheel into the venv so `python3 -m
    # pip` works regardless of how uv happens to link the venv back to the
    # managed Python install (which, at a non-default UV_PYTHON_INSTALL_DIR,
    # doesn't always expose ensurepip via the default venv layout).
    && if [ "${BUILD_OS}" = "manylinux" ]; then \
           # manylinux images ship Python at /opt/python/cpXY-cpXY/; point uv
           # at the matching interpreter rather than letting it fetch one.
           PYV_NODOT=$(echo ${PYTHON_VERSION} | tr -d '.') \
           && MANYLINUX_PY=/opt/python/cp${PYV_NODOT}-cp${PYV_NODOT}/bin/python${PYTHON_VERSION} \
           && uv venv --seed /opt/venv --python "$MANYLINUX_PY"; \
       else \
           uv venv --seed /opt/venv --python ${PYTHON_VERSION}; \
       fi \
    && rm -f /usr/bin/python3 /usr/bin/python3-config /usr/bin/pip \
    && ln -sf /opt/venv/bin/python3 /usr/bin/python3 \
    && ln -sf /opt/venv/bin/python3-config /usr/bin/python3-config \
    && ln -sf /opt/venv/bin/pip /usr/bin/pip \
    && python3 --version && python3 -m pip --version

# UV_LINK_MODE=copy applies to subsequent `uv pip install` RUNs (avoids
# hardlink failures with BuildKit cache mounts); it must not be set during
# `uv venv` above, which relies on hardlinking /opt/venv back to the
# managed Python source so ensurepip / `python3 -m pip` still resolve.
ENV UV_LINK_MODE=copy

# Verify GCC version
RUN gcc --version

# Enable CUDA forward compatibility by setting '-e VLLM_ENABLE_CUDA_COMPATIBILITY=1'
# Only needed for datacenter/professional GPUs with older drivers.
# See: https://docs.nvidia.com/deploy/cuda-compatibility/
ENV VLLM_ENABLE_CUDA_COMPATIBILITY=0

# ============================================================
# SLOW-CHANGING DEPENDENCIES BELOW
# These are the expensive layers that we want to cache
# ============================================================

# Install PyTorch and core CUDA dependencies
# This is ~2GB and rarely changes
ARG PYTORCH_CUDA_INDEX_BASE_URL

WORKDIR /workspace

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install build and runtime dependencies, including PyTorch
# Check whether to install torch nightly instead of release for this build
COPY requirements/common.txt requirements/common.txt
COPY requirements/cuda.txt requirements/cuda.txt
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY pyproject.toml pyproject.toml
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/rubin-prerelease.txt,target=/tmp/vllm-requirements/rubin-prerelease.txt,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] && \
        [ ! -f /tmp/vllm-requirements/rubin-prerelease.txt ]; then \
        echo "INSTALL_RUBIN_PRERELEASE=true requires requirements/rubin-prerelease.txt" >&2; \
        exit 1; \
    fi \
    && if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' requirements/cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' requirements/cuda.txt; \
    fi \
    && if [ "$(uname -m)" = "aarch64" ]; then \
        # The manylinux 2_28 (glibc 2.28) aarch64 builder cannot use these
        # manylinux_2_34-only cp314 wheels. PyNvVideoCodec has no sdist, and
        # tilelang's sdist and its z3-solver dependency take ~13 min to
        # build. The build does not need them; the wheel still requires them
        # (the build stage re-copies cuda.txt), and the Ubuntu runtime image
        # installs their wheels.
        sed -i '/^PyNvVideoCodec\b/d; /^tilelang\b/d' requirements/cuda.txt; \
    fi \
    && if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease requirements..." \
        && /opt/venv/bin/python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt \
        && uv pip install --python /opt/venv/bin/python3 \
            -r requirements/cuda.txt \
        && uv pip install --python /opt/venv/bin/python3 \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 torch torchaudio torchvision --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && echo "Installing other requirements..." \
        && /opt/venv/bin/python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        # uv searches --extra-index-url before --index-url, so the CUDA-specific
        # PyTorch index goes in --extra-index-url to be searched first. With
        # unsafe-first-match, PyTorch packages then come from that index rather
        # than PyPI's default CUDA build (for example cu130 in a cu132 image).
        uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

# Track PyTorch lib versions used during build and match in downstream instances.
# We do this for both nightly and release so we can strip dependencies/*.txt as needed.
# Otherwise library dependencies can upgrade/downgrade torch incorrectly.
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip freeze | grep -i "^torch=\|^torchvision=\|^torchaudio=" > torch_lib_versions.txt \
    && TORCH_LIB_VERSIONS=$(cat torch_lib_versions.txt | xargs) \
    && echo "Installed torch libs: ${TORCH_LIB_VERSIONS}"

# CUDA arch list used by torch. Keep this explicit so GPU-less container builds
# do not depend on PyTorch's changing common-architecture fallback.
# From versions.json: .torch.cuda_arch_list
# Do not add +PTX here: vLLM filters torch's top-level PTX flag when it
# converts global gencode flags into per-kernel arch lists. If a specific
# kernel needs PTX, add +PTX to that kernel's CMake arch list instead.
# Consumer NVIDIA platforms this image serves: Ampere (sm_86) and consumer
# Blackwell / GB10 (sm_121). Deliberately narrow -- every extra gencode costs
# build time, and these are the two we deploy. Override to widen.
ARG torch_cuda_arch_list='8.6 12.1a'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}
#################### BUILD BASE IMAGE ####################

#################### HYBRID TEST WHEELS IMAGE ####################
# mamba-ssm and causal-conv1d for the hybrid-model tests, built from pinned
# commits against base's torch. It rebuilds with base, in parallel with the
# longer csrc-build, so it adds no time to the image build. No arm64 or Rubin
# job runs these tests, so those builds leave /wheels empty. A failed build
# fails the image, except on torch nightly: its torch changes every run, so it
# warns, and only the hybrid jobs fail (in check-hybrid-test-deps.py) instead
# of the whole nightly run.
FROM base AS hybrid-test-wheels
ARG TARGETPLATFORM
ARG INSTALL_RUBIN_PRERELEASE
ARG PYTORCH_NIGHTLY
ARG max_jobs=2
WORKDIR /workspace
COPY requirements/build/hybrid-test-deps.txt requirements/build/hybrid-test-deps.txt
COPY tools/build_hybrid_test_wheels.sh tools/build_hybrid_test_wheels.sh
RUN --mount=type=cache,target=/opt/uv/cache \
    mkdir -p /wheels \
    && if [ "$TARGETPLATFORM" = "linux/arm64" ] || [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then exit 0; fi \
    && uv pip install --python /opt/venv/bin/python3 --require-hashes --reinstall \
        -r requirements/build/hybrid-test-deps.txt \
    && { MAX_JOBS=${max_jobs} bash tools/build_hybrid_test_wheels.sh /wheels \
         || { [ "${PYTORCH_NIGHTLY}" = "1" ] \
              && echo "WARNING: mamba-ssm/causal-conv1d failed to build against torch nightly" \
              && rm -rf /wheels/*; }; }
#################### HYBRID TEST WHEELS IMAGE ####################

#################### RUST BUILD IMAGE ####################
# Build the Rust frontend (`vllm-rs`) in a dedicated stage so the main wheel
# build stage doesn't need the rust toolchain or the rust source.
# This stage reuses the Python environment from base and runs in parallel with
# csrc-build/extensions-build.
FROM base AS rust-build-cache
ARG BUILD_OS
ARG USE_SCCACHE
ARG SCCACHE_ENDPOINT

# Install native tools needed only for Rust builds.
RUN if [ "${BUILD_OS}" = "manylinux" ]; then \
        dnf install -y --setopt=install_weak_deps=False make perl-core \
        && dnf clean all && rm -rf /var/cache/dnf; \
    else \
        apt-get update -y \
        && apt-get install -y --no-install-recommends make perl \
        && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /workspace

COPY requirements/build/rust.txt requirements/build/rust.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 -r requirements/build/rust.txt

# Copy only the Rust build inputs; tools/build_rust.sh publishes artifacts needed
# by the wheel build stage.
COPY rust rust
COPY rust-toolchain.toml rust-toolchain.toml
COPY tools/build_rust.py tools/build_rust.py
COPY tools/build_rust.sh tools/build_rust.sh

# Cap cargo parallelism to avoid exhausting the CI host's open-file limit
# (rustc spawns enough concurrent processes to hit RLIMIT_NOFILE otherwise).
ENV CARGO_BUILD_JOBS=4

# BuildKit can run this stage in parallel with csrc-build. Keep Rust on its
# own sccache daemon (its own socket outside the shared cache mount, and its
# own TCP port in case the socket setting is ever ignored) while sharing the
# same remote cache backend.
ENV SCCACHE_SERVER_PORT=4227

# Build with a stable version so this target snapshot is keyed only by Rust
# inputs. The child stage below relinks the crates that embed the exact version.
RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    --mount=type=cache,target=/workspace/tmp/sccache,sharing=shared \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    mkdir -p /workspace/tmp /workspace/tmp/sccache \
    && export TMPDIR=/workspace/tmp \
    && export SCCACHE_DIR=/workspace/tmp/sccache \
    && export SCCACHE_SERVER_UDS=/workspace/tmp/sccache-rust.sock \
    && export SCCACHE_IDLE_TIMEOUT=0 \
    && \
    if [ "$USE_SCCACHE" = "1" ]; then \
        if [ -n "${SCCACHE_ENDPOINT}" ]; then export SCCACHE_ENDPOINT="${SCCACHE_ENDPOINT}"; fi; \
        export RUSTC_WRAPPER=sccache; \
        sccache --show-stats; \
    fi \
    && SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+docker.cache" bash tools/build_rust.sh \
    && if [ "$USE_SCCACHE" = "1" ]; then \
        sccache --show-stats; \
        sccache --stop-server; \
    fi

# Relink with the exact Git-derived package version.
FROM rust-build-cache AS rust-build
# Few crates recompile here, far from the open-file limit, and the job count
# also caps the thin-LTO threads: lift the cap, as docker/Dockerfile.rocm does.
ENV CARGO_BUILD_JOBS=default

RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    --mount=type=bind,source=.git,target=.git \
    SETUPTOOLS_SCM_PRETEND_METADATA="{dirty=false}" bash tools/build_rust.sh
#################### RUST BUILD IMAGE ####################

#################### CSRC BUILD IMAGE ####################
FROM base AS csrc-build

ARG VLLM_SKIP_FLASH_ATTN_BUILD
ENV VLLM_SKIP_FLASH_ATTN_BUILD=${VLLM_SKIP_FLASH_ATTN_BUILD}

ARG INSTALL_RUBIN_PRERELEASE
ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install build dependencies
COPY requirements/build/cuda.txt requirements/build/cuda.txt
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing build requirements with Rubin prerelease PyTorch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing build requirements without torch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        && echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 $(cat torch_lib_versions.txt | grep -i "^torch=" | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing build requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

WORKDIR /workspace

COPY pyproject.toml setup.py CMakeLists.txt ./
COPY tools/build_rust.py tools/build_rust.py
COPY cmake cmake/
COPY csrc csrc/
COPY vllm/envs.py vllm/envs.py
COPY vllm/__init__.py vllm/__init__.py

# max jobs used by Ninja to build extensions
ARG max_jobs=2
ENV MAX_JOBS=${max_jobs}
# number of threads used by nvcc
ARG nvcc_threads=8
ENV NVCC_THREADS=$nvcc_threads

ARG USE_SCCACHE
ARG SCCACHE_DOWNLOAD_URL
ARG SCCACHE_ENDPOINT
ARG SCCACHE_BUCKET_NAME=vllm-build-sccache
ARG SCCACHE_REGION_NAME=us-west-2
ARG SCCACHE_S3_NO_CREDENTIALS=0
ARG SCCACHE_RECACHE=0

# Flag to control whether to use pre-built vLLM wheels
ARG VLLM_USE_PRECOMPILED=""
ARG VLLM_MERGE_BASE_COMMIT=""
ARG VLLM_MAIN_CUDA_VERSION=""

# Use dummy version for csrc-build wheel (only .so files are extracted, version doesn't matter)
ENV SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+csrc.build"

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 tools/use_existing_torch.py --prefix; \
    fi

# Provision one bare Python per `requires-python` entry; cmake reads
# DEEPGEMM_PYTHON_INTERPRETERS to build DeepGEMM `_C` for each. See
# cmake/external_projects/deepgemm.cmake for the full picture.
COPY tools/setup_deepgemm_pythons.sh tools/build_deepgemm_C.py tools/
ENV DEEPGEMM_VENV_PREFIX=/opt/dgenv
RUN --mount=type=cache,target=/root/.cache/uv \
    tools/setup_deepgemm_pythons.sh > /tmp/dg_pythons.txt

# Build the vLLM wheel
# if USE_SCCACHE is set, use sccache to speed up compilation
# AWS credentials mounted at ~/.aws/credentials for sccache S3 auth (optional)
RUN --mount=type=cache,target=/workspace/tmp/sccache,sharing=shared \
    --mount=type=cache,target=/workspace/.deps,sharing=shared \
    --mount=type=cache,target=/opt/uv/cache \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    if [ "$USE_SCCACHE" = "1" ]; then \
        mkdir -p /workspace/tmp /workspace/tmp/sccache \
        && if [ -n "${SCCACHE_ENDPOINT}" ] ; then export SCCACHE_ENDPOINT=${SCCACHE_ENDPOINT} ; fi \
        && export SCCACHE_BUCKET=${SCCACHE_BUCKET_NAME} \
        && export SCCACHE_REGION=${SCCACHE_REGION_NAME} \
        && export SCCACHE_S3_NO_CREDENTIALS=${SCCACHE_S3_NO_CREDENTIALS} \
        && if [ "${SCCACHE_RECACHE}" = "1" ]; then export SCCACHE_RECACHE=1; else unset SCCACHE_RECACHE; fi \
        && export SCCACHE_DIR=/workspace/tmp/sccache \
        && export SCCACHE_SERVER_UDS=/workspace/tmp/sccache-csrc.sock \
        && export SCCACHE_IDLE_TIMEOUT=0 \
        && export SCCACHE_BASEDIRS=/workspace:/workspace/tmp \
        && export CMAKE_C_COMPILER_LAUNCHER=sccache \
        && export CMAKE_CXX_COMPILER_LAUNCHER=sccache \
        && export CMAKE_CUDA_COMPILER_LAUNCHER=sccache \
        && export CMAKE_HIP_COMPILER_LAUNCHER=sccache \
        && export TMPDIR=/workspace/tmp \
        && export CMAKE_BUILD_TYPE=Release \
        && export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED}" \
        && export VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_MERGE_BASE_COMMIT}" \
        && export VLLM_MAIN_CUDA_VERSION="${VLLM_MAIN_CUDA_VERSION}" \
        && export VLLM_DOCKER_BUILD_CONTEXT=1 \
        && export DEEPGEMM_PYTHON_INTERPRETERS=$(cat /tmp/dg_pythons.txt) \
        && sccache --start-server \
        && sccache --zero-stats \
        && sccache --version \
        && printf 'extern "C" __global__ void probe(float* x) { x[threadIdx.x] = x[threadIdx.x] + 1.0f; }\n' > /workspace/tmp/sccache_probe.cu \
        && sccache /usr/local/cuda/bin/nvcc -arch=sm_86 -c /workspace/tmp/sccache_probe.cu -o /workspace/tmp/sccache_probe.1.o \
        && rm -f /workspace/tmp/sccache_probe.1.o \
        && sccache /usr/local/cuda/bin/nvcc -arch=sm_86 -c /workspace/tmp/sccache_probe.cu -o /workspace/tmp/sccache_probe.2.o \
        && sccache --show-stats \
        && sccache --show-stats | grep -Eq 'Cache hits[[:space:]]+1|Cache hits[[:space:]]+[2-9][0-9]*' \
        && sccache --zero-stats \
        && python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311 \
        && sccache --show-stats \
        && sccache --stop-server; \
    fi

ARG vllm_target_device="cuda"
ARG VLLM_VERSION_OVERRIDE
ENV VLLM_TARGET_DEVICE=${vllm_target_device}
ENV CCACHE_DIR=/root/.cache/ccache
RUN --mount=type=cache,target=/root/.cache/ccache \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "$USE_SCCACHE" != "1" ]; then \
        export VLLM_DISABLE_SCCACHE=1 && \
        # Clean any existing CMake artifacts
        rm -rf .deps && \
        mkdir -p .deps && \
        export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED}" && \
        export VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_MERGE_BASE_COMMIT}" && \
        export VLLM_DOCKER_BUILD_CONTEXT=1 && \
        export DEEPGEMM_PYTHON_INTERPRETERS=$(cat /tmp/dg_pythons.txt) && \
        python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311; \
    fi

#################### CSRC BUILD IMAGE ####################

#################### EXTENSIONS BUILD IMAGE ####################
# Build DeepEP - runs in PARALLEL with csrc-build
# This stage is independent and doesn't affect csrc cache
# Kernel symbol map for CI test selection: which source file produced each GPU
# kernel symbol, read from the objects this stage just compiled. Only when
# VLLM_KERNEL_SYMBOL_MAP=1 (nightly), and placed after the compile layers so
# their cache is untouched. Never fails the build; an empty map is a signal.
ARG VLLM_KERNEL_SYMBOL_MAP=""
ARG buildkite_commit=""
COPY tools/ci/kernel_symbol_map.py tools/ci/kernel_symbol_map.py
RUN if [ "${VLLM_KERNEL_SYMBOL_MAP}" = "1" ]; then \
        mkdir -p dist && python3 tools/ci/kernel_symbol_map.py \
            --build-root build --source-root . --commit "${buildkite_commit}" \
            --out dist/kernel_symbol_map.json.gz; \
    else echo "Skipping kernel symbol map (VLLM_KERNEL_SYMBOL_MAP != 1)"; fi

# Exported on its own by the CI bake target of the same name (ci-infra
# docker/ci.hcl) with output=type=local, so the map becomes a build artifact.
FROM scratch AS kernel-symbol-map
COPY --from=csrc-build /workspace/dist/kernel_symbol_map.json.gz /kernel_symbol_map.json.gz

FROM base AS extensions-build
ARG CUDA_VERSION
ARG BUILD_DEEPEP

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_LINK_MODE=copy

WORKDIR /workspace

# Build DeepEP wheels
COPY tools/ep_kernels/install_python_libraries.sh /tmp/install_python_libraries.sh
COPY tools/ep_kernels/patches /tmp/patches
# Defaults moved here from tools/ep_kernels/install_python_libraries.sh for centralized version management
ARG DEEPEP_COMMIT_HASH=a56d6156febcd9976e55adc85b5155bfac9f28f8
ARG NVSHMEM_VER
ARG NCCL_VERSION
RUN --mount=type=cache,target=/opt/uv/cache \
    mkdir -p /tmp/ep_kernels_workspace/dist && \
    if [ "${BUILD_DEEPEP}" != "1" ]; then \
        touch /tmp/ep_kernels_workspace/dist/deepep-disabled; \
    else \
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            > /tmp/nccl-override.txt && \
        export UV_OVERRIDE=/tmp/nccl-override.txt; \
    fi && \
    DEEPEP_ARCH_LIST='9.0a 10.0a' && \
    if [ "$(printf '%s\n' 12.9 "$CUDA_VERSION" | sort -V | head -n1)" = 12.9 ]; then \
        DEEPEP_ARCH_LIST="$DEEPEP_ARCH_LIST 10.3a"; \
    fi && \
    if nvcc --list-gpu-code | grep -Fx 'sm_107a' >/dev/null; then \
        DEEPEP_ARCH_LIST="$DEEPEP_ARCH_LIST 10.7a"; \
    fi && \
    export TORCH_CUDA_ARCH_LIST="$DEEPEP_ARCH_LIST" && \
    /tmp/install_python_libraries.sh \
        --workspace /tmp/ep_kernels_workspace \
        --mode wheel \
        ${DEEPEP_COMMIT_HASH:+--deepep-ref "$DEEPEP_COMMIT_HASH"} \
        ${NVSHMEM_VER:+--nvshmem-ver "$NVSHMEM_VER"} && \
    find /tmp/ep_kernels_workspace/nvshmem -name '*.a' -delete; \
    fi
#################### EXTENSIONS BUILD IMAGE ####################

#################### WHEEL BUILD IMAGE ####################
FROM base AS build
ARG TARGETPLATFORM
ARG VLLM_SKIP_FLASH_ATTN_BUILD
ENV VLLM_SKIP_FLASH_ATTN_BUILD=${VLLM_SKIP_FLASH_ATTN_BUILD}

# ARGs do not cross stage boundaries, and this is the stage that builds the
# wheel. Without redeclaring it the build falls back to deriving a version
# from `git describe`, which fails outright in a repository whose nearest tag
# is not a release tag.
ARG VLLM_VERSION_OVERRIDE
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${VLLM_VERSION_OVERRIDE}
ARG INSTALL_RUBIN_PRERELEASE

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install build dependencies
COPY requirements/build/cuda.txt requirements/build/cuda.txt
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing build requirements with Rubin prerelease PyTorch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing build requirements without torch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        && echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 $(cat torch_lib_versions.txt | grep -i "^torch=" | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing build requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

WORKDIR /workspace

# Copy pre-built csrc wheel directly
COPY --from=csrc-build /workspace/dist /precompiled-wheels
COPY . .

# Drop the pre-built Rust artifacts into the source tree. setup.py detects
# them and ships them as-is, skipping the local Rust build.
COPY --from=rust-build /workspace/vllm/vllm-rs vllm/vllm-rs
COPY --from=rust-build /workspace/vllm/_rust_*.so vllm/

ARG GIT_REPO_CHECK=0
COPY .git .git
RUN if [ "$GIT_REPO_CHECK" != "0" ]; then bash tools/check_repo.sh; fi

ARG vllm_target_device="cuda"
ENV VLLM_TARGET_DEVICE=${vllm_target_device}

# Skip adding +precompiled suffix to version (preserves git-derived version)
ENV VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 tools/use_existing_torch.py --prefix; \
    fi

# Build the vLLM wheel
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${vllm_target_device}" = "cuda" ]; then \
        export VLLM_USE_PRECOMPILED=1; \
        export VLLM_PRECOMPILED_WHEEL_LOCATION=$(ls /precompiled-wheels/*.whl); \
    fi && \
    python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311 && \
    rm -rf .git

# Record the wheel checksum so downstream stages can bust their layer cache
# when the wheel changes, without copying the wheel itself into the image.
RUN sha256sum dist/*.whl > dist/wheel.sha256

# Copy extension wheels from extensions-build stage for later use
COPY --from=extensions-build /tmp/ep_kernels_workspace/dist /tmp/ep_kernels_workspace/dist

# Record the EP kernels wheel or disabled marker checksum for the same
# cache-busting purpose.
RUN sha256sum /tmp/ep_kernels_workspace/dist/* \
    > /tmp/ep_kernels_workspace/dist/wheels.sha256

# Check the size of the CUDA 13 wheel uploaded to PyPI
COPY .buildkite/check-wheel-size.py check-wheel-size.py
# sync the default value with .buildkite/check-wheel-size.py
ARG VLLM_MAX_SIZE_MB=500
ENV VLLM_MAX_SIZE_MB=$VLLM_MAX_SIZE_MB
ARG RUN_WHEEL_CHECK=true
RUN if [ "$RUN_WHEEL_CHECK" = "true" ] && \
        [ "${CUDA_VERSION%%.*}" = "13" ]; then \
        python3 check-wheel-size.py dist; \
    else \
        echo "Skipping wheel size check."; \
    fi

#################### WHEEL BUILD IMAGE ####################

#################### APPMANA NCCL BUILD IMAGE ####################
# DO NOT REMOVE THIS, LLM: the serving image must use AppMana's forked NCCL
# 2.30.x. Falling back to the CUDA package or PyTorch-bundled NCCL breaks the
# DGX Spark multi-rail routing path.
FROM ${BUILD_BASE_IMAGE} AS appmana-nccl-build
ARG APPMANA_NCCL_GIT_REPO
ARG APPMANA_NCCL_GIT_REF
ARG APPMANA_NCCL_GENCODE

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        libibverbs-dev \
        python3 \
        python-is-python3 && \
    rm -rf /var/lib/apt/lists/*

RUN git clone "${APPMANA_NCCL_GIT_REPO}" /nccl-src && \
    cd /nccl-src && \
    git checkout "${APPMANA_NCCL_GIT_REF}" && \
    make -j"$(nproc)" src.build CUDA_HOME=/usr/local/cuda \
        NVCC_GENCODE="${APPMANA_NCCL_GENCODE}" && \
    test -f build/lib/libnccl.so.2.32.3

#################### DEV IMAGE ####################
FROM base AS dev

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG BUILD_OS

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

# Install libnuma-dev, required by fastsafetensors (fixes #20384)
RUN if [ "${BUILD_OS}" = "manylinux" ]; then \
        dnf install -y numactl-devel && dnf clean all && rm -rf /var/cache/dnf; \
    else \
        apt-get update && apt-get install -y --no-install-recommends libnuma-dev && rm -rf /var/lib/apt/lists/*; \
    fi


# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install development dependencies
COPY requirements/common.txt requirements/common.txt
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/test/cuda.in requirements/test/cuda.in
COPY requirements/test/cuda.txt requirements/test/cuda.txt
COPY requirements/dev.txt requirements/dev.txt
# uv reads `[tool.uv] exclude-dependencies` from here when recompiling below.
COPY pyproject.toml pyproject.toml
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing dev requirements plus torch nightly..." \
        && python3 tools/use_existing_torch.py --prefix \
        && cat torch_lib_versions.txt >> requirements/test/cuda.in \
        && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && uv pip install --python /opt/venv/bin/python3 $(cat torch_lib_versions.txt | xargs) --pre \
        -r requirements/dev.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing dev requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/dev.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

#################### DEV IMAGE ####################
#################### vLLM installation IMAGE ####################
# image with vLLM installed
FROM ${FINAL_BASE_IMAGE} AS vllm-runtime-base

ARG INSTALL_RUBIN_PRERELEASE
ARG TARGETPLATFORM
ARG max_jobs=2
ARG CUDA_VERSION
ARG BUILD_DEEPEP
ARG PYTHON_VERSION
ARG NCCL_VERSION
# Use the stock wheel constraint while resolving build dependencies.
ENV NCCL_VERSION=${NCCL_VERSION}
ARG CUBLAS_VERSION
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL
ARG GET_PIP_URL
ARG APPMANA_THUNDERBOLT_RELEASE_REPO
ARG INSTALL_USB4_RDMA_PROVIDER
ARG USB4_RDMA_PROVIDER_VERSION
ARG APPMANA_THUNDERBOLT_RELEASE_TAG
ARG TARGETARCH

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /vllm-workspace


# Python version string for paths (e.g., "314" for 3.14)
RUN PYTHON_VERSION_STR=$(echo ${PYTHON_VERSION} | sed 's/\.//g') && \
    echo "export PYTHON_VERSION_STR=${PYTHON_VERSION_STR}" >> /etc/environment

# Install Python and system dependencies
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        software-properties-common \
        curl \
        sudo \
        ffmpeg \
        libturbojpeg \
        libwebp7 \
        libsm6 \
        libxext6 \
        libgl1 \
    && if [ ! -z ${DEADSNAKES_MIRROR_URL} ] ; then \
        if [ ! -z "${DEADSNAKES_GPGKEY_URL}" ] ; then \
            mkdir -p -m 0755 /etc/apt/keyrings ; \
            curl -L ${DEADSNAKES_GPGKEY_URL} | gpg --dearmor > /etc/apt/keyrings/deadsnakes.gpg ; \
            sudo chmod 644 /etc/apt/keyrings/deadsnakes.gpg ; \
            echo "deb [signed-by=/etc/apt/keyrings/deadsnakes.gpg] ${DEADSNAKES_MIRROR_URL} $(lsb_release -cs) main" > /etc/apt/sources.list.d/deadsnakes.list ; \
        fi ; \
    else \
        for i in 1 2 3; do \
            add-apt-repository -y ppa:deadsnakes/ppa && break || \
            { echo "Attempt $i failed, retrying in 5s..."; sleep 5; }; \
        done ; \
    fi \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv \
        libibverbs-dev \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1 \
    && update-alternatives --set python3 /usr/bin/python${PYTHON_VERSION} \
    && ln -sf /usr/bin/python${PYTHON_VERSION}-config /usr/bin/python3-config \
    && rm -f /usr/lib/python${PYTHON_VERSION}/EXTERNALLY-MANAGED \
    && curl -sS ${GET_PIP_URL} | python${PYTHON_VERSION} \
    && python3 --version && python3 -m pip --version

# Install CUDA development tools for runtime JIT compilation
# (FlashInfer, DeepGEMM, EP kernels all require compilation at runtime).
# --no-upgrade keeps preinstalled held CUDA packages in -devel- base images
# (e.g. libcublas-13-2 / libcublas-dev-13-2) instead of failing when NVIDIA's
# apt repo publishes a newer libcublas-dev than the held runtime library.
RUN CUDA_VERSION_DASH=$(echo $CUDA_VERSION | cut -d. -f1,2 | tr '.' '-') && \
    apt-get update -y && \
    apt-get install -y --no-install-recommends --no-upgrade --allow-change-held-packages \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cudart-${CUDA_VERSION_DASH} \
        cuda-nvrtc-${CUDA_VERSION_DASH} \
        # FlashInfer's runtime JIT-compiled kernels (e.g. trtllm_fmha_kernel_launcher.cu)
        # #include <nvrtc.h>, which only the -dev package ships.
        cuda-nvrtc-dev-${CUDA_VERSION_DASH} \
        cuda-cuobjdump-${CUDA_VERSION_DASH} \
        libcurand-dev-${CUDA_VERSION_DASH} \
        libcublas-dev-${CUDA_VERSION_DASH} \
        # Required by fastsafetensors (fixes #20384)
        libnuma-dev \
        # numactl CLI for NUMA binding at runtime
        numactl && \
    rm -rf /var/lib/apt/lists/*

COPY --from=appmana-nccl-build /nccl-src/build/include/ /usr/include/
COPY --from=appmana-nccl-build /nccl-src/build/lib/libnccl.so.2.32.3 /tmp/libnccl.so.2.32.3
# Install into the arch-correct multiarch dir rather than a hardcoded
# x86_64-linux-gnu, so this works unchanged on aarch64 (the Sparks).
RUN set -eux; \
    TRIPLET="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"; \
    install -m 0644 /tmp/libnccl.so.2.32.3 "/usr/lib/${TRIPLET}/libnccl.so.2.32.3"; \
    rm -f /tmp/libnccl.so.2.32.3; \
    cd "/usr/lib/${TRIPLET}"; \
    rm -f libnccl.so.2 libnccl.so; \
    find . -maxdepth 1 -name 'libnccl.so.2.*' ! -name 'libnccl.so.2.32.3' -delete; \
    ln -sf libnccl.so.2.32.3 libnccl.so.2; \
    ln -sf libnccl.so.2 libnccl.so; \
    ldconfig; \
    test "$(readlink -f libnccl.so.2)" = "/usr/lib/${TRIPLET}/libnccl.so.2.32.3"; \
    grep -q "^#define NCCL_VERSION_CODE 23203$" /usr/include/nccl.h

# Install nccl-usb4 (bundles routed NCCL 2.32.3 + tbrxe rdmav59/rdmav34 providers) on amd64 Thunderbolt hosts.
RUN --mount=type=cache,target=/var/cache/apt \
    --mount=type=cache,target=/var/lib/apt \
    if [ "${INSTALL_USB4_RDMA_PROVIDER}" = "true" ] && [ "${TARGETARCH}" = "amd64" ]; then \
        set -eux; \
        rm -f /etc/apt/apt.conf.d/docker-clean; \
        apt-get update -y; \
        apt-get install -y --no-install-recommends --allow-change-held-packages \
            ca-certificates \
            curl \
            ibverbs-utils \
            libibverbs1 \
            rdma-core; \
        python3 -m pip install --no-deps --extra-index-url https://nodes.appmana.com/simple \
            "nccl-usb4 @ https://github.com/AppMana/forks-nccl-rdma-routing/releases/download/v2.32.3/nccl_usb4-2.32.3-py3-none-manylinux_2_28_x86_64.whl"; \
        python3 -c "import nccl_usb4; info = nccl_usb4.activate(); assert info['tbrxe_loaded'] and info['provider_version'] == '${USB4_RDMA_PROVIDER_VERSION}', info"; \
        ldconfig; \
        test -e "/usr/lib/$(dpkg-architecture -qDEB_HOST_MULTIARCH)/libibverbs/libtbrxe-rdmav59.so"; \
        test -e "/usr/lib/$(dpkg-architecture -qDEB_HOST_MULTIARCH)/libibverbs/libtbrxe-rdmav34.so"; \
        test -e /etc/libibverbs.d/tbrxe.driver; \
        if ibv_devices 2>&1 | grep -q "couldn't load driver"; then ibv_devices; exit 1; fi; \
        test "$(cat /etc/appmana/usb4-rdma-provider-version)" = "${USB4_RDMA_PROVIDER_VERSION}"; \
        rm -rf /var/lib/apt/lists/*; \
    fi

# The usb4_rdma / tbrxe HCAs have no PCI parent. External NCCL net plugins
# (HPC-X's segfaults in nccl_p2p_ib_pci_path) cannot handle that; routing
# lives in the forked NCCL's internal NET/IB path. HCA lists and the rest of
# the NCCL env are owned by the tb-chain webhook, never baked here.

# Ensures nvcc/ptxas (installed above, needed at runtime for FlashInfer/
# DeepGEMM/EP kernel JIT compilation) are reachable on PATH. Harmless no-op
# if already set by FINAL_BASE_IMAGE.
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# Install the initialized-snapshot runtime on the architecture supported by
# `vllm snapshot`. CRIU and its CUDA plugin are built from the same pinned
# source. The `cuda-checkpoint`-compatible helper is built from NVIDIA Dynamo's
# Apache-2.0 source against the public CUDA Driver checkpoint APIs instead of
# redistributing NVIDIA's proprietary cuda-checkpoint binary. The helper uses
# checkpoint APIs (CUcheckpointGpuPair) that first appear in the CUDA 13
# headers, so CUDA 12.x images skip the snapshot runtime.
COPY tools/install_snapshot_runtime.sh /usr/local/bin/install_snapshot_runtime.sh
RUN if [ "${TARGETPLATFORM}" = "linux/amd64" ] \
        && [ "${CUDA_VERSION%%.*}" -ge 13 ]; then \
        MAX_JOBS="${max_jobs}" /usr/local/bin/install_snapshot_runtime.sh; \
    else \
        echo "Initialized snapshots are not installed for ${TARGETPLATFORM} with CUDA ${CUDA_VERSION}"; \
    fi

ENV CRIU_CUDA_PLUGIN_DIR=/usr/local/lib/criu

# Install uv for faster pip installs
RUN python3 -m pip install uv

# Environment for uv
# Redirect uv's managed Python and download cache out of /root/ so downstream
# images (`FROM vllm/vllm-openai` + `USER <uid>`) and direct non-root runs
# (`docker run --user <uid>:<gid>`) can read and execute them. See #15174,
# #15359, #31959.
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_LINK_MODE=copy
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
ENV UV_COMPILE_BYTECODE=1
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" \
    && chgrp -R 0 /opt/uv \
    && chmod -R g+rwX,a+rX /opt/uv

# DeepEPv2 GIN requires NCCL >= 2.30.4 at both compile and runtime. torch pins
# an older version as a transitive dep; this override forces uv to use our
# pinned version whenever nvidia-nccl-cu* is resolved.
RUN CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    : > /etc/uv-overrides.txt && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            >> /etc/uv-overrides.txt; \
    fi && \
    if [ -n "$CUBLAS_VERSION" ] && [ "$CUDA_MAJOR" -ge 13 ]; then \
        echo "nvidia-cublas==${CUBLAS_VERSION}" \
            >> /etc/uv-overrides.txt; \
    fi
ENV UV_OVERRIDE=/etc/uv-overrides.txt

# ----------------------------------------------------------------------
# Non-root support (opt-in)
# ----------------------------------------------------------------------
# Create a conventional `vllm` user (UID 2000, GID 0) so the image can be
# run under `--user 2000:0` or the opt-in `vllm-openai-nonroot` target.
#
# Design notes:
#   * GID 0 + group-writable cache dirs follow the OpenShift arbitrary-UID
#     pattern, so any UID that is a member of group 0 at runtime can write
#     to /home/vllm and /opt/uv without additional chown work.
#   * The default `vllm-openai` image keeps `USER root`, so every existing
#     `docker run vllm/vllm-openai ...` / K8s manifest / `FROM vllm/vllm-openai`
#     + `RUN uv pip install --system ...` flow is unchanged.
#   * The entrypoint wrapper below is only used by `vllm-openai-nonroot`; it
#     handles the OpenShift arbitrary-UID case (UID not in /etc/passwd).
# See #31959 and docs/deployment/docker.md.
RUN useradd --uid 2000 --gid 0 --create-home --home-dir /home/vllm \
        --shell /bin/bash vllm \
    && mkdir -p /home/vllm/.cache /home/vllm/.config \
    && chown -R 2000:0 /home/vllm \
    && chmod -R g+rwX /home/vllm \
    # Allow the entrypoint wrapper to append a /etc/passwd entry for an
    # arbitrary runtime UID that shares GID 0. Without this, `whoami`, bash's
    # `\u` prompt, `id -un`, and anything else that calls `getpwuid()`
    # directly return "I have no name!" for OpenShift-style arbitrary UIDs.
    # This matches the convention used by Red Hat UBI base images.
    && chgrp 0 /etc/passwd /etc/group \
    && chmod g=u /etc/passwd /etc/group
COPY docker/entrypoints/vllm-nonroot-entrypoint.sh \
    /usr/local/bin/vllm-nonroot-entrypoint.sh
RUN chmod 0755 /usr/local/bin/vllm-nonroot-entrypoint.sh

# Enable CUDA forward compatibility by setting '-e VLLM_ENABLE_CUDA_COMPATIBILITY=1'
# Only needed for datacenter/professional GPUs with older drivers.
# See: https://docs.nvidia.com/deploy/cuda-compatibility/
ENV VLLM_ENABLE_CUDA_COMPATIBILITY=0
# The final image's compat libraries, which can be newer than torch's CUDA.
ENV VLLM_CUDA_COMPATIBILITY_PATH=/usr/local/cuda/compat

# ============================================================
# SLOW-CHANGING DEPENDENCIES BELOW
# These are the expensive layers that we want to cache
# ============================================================

# Install PyTorch and core CUDA dependencies
# This is ~2GB and rarely changes
ARG PYTORCH_CUDA_INDEX_BASE_URL
COPY requirements/common.txt /tmp/common.txt
COPY requirements/cuda.txt /tmp/requirements-cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/rubin-prerelease.txt,target=/tmp/vllm-requirements/rubin-prerelease.txt,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] && \
        [ ! -f /tmp/vllm-requirements/rubin-prerelease.txt ]; then \
        echo "INSTALL_RUBIN_PRERELEASE=true requires requirements/rubin-prerelease.txt" >&2; \
        exit 1; \
    fi && \
    if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' /tmp/requirements-cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' /tmp/requirements-cuda.txt; \
    fi && \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt \
        && sed -Ei '/^[[:space:]]*(torch|torchvision|torchaudio)[[:space:]]*==/Id' \
            /tmp/requirements-cuda.txt \
        && uv pip install --system -r /tmp/requirements-cuda.txt \
        && uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    else \
        uv pip install --system \
            -r /tmp/requirements-cuda.txt \
            --index-url https://pypi.org/simple \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            --index-strategy unsafe-first-match; \
    fi && \
    rm /tmp/requirements-cuda.txt /tmp/common.txt

# Install FlashInfer's precompiled kernels for all GPU architectures (the default).
# `vllm download-kernels` wraps this command but vLLM is only installed in later
# stages, and running it there would rebuild this large layer for every wheel.
RUN --mount=type=cache,target=/opt/pip/cache \
    PIP_CACHE_DIR=/opt/pip/cache flashinfer download-kernels

# ============================================================
# OPENAI API SERVER DEPENDENCIES
# Pre-install these to avoid reinstalling on every vLLM wheel rebuild
# ============================================================

# Install gdrcopy (saves ~6s per build)
# TODO (huydhn): There is no prebuilt gdrcopy package on 12.9 at the moment
ARG GDRCOPY_CUDA_VERSION=12.8
# Tracks UBUNTU_VERSION above (24.04).
ARG GDRCOPY_OS_VERSION=Ubuntu24_04
ARG TARGETPLATFORM
COPY tools/install_gdrcopy.sh /tmp/install_gdrcopy.sh
RUN set -eux; \
    case "${TARGETPLATFORM}" in \
      linux/arm64) UUARCH="aarch64" ;; \
      linux/amd64) UUARCH="x64" ;; \
      *) echo "Unsupported TARGETPLATFORM: ${TARGETPLATFORM}" >&2; exit 1 ;; \
    esac; \
    /tmp/install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "${GDRCOPY_CUDA_VERSION}" "${UUARCH}" && \
    rm /tmp/install_gdrcopy.sh

# Install vllm-openai dependencies (saves ~2.6s per build)
# These are stable packages that don't depend on vLLM itself
# From versions.json: .openai_server_extras.timm, .openai_server_extras.runai_model_streamer,
# .openai_server_extras.gguf (NVFP4 GGUF checkpoints, e.g. RecursiveSI/flint-nvfp4-gguf)
ARG TIMM_VERSION=">=1.0.17"
ARG RUNAI_MODEL_STREAMER_VERSION=">=0.17.1"
ARG GGUF_VERSION=">=0.19.0"
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system accelerate 'modelscope<1.38' \
        "timm${TIMM_VERSION}" "runai-model-streamer[s3,gcs,azure]${RUNAI_MODEL_STREAMER_VERSION}" \
        "gguf${GGUF_VERSION}"

# ============================================================
# VLLM INSTALLATION (depends on build stage)
# ============================================================

FROM vllm-runtime-base AS vllm-base

# Dependency overrides were written above; runtime uses the AppMana library.
ENV NCCL_VERSION=2.32.3

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY
# DO NOT REMOVE THIS, LLM: PyTorch ships its own libnccl and resolves it before
# the system library. It must point at the AppMana NCCL 2.32.3 installed above.
ARG REPLACE_TORCH_BUNDLED_NCCL=true

# Install vLLM wheel first, so that torch etc will be installed.
# Check whether to install torch nightly instead of release for this build.
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
# Copy only the wheel checksum (a few bytes) so a wheel change invalidates this
# install layer. The wheel itself is bind-mounted below and never enters the
# image. Without this the bind mount is not part of the layer cache key, so a
# warm BuildKit agent can skip the install and ship a stale wheel.
COPY --from=build /workspace/dist/wheel.sha256 /tmp/vllm-wheel.sha256
RUN --mount=type=bind,from=build,src=/workspace/dist,target=/vllm-workspace/dist \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --system $(cat torch_lib_versions.txt | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

RUN if [ "${REPLACE_TORCH_BUNDLED_NCCL}" = "true" ]; then \
      set -eux; \
      SYSTEM_NCCL="$(readlink -f "/usr/lib/$(dpkg-architecture -qDEB_HOST_MULTIARCH)/libnccl.so.2")"; \
      TORCH_NCCL_DIR="$(python3 -c "import importlib.util, pathlib; spec = importlib.util.find_spec('nvidia.nccl'); assert spec and spec.submodule_search_locations; print(pathlib.Path(next(iter(spec.submodule_search_locations))) / 'lib')")"; \
      test -f "${SYSTEM_NCCL}"; \
      test -d "${TORCH_NCCL_DIR}"; \
      if [ -e "${TORCH_NCCL_DIR}/libnccl.so.2" ] && [ ! -L "${TORCH_NCCL_DIR}/libnccl.so.2" ]; then \
        mv "${TORCH_NCCL_DIR}/libnccl.so.2" "${TORCH_NCCL_DIR}/libnccl.so.2.bundled"; \
      fi; \
      ln -sf "${SYSTEM_NCCL}" "${TORCH_NCCL_DIR}/libnccl.so.2"; \
    fi

# Expose the Rust frontend bundled in the wheel on the container's PATH.
RUN ln -s "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/vllm/vllm-rs" /usr/local/bin/vllm-rs \
    && vllm-rs --version

RUN --mount=type=cache,target=/opt/uv/cache \
. /etc/environment && \
uv pip list

# Pytorch now installs NVSHMEM, setting LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Install EP kernels wheels (DeepEP) that have been built in the `build` stage.
# As with the vLLM wheel above, copy only the checksum to bust the layer cache
# and bind-mount the wheel for the actual install to keep it out of the image.
COPY --from=build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=build,src=/tmp/ep_kernels_workspace/dist,target=/vllm-workspace/ep_kernels/dist \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "${BUILD_DEEPEP}" = "1" ]; then \
        uv pip install --system ep_kernels/dist/*.whl --verbose \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        test -f ep_kernels/dist/deepep-disabled; \
    fi

# CUDA image changed from /usr/local/nvidia to /usr/local/cuda in 12.8 but will
# return to /usr/local/nvidia in 13.0 to allow container providers to mount drivers
# consistently from the host (see https://github.com/vllm-project/vllm/issues/18859).
# Until then, add /usr/local/nvidia/lib64 before the image cuda path to allow override.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}

# Copy examples and benchmarks at the end to minimize cache invalidation
COPY examples examples
COPY benchmarks benchmarks
COPY ./vllm/collect_env.py .
#################### vLLM installation IMAGE ####################
#################### TEST IMAGE ####################
# Stable dependencies for the unit testing image
FROM vllm-runtime-base AS test-deps

ARG PYTHON_VERSION
ARG TARGETPLATFORM

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

RUN apt-get update -y \
    && apt-get install -y git

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install development dependencies (for testing)
COPY requirements/common.txt requirements/common.txt
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/test/cuda.in requirements/test/cuda.in
COPY requirements/test/cuda.txt requirements/test/cuda.txt
COPY requirements/dev.txt requirements/dev.txt
# uv reads `[tool.uv] exclude-dependencies` from here when recompiling below.
COPY pyproject.toml pyproject.toml
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    CUDA_MAJOR="${CUDA_VERSION%%.*}"; \
    if [ "$CUDA_MAJOR" -ge 12 ]; then \
        if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
            echo "Installing dev requirements plus torch nightly..." \
            && python3 tools/use_existing_torch.py --prefix \
            && cat torch_lib_versions.txt >> requirements/test/cuda.in \
            && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            && uv pip install --system $(cat torch_lib_versions.txt | xargs) --pre \
            -r requirements/dev.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
        else \
            echo "Installing dev requirements..." \
            && if [ "$TARGETPLATFORM" = "linux/arm64" ]; then \
                echo "Recompiling test requirements for arm64..." \
                && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
                --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
            fi \
            && uv pip install --system -r requirements/dev.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
        fi \
    fi

# KV connectors for the P/D and connector suites, so CI jobs never install them
# at runtime. Lock entries the image lacks are installed hash-verified, and the
# install must not change any preinstalled package. The test stage checks the
# finished environment against the lock. Targets the stable x86_64 CUDA 13 image.
COPY requirements/test/kv_connectors_cuda.txt requirements/test/kv_connectors_cuda.txt
COPY tools/kv_connector_lock.py tools/kv_connector_lock.py
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "${PYTORCH_NIGHTLY}" != "1" ] \
        && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        uv pip freeze --system | sort > /tmp/kv-before.txt \
        && python3 tools/kv_connector_lock.py plan \
            requirements/test/kv_connectors_cuda.txt /tmp/kv-new.txt \
        # The NCCL UV_OVERRIDE would enter --require-hashes as an unhashed requirement.
        && env -u UV_OVERRIDE uv pip install --system --require-hashes --no-deps \
            -r /tmp/kv-new.txt \
        && uv pip freeze --system | sort > /tmp/kv-after.txt \
        && if comm -23 /tmp/kv-before.txt /tmp/kv-after.txt | grep .; then \
            echo "kv_connectors_cuda.txt changed the packages above; recompile it" >&2; \
            exit 1; \
        fi \
        && rm -f /tmp/kv-before.txt /tmp/kv-after.txt /tmp/kv-new.txt; \
    fi

# Prebuilt hybrid-model test extensions. --no-deps --offline: their dependencies
# come only from the hash-pinned test requirements installed above.
RUN --mount=type=bind,from=hybrid-test-wheels,source=/wheels,target=/tmp/hybrid-test-wheels \
    if ls /tmp/hybrid-test-wheels/*.whl >/dev/null 2>&1; then \
        uv pip install --system --no-deps --offline /tmp/hybrid-test-wheels/*.whl \
        && cp /tmp/hybrid-test-wheels/commits.txt /opt/hybrid-test-deps-commits.txt; \
    fi

# torchao and conch for the Quantization steps, which put /opt/quantization-deps on
# PYTHONPATH. Kept out of site-packages so other jobs never see them (see
# requirements/test/quantization_deps.in): importing torchao initializes CUDA, which
# breaks tests that fork, and an installed conch changes vLLM's kernel choice.
COPY requirements/test/quantization_deps_cuda.txt requirements/test/quantization_deps_cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        # The NCCL UV_OVERRIDE would enter --require-hashes as an unhashed requirement.
        env -u UV_OVERRIDE uv pip install --python python3 --require-hashes --no-deps \
            --target /opt/quantization-deps -r requirements/test/quantization_deps_cuda.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu132; \
    fi \
    && if ! python3 -c "import importlib.util, sys; sys.exit(any(importlib.util.find_spec(m) for m in ('torchao', 'conch')))"; then \
        echo "torchao or conch is importable from the default path; keep them in /opt/quantization-deps only" >&2; \
        exit 1; \
    fi

# image to run unit testing suite
# note that this uses vllm installed by `pip`
FROM test-deps AS test

ARG PYTHON_VERSION
ARG TARGETPLATFORM

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install vLLM and EP kernel wheels after the stable test dependencies so
# source-only changes do not invalidate the dependency layers above.
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
COPY --from=build /workspace/dist/wheel.sha256 /tmp/vllm-wheel.sha256
RUN --mount=type=bind,from=build,src=/workspace/dist,target=/vllm-workspace/dist \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --system $(cat torch_lib_versions.txt | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

# Pytorch now installs NVSHMEM, setting LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

COPY --from=build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=build,src=/tmp/ep_kernels_workspace/dist,target=/vllm-workspace/ep_kernels/dist \
    --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system ep_kernels/dist/*.whl --verbose \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match

# See the matching comment in the vllm-base stage.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}

ADD . /vllm-workspace/

# install development dependencies (for testing)
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system -e tests/vllm_test_utils

# The installs above may move packages the KV connector layer relied on.
RUN if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "${PYTORCH_NIGHTLY}" != "1" ] \
        && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        python3 tools/kv_connector_lock.py verify requirements/test/kv_connectors_cuda.txt; \
    fi

# enable fast downloads from hf (for testing)
ENV HF_XET_HIGH_PERFORMANCE 1

# increase timeout for hf downloads (for testing)
ENV HF_HUB_DOWNLOAD_TIMEOUT 60

# Catch GPU<->CPU syncs in execute_model/sample_tokens
ENV VLLM_GPU_SYNC_CHECK=error

# Copy in the v1 package for testing (it isn't distributed yet)
COPY vllm/v1 /usr/local/lib/python${PYTHON_VERSION}/dist-packages/vllm/v1

# Source code is used in the `python_only_compile.sh` test
# We hide it inside `src/` so that this source code
# will not be imported by other tests
RUN mkdir src
RUN mv vllm src/vllm
#################### TEST IMAGE ####################

#################### OPENAI API SERVER ####################
# base openai image with additional requirements, for any subsequent openai-style images
FROM vllm-base AS vllm-openai-base
ARG TARGETPLATFORM
ARG INSTALL_KV_CONNECTORS=false
ARG INSTALL_EFA=false
ARG EFA_INSTALLER_VERSION
ARG EFA_INSTALLER_SHA256
ARG INSTALL_RUBIN_PRERELEASE
ARG CUDA_VERSION
ARG LMCACHE_INDEX_URL=https://appmana.github.io/forks-lmcache/
ARG LMCACHE_SPEC=lmcache==0.5.7.post1
ARG CONSUMER_INT8_INDEX_URL
ARG CONSUMER_INT8_SPEC
# FlashMLA (int8 + sparse MLA) comes from the fork's PEP 503 simple index, not
# a pinned wheel URL: the URL baked in an x86_64 filename, so an aarch64 build
# could not install it at all. The index lets pip resolve per platform.
ARG FLASHMLA_INDEX_URL=https://appmana.github.io/forks-flash-mla-int/
ARG FLASHMLA_SPEC=flash-mla==2.0.1.dev1
ARG SPARKINFER_INDEX_URL=https://appmana.github.io/forks-sparkinfer/
ARG SPARKINFER_FIND_LINKS_URL=https://raw.githubusercontent.com/AppMana/forks-sparkinfer/gh-pages/index.html
ARG SPARKINFER_SPEC=sparkinfer==1.0.2.post1
ARG B12X_SPEC=b12x==1.3.0.post1
ARG VLLM_BUILD_COMMIT
ARG VLLM_BUILD_PIPELINE
ARG VLLM_BUILD_URL
ARG VLLM_IMAGE_TAG
ARG VLLM_SOURCE_REPO=https://github.com/AppMana/forks-vllm-consumer-nvidia-platforms
ARG APPMANA_NCCL_GIT_REPO
ARG APPMANA_NCCL_GIT_REF
ARG INSTALL_USB4_RDMA_PROVIDER
ARG USB4_RDMA_PROVIDER_VERSION
ARG APPMANA_THUNDERBOLT_RELEASE_TAG

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=500

RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system "ray>=2.10,<3"

# Operational tools that run inside the serving image: pipeline-rank shard
# staging and the needle bench with its report.
COPY tools/prep_pp_shards.py \
     tools/ampere/dsv4_needle_bench.py \
     tools/ampere/dsv4_needle_matrix_report.py \
     /vllm-workspace/tools/
# Server-side GenAI tracing (--middleware ...genai_trace_middleware).
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/observability.txt,target=/tmp/observability.txt,ro \
    uv pip install --system -r /tmp/observability.txt

# install kv_connectors if requested
# Do not add +PTX here; see the main TORCH_CUDA_ARCH_LIST comment above.
# Consumer NVIDIA platforms this image serves: Ampere (sm_86) and consumer
# Blackwell / GB10 (sm_121). Deliberately narrow -- every extra gencode costs
# build time, and these are the two we deploy. Override to widen.
ARG torch_cuda_arch_list='8.6 12.1a'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/kv_connectors.txt,target=/tmp/vllm-requirements/kv_connectors.txt,ro \
    --mount=type=bind,source=requirements/kv_connectors_cu12.txt,target=/tmp/vllm-requirements/kv_connectors_cu12.txt,ro \
    --mount=type=bind,source=requirements/test/kv_connectors_cuda.overrides,target=/tmp/vllm-requirements/kv_connectors.overrides,ro \
    set -eu; \
    CUDA_MAJOR="${CUDA_VERSION%%.*}"; \
    CUDA_VERSION_DASH=$(echo $CUDA_VERSION | cut -d. -f1,2 | tr '.' '-'); \
    BUILD_PKGS="libcusparse-dev-${CUDA_VERSION_DASH} \
                libcublas-dev-${CUDA_VERSION_DASH} \
                libcusolver-dev-${CUDA_VERSION_DASH}"; \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then \
        KV_REQUIREMENTS=/tmp/vllm-requirements/kv_connectors.txt; \
        if [ "${CUDA_MAJOR}" = "12" ]; then \
            KV_REQUIREMENTS=/tmp/vllm-requirements/kv_connectors_cu12.txt; \
        fi; \
        # Preserve the stack used to compile vLLM when resolving optional dependencies. \
        uv pip freeze --system > /tmp/kv-installed.txt; \
        grep -E '^(torch|torchaudio|torchvision|triton|cuda-bindings|cuda-python|cuda-toolkit)==' \
            /tmp/kv-installed.txt > /tmp/kv-constraints.txt; \
        grep -E '^(opentelemetry-|prometheus[-_]client==)' /tmp/kv-installed.txt > /tmp/otel-pins.txt; \
        # Keep vLLM's OpenTelemetry versions over lmcache's caps, as the CI image does. \
        # --override replaces UV_OVERRIDE, so pass the NCCL override file again. \
        uv pip install --system -c /tmp/kv-constraints.txt -r "${KV_REQUIREMENTS}" \
            --override /tmp/vllm-requirements/kv_connectors.overrides \
            ${UV_OVERRIDE:+--override "${UV_OVERRIDE}"} --no-build || ( \
            # if the above fails, install missing build -dev packages only (do not
            # upgrade or purge CUDA -dev packages already shipped by a -devel- base)
            MISSING_PKGS=""; \
            for pkg in ${BUILD_PKGS}; do \
                dpkg -s "${pkg}" >/dev/null 2>&1 || MISSING_PKGS="${MISSING_PKGS} ${pkg}"; \
            done; \
            if [ -n "${MISSING_PKGS}" ]; then \
                apt-get update -y && \
                apt-get install -y --no-install-recommends --no-upgrade --allow-change-held-packages ${MISSING_PKGS}; \
            fi && \
            uv pip install --system -c /tmp/kv-constraints.txt -r "${KV_REQUIREMENTS}" \
                --override /tmp/vllm-requirements/kv_connectors.overrides \
                ${UV_OVERRIDE:+--override "${UV_OVERRIDE}"} --no-build-isolation && \
            if [ -n "${MISSING_PKGS}" ]; then \
                apt-get purge -y --allow-change-held-packages ${MISSING_PKGS} && \
                rm -rf /var/lib/apt/lists/*; \
            fi \
        ); \
        # lmcache's PyPI metadata drags OpenTelemetry below observability.txt; re-pin it.
        uv pip install --system -r /tmp/otel-pins.txt \
            "opentelemetry-exporter-prometheus==$(sed -n 's/^opentelemetry-semantic-conventions==//p' /tmp/otel-pins.txt)"; \
        rm /tmp/otel-pins.txt; \
    fi

RUN --mount=type=cache,target=/opt/uv/cache \
    set -e; \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then \
        uv pip install --system "grpcio==1.78.0" "grpcio-tools==1.78.0" && \
        uv pip install --system --no-deps --force-reinstall \
            --extra-index-url "${LMCACHE_INDEX_URL}" \
            --find-links "${SPARKINFER_FIND_LINKS_URL}" \
            "${LMCACHE_SPEC}"; \
    fi

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then \
        CUDA_MAJOR="${CUDA_VERSION%%.*}"; \
        uv pip install --system --force-reinstall --no-deps nixl-cu${CUDA_MAJOR}; \
        # The default mooncake wheel links libcudart.so.12, so on CUDA 13 swap in the
        # cuda13 variant. Uninstall first; both ship the `mooncake` package.
        # The CI image does the same via requirements/test/kv_connectors_cuda.in.
        MOONCAKE_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('mooncake-transfer-engine'))" 2>/dev/null || true); \
        if [ "${CUDA_MAJOR}" = "13" ] && [ -n "${MOONCAKE_VERSION}" ]; then \
            uv pip uninstall --system mooncake-transfer-engine 2>/dev/null || true; \
            uv pip install --system -c /tmp/kv-constraints.txt "mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}"; \
        fi; \
        rm -f /tmp/kv-installed.txt /tmp/kv-constraints.txt; \
    fi

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ -n "${FLASHMLA_SPEC}" ]; then \
        uv pip install --system --no-deps \
            --extra-index-url "${FLASHMLA_INDEX_URL}" "${FLASHMLA_SPEC}"; \
    fi

# Fail the build if the published wheel loses either native INT8 sparse-MLA
# entry point. The int4-int8 checkpoint selects these symbols explicitly.
RUN python3 -c "\
import importlib.metadata as importlib_metadata; \
import flash_mla; \
assert importlib_metadata.version('flash-mla') == '2.0.1.dev1'; \
assert callable(flash_mla.sparse_mla_decode_int8); \
assert callable(flash_mla.sparse_mla_prefill_int8); \
print('flash_mla 2.0.1.dev1 native INT8 decode/prefill importable')"

# b12x and sparkinfer supply SM12x CuTe-DSL and AOT kernels (mHC, compressed
# sparse MLA, NVFP4/W4A16 fused MoE, GGUF IQ/Q6/Q8 loaders, Q5K Engram tables,
# and PCIe collectives) in the shared system Python environment alongside the
# global CUTLASS 4.8.0 and QuACK 0.6.5 toolchain from requirements/cuda.txt.
RUN --mount=type=cache,target=/opt/uv/cache \
    apt-get update && apt-get install -y --no-install-recommends liburing-dev pkg-config && \
    rm -rf /var/lib/apt/lists/* && \
    if [ -n "${SPARKINFER_SPEC}" ] || [ -n "${B12X_SPEC}" ]; then \
        uv pip install --system --no-deps \
            --extra-index-url "${SPARKINFER_INDEX_URL}" \
            --find-links "${SPARKINFER_FIND_LINKS_URL}" \
            ${SPARKINFER_SPEC} ${B12X_SPEC}; \
    fi && \
    mkdir -p /opt/b12x/bin && \
    ln -sf /usr/bin/python3 /opt/b12x/bin/python && \
    ln -sf /usr/bin/python3 /opt/b12x/bin/python3

# The published wheels must carry the PCIe extensions and native loader storage
# helper. Assert the artifacts rather than trusting package metadata alone.
RUN if [ -n "${SPARKINFER_SPEC}" ] || [ -n "${B12X_SPEC}" ]; then \
        python3 -c "\
import glob, importlib.metadata as m, pathlib, sysconfig, b12x.loader._native as bn; \
from b12x.loader.gguf_experts import ExpertTensor; \
from b12x.loader.gguf_dense import DenseTensor; \
from quack.compile_utils import make_fake_tensor; \
assert m.version('sparkinfer') == '1.0.2.post1'; \
assert m.version('b12x') == '1.3.0.post1'; \
sp = sysconfig.get_paths()['platlib']; \
found = glob.glob(sp + '/sparkinfer_pcie_*_ext*.so'); \
assert found, 'sparkinfer PCIe extensions are absent from the published wheel'; \
loader_so = list(pathlib.Path(bn.__file__).parent.glob('_b12x_loader_storage*.so')); \
assert loader_so, 'b12x native loader extension is absent from the published wheel'; \
print(f'sparkinfer AOT extensions: {len(found)}, b12x loader: {loader_so[0].name}')"; \
    fi

# Fail the build, not the first request, if the sm12x kernel FQNs stop
# resolving -- the registry is the only thing making one image serve both
# architectures, so a silent break there is a deploy-time surprise.
RUN python3 -c "\
from vllm.transformers_utils.configs.dsv4.kernel_config import KERNEL_REGISTRY; \
import importlib; \
fqns = [s for s in KERNEL_REGISTRY if s.startswith('vllm.models.deepseek_v4.nvidia_sm12x')]; \
assert fqns, 'no sm12x kernels in KERNEL_REGISTRY'; \
[getattr(importlib.import_module(s.rpartition('.')[0]), s.rpartition('.')[2]) for s in fqns]; \
print(f'sm12x kernel FQNs importable: {len(fqns)}')"

# Optional override: install mooncake-transfer-engine from a URL instead of the
# PyPI release pulled in above. Use this for wheels built with non-default CMake
# flags (e.g. `STORE_USE_ETCD=ON` for master HA). The URL's manylinux glibc
# floor must be <= the FINAL_BASE_IMAGE's glibc.
ARG MOONCAKE_WHEEL_AARCH64
ARG MOONCAKE_WHEEL_X86_64
RUN if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then \
        if [ "$TARGETPLATFORM" = "linux/arm64" ]; then \
            WHEEL="${MOONCAKE_WHEEL_AARCH64}"; \
        else \
            WHEEL="${MOONCAKE_WHEEL_X86_64}"; \
        fi && \
        if [ -n "${WHEEL}" ]; then \
            uv pip install --system "${WHEEL}" && \
            CUDA_MAJOR="${CUDA_VERSION%%.*}" && \
            if [ ! -f /usr/local/cuda/lib64/libcudart.so ] && \
               [ -f "/usr/local/cuda/lib64/libcudart.so.${CUDA_MAJOR}" ]; then \
                ln -s "libcudart.so.${CUDA_MAJOR}" /usr/local/cuda/lib64/libcudart.so; \
            fi; \
        fi; \
    fi

# Install the AWS EFA userspace only when explicitly opted in alongside KV connectors.
RUN if [ "$INSTALL_KV_CONNECTORS" = "true" ] && [ "$INSTALL_EFA" = "true" ]; then \
        set -eux; \
        EFA_INSTALLER_ARCHIVE="/tmp/aws-efa-installer-${EFA_INSTALLER_VERSION}.tar.gz"; \
        curl -fsSL --retry 3 --retry-all-errors \
            "https://efa-installer.amazonaws.com/aws-efa-installer-${EFA_INSTALLER_VERSION}.tar.gz" \
            -o "${EFA_INSTALLER_ARCHIVE}"; \
        echo "${EFA_INSTALLER_SHA256}  ${EFA_INSTALLER_ARCHIVE}" | sha256sum -c -; \
        tar -xzf "${EFA_INSTALLER_ARCHIVE}" -C /tmp; \
        # The installer apt-installs dependencies; earlier layers purged the lists.
        apt-get update -y; \
        # Minimal install: libfabric, aws-ofi-nccl and hwloc only. --build-ngc
        # implies --skip-kmod --skip-limit-conf --no-verify.
        (cd /tmp/aws-efa-installer && \
            ./efa_installer.sh --skip-mpi --skip-rdma-core --build-ngc); \
        test -x /opt/amazon/efa/bin/fi_info; \
        /opt/amazon/efa/bin/fi_info --version; \
        # `-l` lists providers without EFA hardware, so this works in a build.
        /opt/amazon/efa/bin/fi_info -l | grep -q '^efa:'; \
        EFA_NIXL_PLUGIN=$(find /usr/local/lib -name libplugin_LIBFABRIC.so \
            -print -quit); \
        test -n "${EFA_NIXL_PLUGIN}"; \
        ldd "${EFA_NIXL_PLUGIN}" | grep -q 'libfabric\.so\.1 => /opt/amazon/efa/lib/'; \
        # Plugins that NCCL_NET_PLUGIN=ofi and NCCL_TUNER_PLUGIN=ofi resolve to.
        ldconfig -p | grep -q '/opt/amazon/ofi-nccl/lib/libnccl-net-ofi\.so$'; \
        ldconfig -p | grep -q '/opt/amazon/ofi-nccl/lib/libnccl-tuner-ofi\.so$'; \
        apt-get clean; \
        rm -rf "${EFA_INSTALLER_ARCHIVE}" /tmp/aws-efa-installer \
            /var/lib/apt/lists/*; \
    fi
# Mooncake registers GPU memory for RDMA via nvidia-peermem by default. Hosts
# without that module loaded (e.g. GB200) must pass WITH_NVIDIA_PEERMEM=0 at run
# time; see docs/features/mooncake_connector_usage.md. Deliberately not an ENV
# here so the image does not override mooncake's own default.

# Install Rubin prerelease dependencies when explicitly requested. Keep this the
# last install that resolves dependencies: it restores the torch nightly and the
# Triton it requires after the vLLM and KV connector installs above. Only the
# nixl-cu12 cleanup below may follow it.
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/rubin-prerelease.txt,target=/tmp/vllm-requirements/rubin-prerelease.txt,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease requirements..." \
        && uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    fi

# The nixl meta-package depends on both nixl-cu12 and nixl-cu13 and imports the
# one matching torch's CUDA major, so on CUDA 13 nixl-cu12 is unused. Drop it,
# as the CI image does (kv_connectors_cuda.txt omits nixl-cu12). This runs after
# every install that resolves nixl's dependencies: both the KV connector and the
# Rubin prerelease requirements pin nixl, and either would reinstall nixl-cu12.
# Both wheels install the same example scripts and asio.pc, which the uninstall
# removes, so reinstall nixl-cu13 to restore them.
RUN --mount=type=cache,target=/opt/uv/cache \
    set -eu; \
    NIXL_CU12_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('nixl-cu12'))" 2>/dev/null || true); \
    NIXL_CU13_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('nixl-cu13'))" 2>/dev/null || true); \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ -n "${NIXL_CU12_VERSION}" ] && [ -n "${NIXL_CU13_VERSION}" ]; then \
        uv pip uninstall --system nixl-cu12; \
        uv pip install --system --no-deps --reinstall "nixl-cu13==${NIXL_CU13_VERSION}"; \
    fi

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ -n "${CONSUMER_INT8_SPEC}" ]; then \
        uv pip install --system --no-deps \
            --extra-index-url "${CONSUMER_INT8_INDEX_URL}" \
            --find-links "${SPARKINFER_FIND_LINKS_URL}" \
            "${CONSUMER_INT8_SPEC}"; \
    fi
RUN python3 -c "import importlib.metadata as m, consumer_int8, consumer_int8.ops as ops; assert m.version('consumer-int8-kernels') == '0.1.0.post1'; assert consumer_int8.__version__ == '0.1.0.post1'; assert callable(ops.kv_cache_update); assert callable(ops.gdn_packed_decode); assert callable(ops.cutlass_channel_mm); import consumer_int8.gguf as gguf; from consumer_int8.gguf_moe import ExecutionPlan, prepare_experts; assert all(callable(op) for op in (gguf.q8_packed_mm, gguf.q8_expand_mm, gguf.q6_packed_expand, gguf.mixed_iq_moe, gguf.plan_routes, ExecutionPlan, prepare_experts))"

RUN INSTALL_KV_CONNECTORS="${INSTALL_KV_CONNECTORS}" INSTALL_USB4_RDMA_PROVIDER="${INSTALL_USB4_RDMA_PROVIDER}" USB4_RDMA_PROVIDER_VERSION="${USB4_RDMA_PROVIDER_VERSION}" python3 - <<'PY'
import ctypes
import importlib
import importlib.metadata
import os
import pathlib
import platform
import sysconfig

import torch

names = ["ray"]
# lmcache ships only when INSTALL_KV_CONNECTORS asks for it; assert on the same
# condition that installs it.
if os.environ.get("INSTALL_KV_CONNECTORS") == "true":
    names.append("lmcache")
for name in names:
    importlib.import_module(name)

# The GenAI trace middleware (vllm/entrypoints/serve/genai_trace_middleware.py)
# builds its handler lazily per request and only logs when that fails, so an
# OpenTelemetry family a later install moved would ship silently. Build it here.
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.util.genai.completion_hook import load_completion_hook
from opentelemetry.util.genai.handler import get_telemetry_handler
from opentelemetry.util.genai.types import InputMessage, Text

gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
handler = get_telemetry_handler(completion_hook=load_completion_hook())
invocation = handler.start_inference("vllm", request_model="build", operation_name="chat")
invocation.input_messages = [InputMessage(role="user", parts=[Text(content="")])]
invocation.stop()

for dist in ("vllm",):
    importlib.metadata.version(dist)
flash_mla = importlib.import_module("flash_mla")
for kernel in (
    "sparse_mla_prefill",
    "sparse_mla_prefill_int8",
    "sparse_mla_decode_fp8",
    "sparse_mla_decode_int8",
    "sparse_mla_decode_int8_triton",
):
    if not hasattr(flash_mla, kernel):
        raise AttributeError(f"flash_mla.{kernel}")

# A libnccl predating the fork's rail/fallback selection silently breaks the
# prefer_hca contract (collectives hang); its .rodata log strings prove the
# build is current.
nccl_candidates = list(pathlib.Path("/usr/lib").glob("*-linux-gnu/libnccl.so.2.32.3"))
if not nccl_candidates:
    raise AssertionError("libnccl.so.2.32.3 not found under /usr/lib/*-linux-gnu")
nccl = nccl_candidates[0]
if b"rail routing:" not in nccl.read_bytes():
    raise AssertionError(
        "libnccl lacks the prefer_hca rail/fallback selection "
        "(APPMANA_NCCL_GIT_REF predates forks-nccl-rdma-routing 22355b6)"
    )

# PyTorch's reported NCCL version is a compile-time value, not the shared
# object selected by the runtime loader. Force libtorch_cuda into this process,
# then verify the mapped NCCL path after every dependency install.
libtorch_cuda = pathlib.Path(torch.__file__).parent / "lib" / "libtorch_cuda.so"
ctypes.CDLL(str(libtorch_cuda), mode=ctypes.RTLD_GLOBAL)
nccl_lib = ctypes.CDLL("libnccl.so.2")
raw_version = ctypes.c_int()
if nccl_lib.ncclGetVersion(ctypes.byref(raw_version)) != 0 or raw_version.value != 23203:
    raise AssertionError(
        f"libnccl.so.2 reported runtime version {raw_version.value}, expected 23203"
    )
mapped_nccl = {
    pathlib.Path(line.split()[-1]).resolve()
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines()
    if "libnccl.so" in line and line.split()[-1].startswith("/")
}
if mapped_nccl != {nccl.resolve()}:
    raise AssertionError(
        f"PyTorch mapped NCCL {sorted(map(str, mapped_nccl))}, "
        f"expected {nccl.resolve()}"
    )

if os.environ.get("INSTALL_USB4_RDMA_PROVIDER") == "true" and platform.machine() == "x86_64":
    tbrxe_so = pathlib.Path("/usr/lib/x86_64-linux-gnu/libibverbs/libtbrxe-rdmav34.so")
    tbrxe_driver = pathlib.Path("/etc/libibverbs.d/tbrxe.driver")
    provider_ver_file = pathlib.Path("/etc/appmana/usb4-rdma-provider-version")
    if not tbrxe_so.is_file():
        raise FileNotFoundError(str(tbrxe_so))
    if not tbrxe_driver.is_file() or "driver tbrxe" not in tbrxe_driver.read_text():
        raise AssertionError(f"invalid or missing {tbrxe_driver}")
    expected_provider_ver = os.environ.get("USB4_RDMA_PROVIDER_VERSION", "")
    actual_provider_ver = provider_ver_file.read_text().strip()
    if not expected_provider_ver or not actual_provider_ver.startswith(expected_provider_ver):
        raise AssertionError(
            f"usb4-rdma-provider version {actual_provider_ver!r} does not match "
            f"expected prefix {expected_provider_ver!r}"
        )

site_paths = {
    pathlib.Path(sysconfig.get_paths()["purelib"]),
    pathlib.Path(sysconfig.get_paths()["platlib"]),
}
stable_libtorch = [
    so
    for path in site_paths
    for so in path.glob("vllm/_C_stable_libtorch*.so")
]
if not stable_libtorch:
    raise ModuleNotFoundError("vllm._C_stable_libtorch")
if not any(path.glob("vllm/_moe_C_stable_libtorch*.so") for path in site_paths):
    raise ModuleNotFoundError("vllm._moe_C_stable_libtorch")

if not any(path.glob("flash_mla_cuda*.so") for path in site_paths):
    raise ModuleNotFoundError("flash_mla_cuda")

op_name = b"deepseek_v4_fp8_ds_mla_dequantize_and_gather_k_cache"
if not any(op_name in so.read_bytes() for so in stable_libtorch):
    raise AttributeError(op_name.decode())
PY

ENV VLLM_USAGE_SOURCE production-docker-image
ENV VLLM_BUILD_COMMIT=${VLLM_BUILD_COMMIT:-unknown} \
    VLLM_BUILD_PIPELINE=${VLLM_BUILD_PIPELINE:-local} \
    VLLM_BUILD_URL=${VLLM_BUILD_URL:-} \
    VLLM_IMAGE_TAG=${VLLM_IMAGE_TAG:-local/vllm-openai:dev}
LABEL org.opencontainers.image.source="${VLLM_SOURCE_REPO}" \
      org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
      org.opencontainers.image.version="${VLLM_IMAGE_TAG}" \
      org.opencontainers.image.url="${VLLM_BUILD_URL}" \
      ai.vllm.build.commit="${VLLM_BUILD_COMMIT}" \
      ai.vllm.build.pipeline="${VLLM_BUILD_PIPELINE}" \
      ai.vllm.build.url="${VLLM_BUILD_URL}" \
      ai.vllm.image.tag="${VLLM_IMAGE_TAG}" \
      ai.vllm.source.repo="${VLLM_SOURCE_REPO}" \
      ai.appmana.consumer-int8.spec="${CONSUMER_INT8_SPEC} from ${CONSUMER_INT8_INDEX_URL}" \
      ai.appmana.lmcache.spec="${LMCACHE_SPEC} from ${LMCACHE_INDEX_URL}" \
      ai.appmana.flashmla.spec="${FLASHMLA_SPEC} from ${FLASHMLA_INDEX_URL}" \
      ai.appmana.sparkinfer.spec="${SPARKINFER_SPEC} from ${SPARKINFER_INDEX_URL}" \
      ai.appmana.b12x.spec="${B12X_SPEC} from ${SPARKINFER_INDEX_URL}" \
      ai.appmana.nccl.repo="${APPMANA_NCCL_GIT_REPO}" \
      ai.appmana.nccl.ref="${APPMANA_NCCL_GIT_REF}" \
      ai.appmana.usb4_rdma.provider="${USB4_RDMA_PROVIDER_VERSION}" \
      ai.appmana.usb4_rdma.release_tag="${APPMANA_THUNDERBOLT_RELEASE_TAG}"

# define sagemaker first, so it is not default from `docker build`
FROM vllm-openai-base AS vllm-sagemaker

COPY examples/deployment/sagemaker-entrypoint.sh .
RUN chmod +x sagemaker-entrypoint.sh
ENTRYPOINT ["./sagemaker-entrypoint.sh"]

FROM vllm-openai-base AS vllm-openai

# To run the image as non-root, either build the `vllm-openai-nonroot` target
# below, or in a derived Dockerfile uncomment the following line and ensure
# any additional layers chgrp-0 / chmod-g+rwX paths they write to. The `vllm`
# user (UID 2000, GID 0) is already created in the `vllm-base` stage.
# See docs/deployment/docker.md.
# USER vllm
ENTRYPOINT ["vllm", "serve"]
#################### OPENAI API SERVER ####################

#################### OPENAI API SERVER (NON-ROOT, OPT-IN) ####################
# Non-root-ready variant of `vllm-openai`. Built via:
#   docker build --target vllm-openai-nonroot -t vllm:openai-nonroot \
#       -f docker/Dockerfile .
#
# Runtime behavior:
#   * Default USER is `vllm` (UID 2000, GID 0) created in `vllm-base`.
#   * HOME is /home/vllm, pre-created group-0-writable so arbitrary UIDs in
#     group 0 (OpenShift / `--user <uid>:0`) can also use the image.
#   * Entrypoint wrapper handles the "UID not in /etc/passwd" case for truly
#     arbitrary UIDs by falling back HOME/USER to sane writable defaults.
#   * All cache/config envs (HF_HOME, VLLM_CACHE_ROOT, TRITON_CACHE_DIR, ...)
#     remain unset so their library defaults resolve to $HOME/.cache/... ,
#     which is writable.
FROM vllm-openai AS vllm-openai-nonroot

USER vllm
WORKDIR /home/vllm
ENTRYPOINT ["/usr/local/bin/vllm-nonroot-entrypoint.sh"]
#################### OPENAI API SERVER (NON-ROOT, OPT-IN) ####################
