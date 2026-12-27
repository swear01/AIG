# Self-hosted GitHub Actions runner for AIG CI: CUDA 13.5 devel toolkit,
# GCC 16.2 (conda-forge, the same build the project targets), CMake 4.4, Ninja,
# Python 3, Berkeley ABC for the CEC tests, and the Actions runner.
# Build and run with ci/runner/runner.sh; see README.md.
# Two images: `pick` asks the dispatcher where to run (ci/dispatch), `gpu` builds and tests.
ARG RUNNER_VERSION=2.338.2
ARG RUNNER_SHA256=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40

FROM ubuntu:26.04 AS pick
ARG RUNNER_VERSION
ARG RUNNER_SHA256
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3 \
    && mkdir -p /opt/actions-runner && cd /opt/actions-runner \
    && curl -fsSL -o /tmp/runner.tgz \
      "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz" \
    && echo "${RUNNER_SHA256}  /tmp/runner.tgz" | sha256sum -c - \
    && tar -xzf /tmp/runner.tgz && rm /tmp/runner.tgz \
    && ./bin/installdependencies.sh \
    && rm -rf /var/lib/apt/lists/*
ARG RUNNER_UID=1000
RUN (userdel -r ubuntu 2>/dev/null || true) \
    && useradd -m -u "${RUNNER_UID}" -s /bin/bash runner \
    && install -d -o runner -g runner /work \
    && chown -R runner:runner /opt/actions-runner
COPY --chmod=0755 entrypoint.sh /usr/local/bin/runner-entrypoint
COPY --chmod=0755 job-started.sh ask.py /opt/aig-runner/
ENV ACTIONS_RUNNER_HOOK_JOB_STARTED=/opt/aig-runner/job-started.sh
USER runner
ENTRYPOINT ["/usr/local/bin/runner-entrypoint"]

FROM nvidia/cuda:13.5.0-devel-ubuntu26.04 AS gpu
ARG RUNNER_VERSION
ARG RUNNER_SHA256
ARG ABC_COMMIT=ff1075f95038593c34c2303d537c2643d83e3f2f
ARG MICROMAMBA_VERSION=2.4.0-0
ARG MICROMAMBA_SHA256=47501108624fa857ffb7c57e9eaf7cec641ec075e4b44b23a00b2f162e251cc0
ARG CMAKE_VERSION=4.4.2
ARG CMAKE_SHA256=3ada9a3f5d8a85413579bdd0ea6aa8e8da86efdd6d15c91a1afa517f2021956c

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    PATH=/usr/local/cuda/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
      bash bzip2 ca-certificates curl git jq make ninja-build \
      python3 tar util-linux xz-utils zstd \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

# GCC 16.2 from conda-forge into /opt/gcc-16.2. CMake picks g++-16/gcc-16
# from PATH (cmake/AigSelectCompiler.cmake); binaries carry an rpath to its lib.
RUN curl -fsSL "https://github.com/mamba-org/micromamba-releases/releases/download/${MICROMAMBA_VERSION}/micromamba-linux-64" \
      -o /tmp/micromamba \
    && echo "${MICROMAMBA_SHA256}  /tmp/micromamba" | sha256sum -c - \
    && chmod +x /tmp/micromamba \
    && MAMBA_ROOT_PREFIX=/tmp/mamba /tmp/micromamba create -y -p /opt/gcc-16.2 \
         --override-channels -c conda-forge gcc=16.2.0 gxx=16.2.0 \
    && rm -rf /tmp/micromamba /tmp/mamba /opt/gcc-16.2/pkgs \
    && ln -s /opt/gcc-16.2/bin/gcc /usr/local/bin/gcc-16 \
    && ln -s /opt/gcc-16.2/bin/g++ /usr/local/bin/g++-16 \
    && g++-16 -dumpfullversion

# Berkeley ABC for the CEC tests (system GCC is fine for ABC).
RUN git clone --filter=blob:none https://github.com/berkeley-abc/abc.git /tmp/abc \
    && git -C /tmp/abc checkout -q "${ABC_COMMIT}" \
    && make -C /tmp/abc -j"$(nproc)" ABC_USE_NO_READLINE=1 ABC_USE_PIC=1 abc \
    && install -m 0755 /tmp/abc/abc /usr/local/bin/abc \
    && abc -q "version" | grep -q "UC Berkeley, ABC" \
    && rm -rf /tmp/abc

WORKDIR /opt/actions-runner
RUN mkdir -p /opt/actions-runner \
    && curl -fsSL -o /tmp/runner.tgz \
      "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz" \
    && echo "${RUNNER_SHA256}  /tmp/runner.tgz" | sha256sum -c - \
    && tar -xzf /tmp/runner.tgz -C /opt/actions-runner \
    && rm /tmp/runner.tgz \
    && ./bin/installdependencies.sh \
    && rm -rf /var/lib/apt/lists/*

# Unprivileged runner user. runner.sh passes the host user's UID so the
# bind-mounted GPU lock file is writable; /work becomes the work volume.
ARG RUNNER_UID=1000
RUN (userdel -r ubuntu 2>/dev/null || true) \
    && useradd -m -u "${RUNNER_UID}" -s /bin/bash runner \
    && mkdir -p /work \
    && chown runner:runner /work \
    && chown -R runner:runner /opt/actions-runner

# Kitware CMake: Ubuntu's 4.2 does not know the CUDA23 dialect for nvcc.
RUN curl -fsSL -o /tmp/cmake.tgz \
      "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-x86_64.tar.gz" \
    && echo "${CMAKE_SHA256}  /tmp/cmake.tgz" | sha256sum -c - \
    && mkdir -p /opt/cmake \
    && tar -xzf /tmp/cmake.tgz -C /opt/cmake --strip-components=1 \
    && rm /tmp/cmake.tgz \
    && ln -s /opt/cmake/bin/cmake /opt/cmake/bin/ctest /opt/cmake/bin/cpack /usr/local/bin/ \
    && cmake --version

COPY --chmod=0755 entrypoint.sh /usr/local/bin/runner-entrypoint
# Runs before every job and rejects pull requests from forks (README.md, Security).
COPY --chmod=0755 job-started.sh /opt/aig-runner/job-started.sh
ENV ACTIONS_RUNNER_HOOK_JOB_STARTED=/opt/aig-runner/job-started.sh

USER runner
ENTRYPOINT ["/usr/local/bin/runner-entrypoint"]
