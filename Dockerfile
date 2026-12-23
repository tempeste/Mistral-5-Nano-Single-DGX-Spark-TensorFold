# Single-DGX-Spark (GB10 SM12.1, arm64) zero-shell Chainguard image for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF=29384f86d453405a97ad56fdef9ff59cdb72b8a0

FROM ${BASE_IMAGE} AS build
ARG ZIG_VERSION
ARG ZIG_SHA256
ARG TF_REPO
ARG TF_REF
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD
COPY patches/*.patch /tmp/patches/
RUN cd /tensorfold && \
    for p in /tmp/patches/*.patch; do git apply --check "$p" && git apply "$p"; done && \
    /opt/zig/zig build \
      -Dnemochonk-nvcc=/usr/local/cuda/bin/nvcc \
      -Dnemochonk-sm=121 \
      -Doptimize=fast \
      --prefix /opt/tensorfold/native \
      -j"$(nproc)" \
      nemochonk-cuda-serve nemochonk-cuda-check
RUN mkdir -p /out-cuda/usr/local/cuda/lib64 /out-app/opt/tensorfold/native/bin /out-app/opt/tensorfold/native/lib && \
    cp -a /usr/local/cuda/lib64/libcublas.so.13* /usr/local/cuda/lib64/libcublasLt.so.13* /out-cuda/usr/local/cuda/lib64/ && \
    cp /opt/tensorfold/native/bin/tensorfold-nemochonk /opt/tensorfold/native/bin/tf-nemochonk-cuda-check /out-app/opt/tensorfold/native/bin/

FROM cgr.dev/chainguard/glibc-dynamic:latest
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_CACHE_PATH=/cache/nv \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/tensorfold/native/lib:/usr/lib/aarch64-linux-gnu \
    PATH=/opt/tensorfold/native/bin:/usr/local/bin:/usr/bin:/bin
COPY --from=build /out-cuda /
COPY --from=build /out-app /
WORKDIR /workspace
ENTRYPOINT []
