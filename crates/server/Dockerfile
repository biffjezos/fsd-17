# The compute server for a rented NVIDIA machine (vast.ai or any host with the NVIDIA container runtime).
# Build from the repository root:  docker build -f crates/server/Dockerfile -t fsd-server .
# (the workflow .github/workflows/server-image.yml does this and publishes the image, so no one has to run docker by hand)

FROM rust:1-bookworm AS build
WORKDIR /src
# the root manifest holds the version and licence the two library crates inherit
COPY Cargo.toml Cargo.toml
COPY crates/core crates/core
COPY crates/nn crates/nn
COPY crates/gputrain crates/gputrain
COPY crates/cudatrain crates/cudatrain
COPY crates/server crates/server
WORKDIR /src/crates/server
RUN cargo build --release --locked

# ONNX Runtime with the CUDA provider: version 1.22 is the one the `ort` binding is built for (feature api-22); it wants CUDA 12 and cuDNN 9.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
ARG ORT_VERSION=1.22.0
# libvulkan1: FSD_TRAIN_DEVICE=gpu runs the trainer's WGSL kernels through Vulkan (the NVIDIA runtime must offer the "graphics" capability, set below)
# cuda-nvrtc-12-6: the CUDA trainer compiles its kernels when it starts (libnvrtc.so.12)
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libvulkan1 cuda-nvrtc-12-6 && rm -rf /var/lib/apt/lists/*
# the loader finds the NVIDIA driver through this file; the container runtime writes it when graphics is enabled, this one is the fallback location for hosts that mount only the driver libraries
RUN mkdir -p /etc/vulkan/icd.d && printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}\n' > /etc/vulkan/icd.d/nvidia_icd.json
# cloudflared (Cloudflare's own release, the latest at build time, NOT pinned): only started when FSD_TUNNEL=quick, to get an https address on a host that offers none
RUN curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared && cloudflared --version
RUN curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-gpu-${ORT_VERSION}.tgz" \
      | tar xz -C /opt && mv /opt/onnxruntime-linux-x64-gpu-${ORT_VERSION} /opt/onnxruntime
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    ORT_DYLIB_PATH=/opt/onnxruntime/lib/libonnxruntime.so \
    LD_LIBRARY_PATH=/opt/onnxruntime/lib \
    FSD_BACKEND=ort:cuda \
    FSD_TRAIN_DEVICE=cuda \
    FSD_MODELS=/models \
    FSD_GRAPHS=/opt/fsd/graphs \
    FSD_ADDR=0.0.0.0:8080
COPY --from=build /src/crates/server/target/release/fsd-server /usr/local/bin/fsd-server
COPY crates/server/models.txt /opt/fsd/models.txt
COPY crates/server/scripts /opt/fsd/scripts
COPY web/models /opt/fsd/graphs
ARG FSD_BUILD=unknown
ENV FSD_MODEL_LIST=/opt/fsd/models.txt \
    FSD_BUILD=$FSD_BUILD
EXPOSE 8080
# FSD_TOKEN and FSD_ORIGIN have no default and the server refuses to start without them. FSD_FETCH names the networks to download
# (default: outdoor-small indoor-small segformer); FSD_PRELOAD the ones to build at start, so a card that does not work stops the container.
ENTRYPOINT ["/opt/fsd/scripts/start.sh"]
