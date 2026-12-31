# Multi-stage Dockerfile for the Epzero distributed cluster.
# Build from the repository root:
#   docker build -f deploy/Dockerfile --target node   -t epzero-node .
#   docker build -f deploy/Dockerfile --target router -t epzero-router .

# ---------------------------------------------------------------------------
# Stage 1: Build C++20 epzero-node (gRPC + protobuf + SIMD engine)
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS node-builder

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    ninja-build \
    pkg-config \
    libgrpc++-dev \
    libprotobuf-dev \
    protobuf-compiler \
    protobuf-compiler-grpc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY proto ./proto
COPY engine ./engine

RUN cmake -S engine -B /build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DEPZERO_BUILD_TESTS=OFF \
      -DEPZERO_BUILD_BENCH=OFF \
      -DEPZERO_BUILD_C_API=OFF \
      -DEPZERO_BUILD_CUDA=OFF \
      -DEPZERO_BUILD_NODE=ON \
    && cmake --build /build --target epzero_node \
    && strip /build/epzero-node

# ---------------------------------------------------------------------------
# Stage 2: Minimal epzero-node runtime image
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS node

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates \
    libgrpc++1.51t64 \
    libprotobuf32t64 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin epzero \
    && mkdir -p /var/lib/epzero/data \
    && chown -R epzero:epzero /var/lib/epzero

COPY --from=node-builder /build/epzero-node /usr/local/bin/epzero-node

USER epzero
VOLUME ["/var/lib/epzero/data"]
EXPOSE 7000
ENTRYPOINT ["/usr/local/bin/epzero-node"]

# ---------------------------------------------------------------------------
# Stage 3: Build Go epzero-router & epzero-ctl
# ---------------------------------------------------------------------------
FROM golang:1.24-bookworm AS router-builder

ENV GOTOOLCHAIN=auto
WORKDIR /src/cluster
COPY cluster/go.mod cluster/go.sum ./
RUN go mod download
COPY cluster ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/epzero-router ./cmd/epzero-router \
    && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/epzero-ctl ./cmd/epzero-ctl

# ---------------------------------------------------------------------------
# Stage 4: Minimal epzero-router runtime image
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS router

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin epzero

COPY --from=router-builder /out/epzero-router /usr/local/bin/epzero-router
COPY --from=router-builder /out/epzero-ctl /usr/local/bin/epzero-ctl

USER epzero
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/epzero-router"]
