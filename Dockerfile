# LPV-MPC for Lateral Control in Full-Scale Autonomous Racing (Jardali et al., ICRA 2026)
# Python simulator of the LPV-MPC lateral controller (acados SQP-RTI + CasADi), CPU only.
#
# Build:
#   docker build --progress=plain -t osrr/hassanjardali__mpc_for_lateral_control_with_acados:demo .
# Run the headless demo (one closed lap on racelines/raceline_PP.csv with the upstream
# animate_simulation(..., plots_only_complete_lap=True), prints lap statistics and
# "[demo] RESULT: PASS|FAIL"; plot saved to /out/lap.png):
#   docker run --rm --name osrr_lpvmpc -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/out:/out \
#     osrr/hassanjardali__mpc_for_lateral_control_with_acados:demo
# Options (env): DEMO_OUT [/out]  DEMO_MAX_CTE [0.1] (m, mean CTE after convergence)
# Interactive upstream simulator (needs X11):
#   docker run --rm -it -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix <image> python3 2d_simulator.py
FROM python:3.11-slim-bookworm

ARG ACADOS_VERSION=v0.5.3
ARG TERA_VERSION=v0.2.0
ARG JOBS=3

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# acados v0.5.3 (Dec 2025, last release before the repo's Apr 2026 commit), built with qpOASES as
# the README says; tera_renderer binary fetched at build time (acados_template would download it at run time)
RUN git clone --depth 1 -b ${ACADOS_VERSION} https://github.com/acados/acados.git /opt/acados \
    && cd /opt/acados && git submodule update --init --recursive --depth 1 \
    && mkdir build && cd build \
    && cmake -DACADOS_WITH_QPOASES=ON .. \
    && make install -j${JOBS} \
    && curl -fsSL -o /opt/acados/bin/t_renderer \
        https://github.com/acados/tera_renderer/releases/download/${TERA_VERSION}/t_renderer-${TERA_VERSION}-linux-amd64 \
    && chmod +x /opt/acados/bin/t_renderer

ENV ACADOS_SOURCE_DIR=/opt/acados \
    LD_LIBRARY_PATH=/opt/acados/lib \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && pip install --no-cache-dir -e /opt/acados/interfaces/acados_template

WORKDIR /mpc
COPY . /mpc

CMD ["python3", "docker/run_demo.py"]
