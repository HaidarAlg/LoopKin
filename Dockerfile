# LoopKin command-line tool: docker run --rm -v "$PWD:/data" ghcr.io/haidaralg/loopkin <command> ...
FROM python:3.12-slim

LABEL org.opencontainers.image.title="LoopKin" \
      org.opencontainers.image.description="Kinetic analysis of TGA data from chemical-looping and CO2-capture experiments" \
      org.opencontainers.image.source="https://github.com/HaidarAlg/LoopKin" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.authors="Haidar Algifari"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /opt/loopkin
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . && useradd --create-home --uid 1000 loopkin

USER loopkin
WORKDIR /data
ENTRYPOINT ["loopkin"]
CMD ["--help"]
