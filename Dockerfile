# Runtime image for `sws serve`. The index and model are not in the repo:
# mount them at /data (index.sws and model/ with model.safetensors, vocab.txt, config.json).
FROM python:3.12-slim AS build
RUN pip install --no-cache-dir ziglang==0.15.2
WORKDIR /src
COPY build.zig build.zig.zon ./
COPY src src
RUN python -m ziglang build -Doptimize=ReleaseSafe -Dcpu=x86_64_v3

FROM debian:bookworm-slim
COPY --from=build /src/zig-out/bin/sws /usr/local/bin/sws
COPY web /app/web
WORKDIR /app
EXPOSE 8080
CMD ["sws", "serve", "--index", "/data/index.sws", "--model", "/data/model", "--web", "/app/web", "--host", "0.0.0.0", "--port", "8080"]
