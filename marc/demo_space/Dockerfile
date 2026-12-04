FROM ghcr.io/ggml-org/llama.cpp:server
RUN apt-get update && apt-get install -y --no-install-recommends python3 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY server.py system_prompt.txt samples.json benchmarks.json start.sh ./
ENV GGUF_URL=https://huggingface.co/singularity-layer/Singularity-MARC-0.8B-GGUF/resolve/main/Singularity-MARC-0.8B-Q8_0.gguf
EXPOSE 7860
ENTRYPOINT ["bash", "/srv/start.sh"]
