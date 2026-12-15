FROM ghcr.io/ggml-org/llama.cpp:server-cuda

ENTRYPOINT []
USER root

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/workspace/hf_cache \
    SERVERLESS=true \
    MODEL_PORT=8000 \
    WORKER_PORT=3000 \
    LLAMA_PORT=8081 \
    USE_SSL=false \
    REPORT_ADDR=https://run.vast.ai \
    MODEL_LOG_FILE=/opt/workspace/model.log \
    ORPHEUS_GGUF_PATH=/opt/models/Orpheus-3b-Italian_Spanish-FT-Q8_0.gguf

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    libsndfile1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir \
    snac \
    soundfile \
    numpy \
    requests \
    fastapi \
    uvicorn \
    vastai \
    pydantic \
    huggingface-hub

RUN mkdir -p /opt/models /opt/workspace/hf_cache /opt/vast-tts && \
    python -c "import os; from huggingface_hub import hf_hub_download; p=hf_hub_download('lex-au/Orpheus-3b-Italian_Spanish-FT-Q8_0.gguf', 'Orpheus-3b-Italian_Spanish-FT-Q8_0.gguf', local_dir='/opt/models'); sz=os.path.getsize(p); print('GGUF', p, sz); assert sz > 3_000_000_000" && \
    python -c "from snac import SNAC; SNAC.from_pretrained('hubertsiuzdak/snac_24khz'); print('SNAC OK')" && \
    (command -v llama-server || test -x /app/llama-server || test -x /usr/local/bin/llama-server)

WORKDIR /opt/vast-tts
COPY tts_server.py worker.py start.sh /opt/vast-tts/
RUN sed -i 's/\r$//' /opt/vast-tts/start.sh && chmod +x /opt/vast-tts/start.sh

ENV LD_LIBRARY_PATH="/app:/usr/local/lib:${LD_LIBRARY_PATH}"
RUN (LD_LIBRARY_PATH="/app:/usr/local/lib:${LD_LIBRARY_PATH}" /app/llama-server --version || LD_LIBRARY_PATH="/app:/usr/local/lib:${LD_LIBRARY_PATH}" llama-server --version)

EXPOSE 3000 8000
CMD ["/bin/bash", "/opt/vast-tts/start.sh"]
