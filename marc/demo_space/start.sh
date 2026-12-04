set -eu
mkdir -p /tmp/models
[ -f /tmp/models/marc.gguf ] || curl -fsSL "$GGUF_URL" -o /tmp/models/marc.gguf
/app/llama-server -m /tmp/models/marc.gguf --host 127.0.0.1 --port 8080 -c 12288 --parallel 1 -ngl 0 --threads "$(nproc)" &
exec python3 /srv/server.py
