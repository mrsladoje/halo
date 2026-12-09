# Source me. A stock vLLM 0.32.0 venv (the Gate 2 install) at /tmp/vllm on the container disk. uv cannot lock files
# on a Modal volume, so the venv is built on local disk and a plain tar of it (with its Python) is kept on the
# halo-hf-cache volume: the first job builds and saves it, later jobs unpack it.
export UV_PYTHON_INSTALL_DIR=/tmp/uvpy UV_CACHE_DIR=/tmp/uvcache
V=/tmp/vllm
TAR=/cache/venvs/vllm-0.32.0.tar
ok() { "$V/bin/python" -c "import vllm, lm_eval, langdetect" >/dev/null 2>&1; }
if ! ok && [ -f "$TAR" ]; then echo "vllm venv: unpacking $TAR"; tar xf "$TAR" -C / || true; fi
if ! ok; then
  echo "vllm venv: building $V"; rm -rf "$V"
  uv venv -q -p 3.12 "$V" && uv pip install -q --python "$V/bin/python" vllm==0.32.0 \
    && uv pip install -q --python "$V/bin/python" --no-deps lm-eval==0.4.9 \
    && uv pip install -q --python "$V/bin/python" langdetect immutabledict nltk packaging \
    || { echo "vllm venv install FAILED" >&2; return 1; }
  mkdir -p /cache/venvs && tar cf "$TAR.part" -C / tmp/vllm tmp/uvpy && mv "$TAR.part" "$TAR" && echo "vllm venv saved to $TAR"
fi
"$V/bin/python" -c "import vllm; print('vllm', vllm.__version__)"
mkdir -p /tmp/src && rm -rf /tmp/src/halo_sport && cp -r /workspace/halo_sport /tmp/src/
PYV="env PATH=$V/bin:$PATH PYTHONPATH=/tmp/src $V/bin/python"
