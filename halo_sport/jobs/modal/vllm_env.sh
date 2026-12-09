# Source me. A stock vLLM 0.32.0 venv (the Gate 2 install), cached on the halo-hf-cache volume: built once, reused.
export UV_PYTHON_INSTALL_DIR=/cache/uv-python UV_CACHE_DIR=/cache/uv-cache
V=/cache/venvs/vllm-0.32.0
if ! "$V/bin/python" -c "import vllm, lm_eval, langdetect" >/dev/null 2>&1; then
  echo "vllm venv: building $V"; rm -rf "$V"; mkdir -p /cache/venvs
  uv venv -q -p 3.12 "$V" && uv pip install -q --python "$V/bin/python" vllm==0.32.0 \
    && uv pip install -q --python "$V/bin/python" --no-deps lm-eval==0.4.9 \
    && uv pip install -q --python "$V/bin/python" langdetect immutabledict nltk packaging \
    || { echo "vllm venv install FAILED" >&2; return 1; }
fi
"$V/bin/python" -c "import vllm; print('vllm', vllm.__version__)"
mkdir -p /tmp/src && rm -rf /tmp/src/halo_sport && cp -r /workspace/halo_sport /tmp/src/
PYV="env PATH=$V/bin:$PATH PYTHONPATH=/tmp/src $V/bin/python"
