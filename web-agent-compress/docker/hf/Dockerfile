# HF stateful experiments (patch-drop ablation on MM-Mind2Web).
# Base: vLLM image pinned by digest (torch 2.14.0+cu130, transformers 5.22.2). CUDA 13.0 <= 13.2.
ARG BASE=vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
FROM ${BASE}
ARG LXML_VERSION=5.4.0
ARG PYARROW_VERSION=26.0.1
# 0.2: Prune4Web scoring template (fuzzy match + Porter stemmer)
ARG RAPIDFUZZ_VERSION=3.13.0
ARG NLTK_VERSION=3.9.1
RUN python3 -m pip install --no-cache-dir "lxml==${LXML_VERSION}" "pyarrow==${PYARROW_VERSION}" \
    "rapidfuzz==${RAPIDFUZZ_VERSION}" "nltk==${NLTK_VERSION}"
ENTRYPOINT ["python3"]
