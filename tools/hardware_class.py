"""Classify an E-001 hardware class from llama-server startup log text."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class HardwareClass:
    backend: str
    offload_regime: str
    reason: str


_LOADER = r"\b(?:llm_)?load_tensors:\s*"
_BUFFER = re.compile(
    _LOADER + r"(\S+)\s+model buffer size\s*=\s*(\d+(?:\.\d+)?)\s+MiB\s*$"
)
_LAYERS = re.compile(
    _LOADER + r"offloaded\s+(\d+)/(\d+)\s+layers to GPU\s*$"
)
_LOAD_END = re.compile(
    r"\b(?:llama_context:\s+constructing llama_context\b"
    r"|llama_new_context_with_model:\s+n_ctx\s*=)"
)
_AUX_BUFFER = re.compile(
    r"\b(?:llama_context|llama_new_context_with_model|llama_kv_cache(?:_unified)?):\s*"
    r"(\S+)\s+(?:KV|compute) buffer size\s*=\s*(\d+(?:\.\d+)?)\s+MiB\s*$"
)
_DEVICE_BUFFER = re.compile(
    r"(CUDA|ROCm|HIP|Vulkan|Metal|MTL|SYCL)(?:\d+)?"
    r"(?:_(?:Mapped|REPACK|Private))?",
    re.IGNORECASE,
)


def _buffer_backend(name: str) -> str:
    key = name.lower()
    if key == "cpu" or key.startswith("cpu_") or key == "blas" or key.endswith("_host"):
        return "cpu"
    match = _DEVICE_BUFFER.fullmatch(name)
    if not match:
        return "unknown"
    backend = match[1].lower()
    return {"hip": "rocm", "mtl": "metal"}.get(backend, backend)


def _unknown(reason: str) -> HardwareClass:
    return HardwareClass("unknown", "unknown", reason)


def classify_hardware(log: str) -> HardwareClass:
    """Classify one startup, using model-weight buffers, not device discovery.

    A positive host model buffer means some weights remain in system RAM even
    when all layers are reported offloaded. Full VRAM requires a complete
    buffer report, all layers offloaded and no positive host model buffer.
    The reason is a fixed diagnostic and never includes raw log contents.
    """
    counts = None
    gpu_backends = set()
    host_weights = False
    gpu_auxiliary = False
    complete = False

    for line in log.splitlines():
        if _LOAD_END.search(line):
            complete = True
        match = _LAYERS.search(line)
        if match:
            if complete or counts is not None:
                return _unknown("Multiple model load reports; provide one startup.")
            done, total = map(int, match.groups())
            if total == 0 or done > total:
                return _unknown("Invalid layer offload counts.")
            counts = (done, total)
        elif re.search(_LOADER + r"offloaded\s+.*layers to GPU", line):
            return _unknown("Unrecognized layer offload count.")
        match = _BUFFER.search(line)
        if match:
            if complete:
                return _unknown("Multiple model load reports; provide one startup.")
            name, size = match.groups()
            if float(size) == 0:
                continue
            backend = _buffer_backend(name)
            if backend == "cpu":
                host_weights = True
            elif backend == "unknown":
                return _unknown("Unrecognized nonempty model buffer.")
            else:
                gpu_backends.add(backend)
        elif re.search(_LOADER + r".*\bmodel buffer size\b", line):
            return _unknown("Unrecognized model buffer size record.")

        aux = _AUX_BUFFER.search(line)
        if aux and float(aux[2]) > 0 and _buffer_backend(aux[1]) != "cpu":
            gpu_auxiliary = True

    if not complete:
        return _unknown("Model buffer report has no context-construction marker.")
    if len(gpu_backends) > 1:
        return _unknown("Model weights use multiple GPU backend types.")
    if not gpu_backends:
        if host_weights and (counts is None or counts[0] == 0) and not gpu_auxiliary:
            return HardwareClass("cpu", "cpu_only", "Only host model buffers are reported.")
        return _unknown("No confirmed GPU model buffer or CPU-only placement.")
    if counts is not None and counts[0] == 0:
        return _unknown("GPU model buffers conflict with zero offloaded layers.")

    backend = next(iter(gpu_backends))
    if host_weights or (counts is not None and counts[0] < counts[1]):
        return HardwareClass(backend, "partial_offload", "Not all model weights are on the GPU.")
    if counts is not None and counts[0] == counts[1]:
        return HardwareClass(backend, "full_vram", "All layers offloaded; no positive host model buffer.")
    return _unknown("GPU weights reported but the layer offload count is missing.")
