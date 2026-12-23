"""Startup parser regression tests with synthetic and one published E-001 log."""

from pathlib import Path
import unittest

from tools.hardware_class import classify_hardware


def startup(*lines):
    return "\n".join((*lines, "llama_context: constructing llama_context"))


class HardwareClassTest(unittest.TestCase):
    def assert_class(self, log, backend, regime):
        result = classify_hardware(log)
        self.assertEqual((result.backend, result.offload_regime), (backend, regime))
        self.assertTrue(result.reason)

    def assert_unknown(self, log):
        self.assert_class(log, "unknown", "unknown")

    def test_cuda_full_vram(self):
        self.assert_class(startup(
            "0.12 I load_tensors: offloaded 33/33 layers to GPU",
            "0.13 I load_tensors: CUDA0 model buffer size = 4096.00 MiB",
            "0.14 I load_tensors: CUDA1 model buffer size = 2048.00 MiB",
        ) + "\nllama_context: CUDA_Host compute buffer size = 16.00 MiB",
            "cuda", "full_vram")

    def test_all_layers_offloaded_but_host_weights_remain(self):
        self.assert_class(startup(
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: CPU_Mapped model buffer size = 512.00 MiB",
            "load_tensors: Vulkan0 model buffer size = 8192.00 MiB",
        ), "vulkan", "partial_offload")

    def test_rocm_uses_device_buffer_not_cuda_initialization(self):
        self.assert_class(startup(
            "ggml_cuda_init: found 1 ROCm device",
            "load_tensors: offloaded 20/33 layers to GPU",
            "load_tensors: ROCm0 model buffer size = 4096.00 MiB",
            "load_tensors: ROCm_Host model buffer size = 1024.00 MiB",
        ), "rocm", "partial_offload")

    def test_metal_and_sycl_device_buffer_names(self):
        for name, backend in (("Metal_Mapped", "metal"), ("MTL0_Mapped", "metal"),
                              ("SYCL0", "sycl"), ("HIP0", "rocm")):
            with self.subTest(name=name):
                self.assert_class(startup(
                    "load_tensors: offloaded 25/25 layers to GPU",
                    f"load_tensors: {name} model buffer size = 2048.00 MiB",
                ), backend, "full_vram")

    def test_cpu_only_despite_device_discovery(self):
        self.assert_class(startup(
            "ggml_cuda_init: found 1 CUDA device",
            "load_tensors: offloaded 0/33 layers to GPU",
            "load_tensors: CPU_Mapped model buffer size = 3072.00 MiB",
        ), "cpu", "cpu_only")

    def test_cpu_build_without_gpu_layer_report(self):
        self.assert_class(startup(
            "llm_load_tensors: CPU_AARCH64 model buffer size = 1024.00 MiB",
        ), "cpu", "cpu_only")

    def test_partial_layer_count_without_host_buffer_record(self):
        self.assert_class(startup(
            "load_tensors: offloaded 12/33 layers to GPU",
            "load_tensors: CUDA0 model buffer size = 1024.00 MiB",
        ), "cuda", "partial_offload")

    def test_zero_host_buffer_does_not_indicate_partial_offload(self):
        self.assert_class(startup(
            "load_tensors: offloaded 33/33 layers to GPU",
            "load_tensors: CPU_Mapped model buffer size = 0.00 MiB",
            "load_tensors: CUDA0 model buffer size = 4096.00 MiB",
        ), "cuda", "full_vram")

    def test_device_discovery_is_not_placement_evidence(self):
        self.assert_unknown(startup("ggml_cuda_init: found 1 CUDA device"))

    def test_missing_layer_count_does_not_prove_full_vram(self):
        self.assert_unknown(startup("load_tensors: CUDA0 model buffer size = 4096.00 MiB"))

    def test_truncated_report(self):
        self.assert_unknown("load_tensors: offloaded 33/33 layers to GPU\n"
                            "load_tensors: CUDA0 model buffer size = 4096.00 MiB")

    def test_unrecognized_or_mixed_device_buffers(self):
        for name in ("RPC0", "Vulkan0"):
            with self.subTest(name=name):
                self.assert_unknown(startup(
                    "load_tensors: offloaded 33/33 layers to GPU",
                    "load_tensors: CUDA0 model buffer size = 4096.00 MiB",
                    f"load_tensors: {name} model buffer size = 512.00 MiB",
                ))

    def test_conflicting_and_multiple_layer_reports(self):
        for count in ("0/33", "34/33", "0/0", "-1/33"):
            with self.subTest(count=count):
                self.assert_unknown(startup(
                    f"load_tensors: offloaded {count} layers to GPU",
                    "load_tensors: CUDA0 model buffer size = 1024.00 MiB",
                ))
        self.assert_unknown(startup(
            "load_tensors: offloaded 12/33 layers to GPU",
            "load_tensors: offloaded 33/33 layers to GPU",
            "load_tensors: CUDA0 model buffer size = 2048.00 MiB",
        ))

    def test_second_model_buffer_report_is_ambiguous(self):
        log = startup(
            "load_tensors: offloaded 33/33 layers to GPU",
            "load_tensors: CUDA0 model buffer size = 4096.00 MiB",
        )
        self.assert_unknown(log + "\nload_tensors: CPU_Mapped model buffer size = 512.00 MiB")

    def test_legacy_loader_and_context_marker(self):
        self.assert_class(
            "llm_load_tensors: offloaded 17/17 layers to GPU\n"
            "llm_load_tensors: CUDA0 model buffer size = 768.00 MiB\n"
            "llama_new_context_with_model: n_ctx = 512",
            "cuda", "full_vram")

    def test_unknown_accelerator_use_with_cpu_weights(self):
        log = startup("load_tensors: CPU model buffer size = 1024.00 MiB")
        self.assert_unknown(log + "\nllama_kv_cache: CUDA0 KV buffer size = 128.00 MiB")

    def test_fit_probes_skipped_before_real_load(self):
        probe = startup(
            "print_info: no_alloc              = 1",
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 0.00 MiB",
            "load_tensors: Vulkan_Host model buffer size = 0.00 MiB",
            "load_tensors: CPU model buffer size = 0.00 MiB",
        ) + "\nsched_reserve: Vulkan0 compute buffer size = 2565.30 MiB"
        real = startup(
            "0.42 I print_info: no_alloc = 0",
            "load_tensors: offloaded 20/42 layers to GPU",
            "load_tensors: CPU model buffer size = 2048.00 MiB",
            "load_tensors: Vulkan0 model buffer size = 4096.00 MiB",
        )
        self.assert_class("\n".join([probe] * 11 + [real]),
                          "vulkan", "partial_offload")

    def test_probe_context_and_auxiliary_do_not_contaminate_real_cpu_load(self):
        probe = startup(
            "print_info: no_alloc = 1",
            "load_tensors: offloaded 0/42 layers to GPU",
            "load_tensors: CPU model buffer size = 0.00 MiB",
        ) + "\nsched_reserve: Vulkan0 compute buffer size = 2565.30 MiB"
        real = startup(
            "print_info: no_alloc = 0",
            "load_tensors: offloaded 0/42 layers to GPU",
            "load_tensors: CPU model buffer size = 4096.00 MiB",
        )
        self.assert_class(probe + "\n" + real, "cpu", "cpu_only")

    def test_probe_only_is_unknown(self):
        probe = startup(
            "print_info: no_alloc = 1",
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 0.00 MiB",
            "load_tensors: CPU model buffer size = 0.00 MiB",
        )
        result = classify_hardware(probe)
        self.assertEqual((result.backend, result.offload_regime),
                         ("unknown", "unknown"))
        self.assertIn("-lv 4", result.reason)

    def test_full_vram_after_marked_probe(self):
        probe = startup(
            "print_info: no_alloc = 1",
            "load_tensors: offloaded 10/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 0.00 MiB",
            "load_tensors: CPU model buffer size = 0.00 MiB",
        )
        real = startup(
            "print_info: no_alloc = 0",
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 8192.00 MiB",
            "load_tensors: CPU model buffer size = 0.00 MiB",
        )
        self.assert_class(probe + "\n" + real, "vulkan", "full_vram")

    def test_unmarked_load_after_probe_is_not_assumed_real(self):
        probe = startup(
            "print_info: no_alloc = 1",
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 0.00 MiB",
        )
        self.assert_unknown(probe + "\n" + startup(
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 8192.00 MiB",
        ))

    def test_two_real_loads_with_probe_between_remain_ambiguous(self):
        real = startup(
            "print_info: no_alloc = 0",
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 4096.00 MiB",
        )
        probe = startup(
            "print_info: no_alloc = 1",
            "load_tensors: offloaded 42/42 layers to GPU",
            "load_tensors: Vulkan0 model buffer size = 0.00 MiB",
        )
        self.assert_unknown("\n".join((real, probe, real)))

    def test_current_auxiliary_formats_guard_cpu_only(self):
        log = startup(
            "print_info: no_alloc = 0",
            "load_tensors: offloaded 0/42 layers to GPU",
            "load_tensors: CPU model buffer size = 4096.00 MiB",
        )
        for line in (
            "sched_reserve: Vulkan0 compute buffer size = 2565.30 MiB",
            "llama_memory_recurrent: Vulkan0 RS buffer size = 128.00 MiB",
        ):
            with self.subTest(line=line):
                self.assert_unknown(log + "\n" + line)

    def test_zero_or_host_only_auxiliary_does_not_preclude_cpu_only(self):
        log = startup(
            "load_tensors: CPU model buffer size = 4096.00 MiB",
        )
        for line in (
            "sched_reserve: Vulkan_Host compute buffer size = 16.00 MiB",
            "sched_reserve: Vulkan0 compute buffer size = 0.00 MiB",
            "llama_memory_recurrent: CPU RS buffer size = 128.00 MiB",
            "llama_memory_recurrent: Vulkan0 RS buffer size = 0.00 MiB",
        ):
            with self.subTest(line=line):
                self.assert_class(log + "\n" + line, "cpu", "cpu_only")

    def test_published_e001_default_verbosity(self):
        # Use the existing repository fixture; do not copy or emit its contents.
        fixture = (Path(__file__).resolve().parents[1] / "data" / "nodes"
                   / "node-0" / "E-001_2026-12-16_logs" / "01_ub512.log")
        result = classify_hardware(fixture.read_text(encoding="utf-8"))
        self.assertEqual((result.backend, result.offload_regime),
                         ("unknown", "unknown"))
        self.assertEqual(result.reason,
                         "No real model placement report; capture startup with -lv 4.")

    def test_malformed_size_and_reason_does_not_echo_log(self):
        result = classify_hardware(startup("load_tensors: custom-name model buffer size = malformed"))
        self.assertEqual(result.backend, "unknown")
        self.assertNotIn("custom-name", result.reason)


if __name__ == "__main__":
    unittest.main()
