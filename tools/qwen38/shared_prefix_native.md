# Qwen3.8 packed shared-prefix native build

Use the MIT-licensed q27 reference source at commit `328ea56a89b92fcdc1fbd51c68159cc7a2db8375`. The lock file pins the source payload and the original and patched bytes of each changed file. Use a clean source checkout or extract the pinned source payload. The upstream license is included in `shared_prefix_native.LICENSE`. Keep it with the build.

From the root of that source checkout, check and apply `shared_prefix_native.patch` with `git apply --check` and then `git apply`. Configure CMake from the patched `engine` directory with a CUDA toolchain supporting SM 120a and build the Release `q27` target. Check the configured library path and SHA-256 in the Garnet batch artifact before loading it. A rebuild can produce a different DLL hash, so configure Garnet with the hash of the file it will load.

The opt-in runtime paths require `Q27_GPU_BATCH_PACKED_PREFILL=stream`. Set `Q27_PACK_SHORT_SHARED_SUBSET=1` to allow a batch of eligible short suffixes to share the same prefix. Set `Q27_PACKED_FIRST_HEAD_BATCH=1` and `Q27_DEFER_PACKED_SHARED_DRAFT=1` to allow a whole group to use page-aligned prefix reuse and initialize the draft context after publishing the first token. The latter allocates roughly 175 MiB of GPU workspace at the tested 3,584-token prefill chunk.

The lock records the other native options and the exact input and output token hashes from the four-request RTX 5090 runs. The benchmark reports median first-token latency, median per-request decode rate, and total output rate. The vLLM MTP3 values are the corresponding archived matched-workload measurements.
