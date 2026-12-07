# SPDX-License-Identifier: Apache-2.0
"""GPU-resident Qwen3.8-27B batch execution via the pinned native engine ABI."""
import ctypes as C
import hashlib
import json
import os
import sys
import threading
import time
from functools import cache
from itertools import groupby, permutations
from pathlib import Path
from statistics import median


BATCH_SIZE = 4
CONTEXT = 4096
PREFILL_CHUNK = 512
WIDE_PREFILL_CHUNK = 3072
PREFILL_CHUNKS = (PREFILL_CHUNK, 1536, WIDE_PREFILL_CHUNK, 3584)
ROLLING_BATCH_SIZE = 8
ROLLING_QUEUE_CAPACITY = 12
ROLLING_PREFIX_SLOTS = 2
DRAFT_BLOCK = 8
TOKEN_COUNT = 248320
NATIVE_OUTPUT_STRIDE = 16
PackedFirstCallback = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_int32), C.c_int, C.c_void_p)


def validate_artifact(spec):
    if not isinstance(spec, dict) or set(spec) != {"library", "sha256", "draftCheckpoint", "draftVocabulary"}:
        raise ValueError("Native Qwen3.8 batch requires a pinned library, draft checkpoint and vocabulary path")
    if any(not isinstance(spec[k], str) or not Path(spec[k]).is_absolute()
           for k in ("library", "draftCheckpoint", "draftVocabulary")):
        raise ValueError("Native Qwen3.8 batch artifacts require absolute paths")
    digest = spec["sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Native Qwen3.8 batch requires a lowercase SHA256 digest")


def common_chunk_prefix(rows, prefill_chunk=PREFILL_CHUNK, minimum_suffix=1):
    if len(rows) < 2:
        return 0
    # Keep at least one token to score in every lane. Reuse only complete
    # prefill chunks so the split preserves the engine's arithmetic.
    length = min(map(len, rows)) - minimum_suffix
    matched = 0
    for start in range(0, length - prefill_chunk + 1, prefill_chunk):
        stop = start + prefill_chunk
        prefix = rows[0][start:stop]
        if any(row[start:stop] != prefix for row in rows[1:]):
            break
        matched = stop
    return matched


def _prefill_groups(rows, prefill_chunk):
    wide = prefill_chunk in (WIDE_PREFILL_CHUNK, 3584)
    # The wide profile keeps the suffix on the prefill GEMM path.
    minimum_suffix = 128 if wide else 1
    alignment = 128 if wide else prefill_chunk
    threshold = PREFILL_CHUNK if wide else prefill_chunk
    keys = (tuple(row[:threshold]) if len(row) - minimum_suffix >= threshold else None for row in rows)
    if wide:
        by_prefix = {}
        for lane, key in enumerate(keys):
            if key is not None:
                by_prefix.setdefault(key, []).append(lane)
        candidates = by_prefix.values()
    else:
        # Legacy profiles already use adjacent groups with fixed chunk arithmetic.
        candidates = ([lane for lane, _ in group]
                      for key, group in groupby(enumerate(keys), key=lambda item: item[1])
                      if key is not None)
    for lanes in candidates:
        if len(lanes) > 1:
            prefix = common_chunk_prefix([rows[i] for i in lanes], alignment, minimum_suffix)
            yield lanes, prefix


def _rolling_prefill_groups(rows, chunk):
    """Choose disjoint groups that save the most aligned prompt tokens."""
    for lanes, coarse_prefix in _prefill_groups(rows, chunk):
        if len(lanes) == 2:
            yield lanes, coarse_prefix
            continue

        overlap = {}
        for i, left in enumerate(lanes):
            for j in range(i + 1, len(lanes)):
                right = lanes[j]
                a, b = rows[left], rows[right]
                end = (min(len(a), len(b)) - 128) // 128 * 128
                shared = coarse_prefix
                for p in range(coarse_prefix, end, 128):
                    if a[p:p + 128] != b[p:p + 128]:
                        break
                    shared = p + 128
                overlap[i, j] = shared

        if all(shared == coarse_prefix for shared in overlap.values()):
            yield lanes, coarse_prefix
            continue

        full = (1 << len(lanes)) - 1
        prefix = {}
        for mask in range(1, full + 1):
            members = [i for i in range(len(lanes)) if mask & (1 << i)]
            if len(members) > 1:
                prefix[mask] = min(overlap[i, j] for i in members for j in members if i < j)

        @cache
        def best(remaining):
            if not remaining:
                return 0, ()
            first = remaining & -remaining
            score, chosen = best(remaining ^ first)
            other = remaining ^ first
            subset = other
            while subset:
                group = subset | first
                after, partition = best(remaining ^ group)
                gain = after + (group.bit_count() - 1) * prefix[group]
                if gain > score:
                    score, chosen = gain, (group, *partition)
                subset = (subset - 1) & other
            return score, chosen

        for mask in best(full)[1]:
            yield [lane for i, lane in enumerate(lanes) if mask & (1 << i)], prefix[mask]


def _prefix_cost_order(rows, chunk):
    """Prioritize queued prefill groups by prompt tokens that still need to be computed."""
    units, grouped = [], set()
    for lanes, prefix in _rolling_prefill_groups(rows, chunk):
        cost = sum(len(rows[lane]) for lane in lanes) - (len(lanes) - 1) * prefix
        units.append((cost / len(lanes), lanes[0], lanes))
        grouped.update(lanes)
    units.extend((len(row), lane, [lane]) for lane, row in enumerate(rows) if lane not in grouped)
    return [lane for _, _, lanes in sorted(units) for lane in lanes]


def _shortest_prefill_order(rows, chunk):
    """Minimize median predicted first-token work in a fixed batch."""
    arrival = tuple(range(len(rows)))
    if len(arrival) < 2:
        return arrival
    lengths = tuple(map(len, rows))
    shared = {lane: (lanes[0], prefix) for lanes, prefix in _prefill_groups(rows, chunk)
              for lane in lanes}

    def cost(order):
        ready_prefixes = set()
        elapsed = 0
        first_tokens = []
        for lane in order:
            group, prefix = shared.get(lane, (lane, 0))
            elapsed += lengths[lane] - (prefix if group in ready_prefixes else 0)
            ready_prefixes.add(group)
            first_tokens.append(elapsed)
        return median(first_tokens), sum(first_tokens)

    return min(permutations(arrival), key=cost)


def _open(path):
    lib = C.WinDLL(str(path))
    p, i, f, s = C.c_void_p, C.c_int, C.c_float, C.c_char_p
    signatures = {
        "q27_create": ([s, i, i, i, s], p),
        "q27_destroy": ([p], None),
        "q27_last_error": ([], s),
        "q27_reset": ([p], i),
        "q27_spec_begin": ([p, p, i, f, i, f, C.c_uint64, f, i, f, f, f, i, p, i, i, i, i], i),
        "q27_spec_step_lanes": ([p, p, i, p, p], i),
        "q27_spec_block": ([p], i),
        "q27_max_tokens": ([p], i),
        "q27_max_lanes": ([p], i),
        "q27_park_slots": ([p], i),
        "q27_seq_park": ([p, p], i),
        "q27_seq_fork_prefix": ([p, i], i),
        "q27_seq_swap": ([p, i], i),
        "q27_seq_unpark": ([p, i], i),
        "q27_seq_drop": ([p, i], i),
        "q27_prefill_shared_prefix": ([p, p, i, p], i),
        "q27_memory_report": ([p, p, i], i),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, result
    return lib


class GPUBatchDecoder:
    def __init__(self, checkpoint, artifact, prefill_chunk=PREFILL_CHUNK, *,
                 batch_size=BATCH_SIZE, queue_capacity=BATCH_SIZE, queue_policy="fifo"):
        validate_artifact(artifact)
        if type(prefill_chunk) is not int or prefill_chunk not in PREFILL_CHUNKS:
            raise ValueError("Native Qwen3.8 prefill chunk must be 512, 1536, 3072, or 3584")
        geometry = (batch_size, queue_capacity)
        if geometry not in ((BATCH_SIZE, BATCH_SIZE), (ROLLING_BATCH_SIZE, ROLLING_QUEUE_CAPACITY)):
            raise ValueError("Unsupported native Qwen3.8 batch and queue geometry")
        if batch_size == ROLLING_BATCH_SIZE and prefill_chunk != 3584:
            raise ValueError("The rolling Qwen3.8 profile requires a 3584-token prefill chunk")
        policies = {"fifo"}
        if batch_size == ROLLING_BATCH_SIZE:
            policies.add("prefix_cost")
        elif prefill_chunk in (WIDE_PREFILL_CHUNK, 3584):
            policies.add("shortest_prefill")
        if not isinstance(queue_policy, str) or queue_policy not in policies:
            raise ValueError("Unsupported native Qwen3.8 queue policy")
        self.batch_size, self.queue_capacity = geometry
        self.queue_policy = queue_policy
        self.prefix_slots = ROLLING_PREFIX_SLOTS if batch_size == ROLLING_BATCH_SIZE else 0
        self.prefill_chunk = prefill_chunk
        self.handle = None
        library = Path(artifact["library"])
        draft = Path(artifact["draftCheckpoint"])
        vocabulary = Path(artifact["draftVocabulary"])
        with library.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != artifact["sha256"]:
                raise ValueError("Native Qwen3.8 batch library SHA256 differs")
        if not (draft / "config.json").is_file() or not vocabulary.is_file():
            raise ValueError("Native Qwen3.8 draft artifacts are incomplete")
        settings = {
            "MAX_SEQS": str(self.batch_size + self.prefix_slots), "MAX_TOKENS_FIT": "0",
            "KV_POOL_TOKENS": str(self.batch_size * CONTEXT),
            "STATE_HOST_CACHE": "0", "VISION": "off", "Q27_DRAFT_QUANT": "fp4",
            "Q27_LM_HEAD_A4X2": "0", "Q27_DRAFT_VOCAB": str(vocabulary),
        }
        if self.prefix_slots:
            settings.update(Q27_BATCH_FIXED_WIDTH_TREE="4", Q27_BATCH_TAIL_TREE_ROWS="16",
                            Q27_SKINNY_SHARE_ACT32="1", Q27_SKINNY_COMPACT_ACT48="1",
                            Q27_SKINNY_DOUBLE_BUFFER_M64="1")
        for key, value in settings.items():
            if os.environ.get(key) not in (None, value):
                raise ValueError(f"Conflicting native Qwen3.8 batch setting {key}")
        os.environ.update(settings)
        self.lib = _open(library)
        self._packed_min_prompt = 0
        packed_mode = os.environ.get("Q27_GPU_BATCH_PACKED_PREFILL")
        self._packed_width = {"pairs": 2, "pairs_stream": 2, "three_stream": 3, "shortest_three_stream": 3}.get(
            packed_mode, BATCH_SIZE)
        self._packed_shortest_three = packed_mode == "shortest_three_stream"
        self._packed_stream = False
        self._packed_callback_active = False
        if packed_mode in ("1", "pairs", "stream", "pairs_stream", "three_stream", "shortest_three_stream"):
            packed_begin = getattr(self.lib, "q27_packed_spec_start", None)
            packed_minimum = getattr(self.lib, "q27_packed_spec_min_prompt", None)
            if packed_begin is not None and packed_minimum is not None:
                packed_begin.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                         C.c_void_p, C.c_void_p]
                packed_begin.restype = C.c_int
                packed_minimum.argtypes, packed_minimum.restype = [], C.c_int
                self._packed_min_prompt = packed_minimum()
                stream = getattr(self.lib, "q27_packed_spec_start_stream", None)
                if packed_mode in ("stream", "pairs_stream", "three_stream", "shortest_three_stream") and stream is not None:
                    stream.argtypes = [*packed_begin.argtypes, PackedFirstCallback, C.c_void_p]
                    stream.restype = C.c_int
                    self._packed_stream = True
        self._pack_short_shared_subset = False
        if self._packed_stream and os.environ.get("Q27_PACK_SHORT_SHARED_SUBSET") == "1":
            suffix = getattr(self.lib, "q27_packed_suffix_begin_stream", None)
            if suffix is not None:
                suffix.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int,
                                   C.c_void_p, C.c_void_p, PackedFirstCallback, C.c_void_p]
                suffix.restype = C.c_int
                self._pack_short_shared_subset = True
        self._defer_packed_shared_draft = False
        if (self._packed_stream and os.environ.get("Q27_DEFER_PACKED_SHARED_DRAFT") == "1"
                and os.environ.get("Q27_PACKED_FIRST_HEAD_BATCH") == "1"):
            combined = getattr(self.lib, "q27_shared_prefill_packed_suffix_stream", None)
            if combined is not None:
                combined.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p,
                                     C.c_int, C.c_int, C.c_void_p, C.c_void_p, PackedFirstCallback, C.c_void_p]
                combined.restype = C.c_int
                self._defer_packed_shared_draft = True
        self.handle = self.lib.q27_create(str(checkpoint).encode(), CONTEXT, self.prefill_chunk, 0, str(draft).encode())
        if not self.handle:
            self._check(-1, "q27_create")
        try:
            geometry = tuple(getattr(self.lib, name)(self.handle) for name in (
                "q27_max_tokens", "q27_max_lanes", "q27_park_slots", "q27_spec_block"))
            if geometry != (CONTEXT, self.batch_size, self.batch_size + self.prefix_slots - 1, DRAFT_BLOCK):
                raise ValueError("Native Qwen3.8 batch loaded unexpected geometry")
            self._memory = self._read_memory()
            if any(pool["host"] and pool["bytes"] for pool in self._memory["pools"]):
                raise ValueError("Native Qwen3.8 model pools must be GPU-resident")
        except BaseException:
            self.close()
            raise

    def _check(self, status, operation):
        if status:
            message = self.lib.q27_last_error() or b"unknown native error"
            raise RuntimeError(f"{operation}: {message.decode(errors='replace')}")

    def _call(self, name, *args):
        self._check(getattr(self.lib, name)(self.handle, *args), name)

    def _read_memory(self):
        buffer = C.create_string_buffer(1 << 20)
        count = self.lib.q27_memory_report(self.handle, buffer, len(buffer))
        if count < 0:
            self._check(count, "q27_memory_report")
        if count >= len(buffer):
            raise RuntimeError("Native Qwen3.8 memory report exceeded its buffer")
        pools = []
        for line in buffer.value.decode().splitlines():
            fields = line.split("\t")
            if fields[0] == "pool":
                _, name, host, size = fields
                pools.append({"name": name, "host": host == "1", "bytes": int(size)})
        if not pools:
            raise RuntimeError("Native Qwen3.8 memory report contains no model pools")
        return {"pools": pools, "gpu_only": True}

    def memory_info(self):
        if self.handle is None:
            raise RuntimeError("Native Qwen3.8 batch decoder is closed")
        return {"pools": [dict(pool) for pool in self._memory["pools"]], "gpu_only": True}

    def _park(self, parked):
        area = C.c_int()
        self._call("q27_seq_park", C.byref(area))
        parked.append(area.value)
        return area.value

    def _begin(self, ids, limit):
        source = (C.c_int32 * len(ids))(*ids)
        first = C.c_int32()
        # Handle EOS in one place so callbacks and the returned token stream
        # use the same stop policy.
        self._call("q27_spec_begin", source, len(source), 0., 0, 1., 0, .5, limit,
                   0., 0., 0., -1, C.byref(first), 0, -1, 0, 1)
        return first.value

    def _begin_packed(self, rows, limit, parked, publish_first=None, *, prefix=0, prefix_row=None):
        count = len(rows)
        lengths = (C.c_int32 * count)(*map(len, rows))
        source = (C.c_int32 * sum(lengths))(*(token for row in rows for token in row))
        tokens = (C.c_int32 * count)()
        areas = (C.c_int32 * count)()
        if publish_first is None:
            self._call("q27_packed_spec_start", source, lengths, count, limit, tokens, areas)
        else:
            failure = []

            @PackedFirstCallback
            def on_first(ids, size, _):
                self._packed_callback_active = True
                try:
                    if size != count or not ids:
                        raise RuntimeError("Native packed prefill returned an invalid first-token callback")
                    publish_first(ids[:size])
                except BaseException as error:
                    failure.append(error)
                    return -1
                finally:
                    self._packed_callback_active = False
                return 0

            try:
                if prefix_row is not None:
                    prefix_ids = (C.c_int32 * prefix)(*prefix_row[:prefix])
                    self._call("q27_shared_prefill_packed_suffix_stream", prefix_ids, prefix, source,
                               lengths, count, limit, tokens, areas, on_first, None)
                elif prefix:
                    self._call("q27_packed_suffix_begin_stream", source, lengths, count, limit, prefix,
                               tokens, areas, on_first, None)
                else:
                    self._call("q27_packed_spec_start_stream", source, lengths, count, limit, tokens, areas,
                               on_first, None)
            except RuntimeError:
                if failure:
                    raise failure[0] from None
                raise
        slots = list(areas)
        valid = {slot for slot in slots if 0 <= slot < self.batch_size - 1}
        existing = valid.intersection(parked)
        parked.extend(sorted(valid - existing))
        if existing or slots[-1] != -1 or len(valid) != count - 1 or slots.count(-1) != 1:
            raise RuntimeError("Native packed prefill returned invalid sequence slots")
        return tokens, slots

    def _step(self, areas):
        count = len(areas)
        lanes = (C.c_int32 * count)(*areas)
        outputs = (C.c_int32 * (count * NATIVE_OUTPUT_STRIDE))()
        lengths = (C.c_int32 * count)()
        self._call("q27_spec_step_lanes", lanes, count, outputs, lengths)
        if any(not 1 <= width <= DRAFT_BLOCK for width in lengths):
            raise RuntimeError("Native Qwen3.8 returned an invalid speculative block")
        return [outputs[i * NATIVE_OUTPUT_STRIDE:i * NATIVE_OUTPUT_STRIDE + width]
                for i, width in enumerate(lengths)]

    def _decode_queue(self, rows, limit, ended, first, publish, parked):
        index = 0
        running = None
        active = {}
        roots = {}
        groups = {}
        lookahead_end = 0
        rounds = reused = shared_prefix = 0

        while index < len(rows) or active:
            admit_until = min(index + self.batch_size - len(active), len(rows))
            while index < admit_until:
                if index == lookahead_end:
                    lookahead_end = min(index + self.queue_capacity, len(rows))
                    groups = {}
                    for lanes, prefix in _rolling_prefill_groups(rows[index:lookahead_end], self.prefill_chunk):
                        start, last = index + lanes[0], index + lanes[-1]
                        groups.update((index + lane, (start, last, prefix)) for lane in lanes)
                        if len(lanes) == len(rows):
                            shared_prefix = prefix

                start, last, prefix = groups.get(index, (index, index, 0))
                if prefix and index == start and len(roots) >= self.prefix_slots:
                    prefix = 0
                if prefix and index != start and start not in roots:
                    prefix = 0

                if prefix and index == last:
                    area = roots.pop(start)
                    if running is None:
                        self._call("q27_seq_unpark", area)
                        parked.remove(area)
                    else:
                        self._call("q27_seq_swap", area)
                        active[running] = area
                else:
                    if running is None:
                        self._call("q27_reset")
                    else:
                        active[running] = self._park(parked)
                    if prefix and index == start:
                        self._prefill_prefix(rows[index], prefix)
                        roots[start] = self._park(parked)
                    if prefix:
                        self._call("q27_seq_fork_prefix", roots[start])

                if prefix and index != start:
                    reused += prefix
                token = self._begin(rows[index][prefix:], limit)
                first.append(time.perf_counter())
                publish(index, (token,), first[-1])
                running = index if ended[index] is None else None
                if running is not None:
                    active[running] = -1
                index += 1

            if not active:
                continue
            order = sorted(active, key=lambda lane: (active[lane] < 0, active[lane]))
            blocks = self._step([active[lane] for lane in order])
            stamp = time.perf_counter()
            rounds += 1
            for lane, block in zip(order, blocks, strict=True):
                publish(lane, block, stamp)
                if ended[lane] is None:
                    continue
                area = active.pop(lane)
                if area < 0:
                    running = None
                else:
                    self._call("q27_seq_drop", area)
                    parked.remove(area)
        return rounds, reused, shared_prefix

    def _prefill_prefix(self, row, prefix):
        ids = (C.c_int32 * prefix)(*row[:prefix])
        done = C.c_int()
        self._call("q27_prefill_shared_prefix", ids, prefix, C.byref(done))
        if done.value != prefix:
            raise RuntimeError("Native Qwen3.8 shared prefix was incomplete")

    def generate(self, rows, limit, stops=(), on_token=None, ignore_eos=False):
        if self._packed_callback_active:
            raise RuntimeError("Cannot generate within a native first-token callback")
        if self.handle is None:
            raise RuntimeError("Native Qwen3.8 batch decoder is closed")
        rows = [list(row) for row in rows]
        if not 1 <= len(rows) <= self.queue_capacity or type(limit) is not int or not 1 <= limit <= 1024:
            raise ValueError("Invalid native Qwen3.8 batch or output limit")
        if any(not row or len(row) + limit > CONTEXT or
               any(type(token) is not int or not 0 <= token < TOKEN_COUNT for token in row)
               for row in rows):
            raise ValueError("Native Qwen3.8 prompt exceeds its token or context profile")
        if type(ignore_eos) is not bool or on_token is not None and not callable(on_token):
            raise ValueError("Invalid native Qwen3.8 callback or EOS policy")
        start = time.perf_counter()
        arrival_indices = list(range(len(rows)))
        if self.queue_policy == "prefix_cost":
            arrival_indices = _prefix_cost_order(rows, self.prefill_chunk)
        elif self.queue_policy == "shortest_prefill":
            arrival_indices = _shortest_prefill_order(rows, self.prefill_chunk)
        if self.queue_policy != "fifo":
            rows = [rows[lane] for lane in arrival_indices]
        groups = tuple(_prefill_groups(rows, self.prefill_chunk)) if not self.prefix_slots else ()
        if (self._packed_shortest_three and self._packed_stream and len(rows) == BATCH_SIZE and
                self._packed_min_prompt > 0 and not self.prefix_slots and not any(prefix for _, prefix in groups)):
            order = sorted(range(len(rows)), key=lambda lane: len(rows[lane]))
            first_group = [rows[lane] for lane in order[:3]]
            if min(map(len, first_group)) >= self._packed_min_prompt and sum(map(len, first_group)) <= self.prefill_chunk:
                rows = [rows[lane] for lane in order]
                arrival_indices = [arrival_indices[lane] for lane in order]
        shared = {lane: (lanes[0], lanes[-1], prefix) for lanes, prefix in groups for lane in lanes}
        packed_groups = []
        if self._packed_min_prompt > 0 and not self.prefix_slots and not any(prefix for _, prefix in groups):
            for offset in range(0, len(rows), self._packed_width):
                group = rows[offset:offset + self._packed_width]
                if (len(group) >= 2 and min(map(len, group)) >= self._packed_min_prompt and
                        sum(map(len, group)) <= self.prefill_chunk):
                    packed_groups.append(group)
                else:
                    packed_groups.extend([row] for row in group)
        parked, areas = [], []
        outputs = [[] for _ in rows]
        sampled, end_tokens, ended, first = [0] * len(rows), [None] * len(rows), [None] * len(rows), []
        stopped = set() if ignore_eos else frozenset(stops)
        rounds = 0
        reused = sum((len(lanes) - 1) * prefix for lanes, prefix in groups)
        shared_prefix = groups[0][1] if len(groups) == 1 and len(groups[0][0]) == len(rows) else 0
        packed_shared_prefix = 0
        suffixes = []
        if (self._defer_packed_shared_draft and shared_prefix
                and self.prefill_chunk in (WIDE_PREFILL_CHUNK, 3584)
                and 2 <= len(rows) <= self._packed_width):
            page_tokens = 64  # The combined native ABI supports complete 64-token KV pages.
            candidate = common_chunk_prefix(rows, page_tokens, page_tokens)
            lengths = [len(row) - candidate for row in rows]
            if (shared_prefix <= candidate <= self.prefill_chunk and sum(lengths) <= self.prefill_chunk
                    and max(lengths) <= 2 * min(lengths)):
                packed_shared_prefix = candidate
                suffixes = [row[candidate:] for row in rows]
                reused += (len(rows) - 1) * (candidate - shared_prefix)
                shared_prefix = candidate

        short_subset = 0
        if (self._pack_short_shared_subset and not packed_shared_prefix and shared_prefix
                and 3 <= len(rows) <= self.batch_size):
            suffixes = [row[shared_prefix:] for row in rows]
            lengths = [len(suffix) for suffix in suffixes]
            for count in range(2, min(len(rows) - 1, self._packed_width) + 1):
                short = lengths[:count]
                if (min(short) >= self._packed_min_prompt and max(short) <= 2 * min(short)
                        and min(lengths[count:]) >= 3 * max(short) and sum(short) <= self.prefill_chunk):
                    short_subset = count

        def publish(lane, block, stamp):
            for token in block:
                if not 0 <= token < TOKEN_COUNT or sampled[lane] >= limit:
                    raise RuntimeError("Native Qwen3.8 returned an invalid token or ran over budget")
                sampled[lane] += 1
                if on_token is not None:
                    on_token(arrival_indices[lane], token, sampled[lane], len(rows[lane]))
                if token in stopped:
                    end_tokens[lane], ended[lane] = token, stamp
                    break
                outputs[lane].append(token)
                if sampled[lane] == limit:
                    ended[lane] = stamp

        def publish_shared_first(tokens):
            stamp = time.perf_counter()
            for lane, token in enumerate(tokens):
                first.append(stamp)
                publish(lane, (token,), stamp)

        try:
            self._call("q27_reset")
            if self.prefix_slots:
                rounds, reused, shared_prefix = self._decode_queue(rows, limit, ended, first, publish, parked)
            else:
                if packed_shared_prefix:
                    _, slots = self._begin_packed(suffixes, limit, parked, publish_shared_first,
                                                  prefix=packed_shared_prefix, prefix_row=rows[0])
                    areas.extend(slots)
                elif short_subset:
                    self._prefill_prefix(rows[0], shared_prefix)
                    root = self._park(parked)
                    self._call("q27_seq_fork_prefix", root)

                    _, slots = self._begin_packed(suffixes[:short_subset], limit, parked, publish_shared_first,
                                                  prefix=shared_prefix)
                    areas.extend(slots[:-1])
                    for lane in range(short_subset, len(rows)):
                        if lane == len(rows) - 1:
                            self._call("q27_seq_swap", root)
                            areas.append(root)
                        else:
                            areas.append(self._park(parked))
                            self._call("q27_seq_fork_prefix", root)
                        token = self._begin(suffixes[lane], limit)
                        first.append(time.perf_counter())
                        publish(lane, (token,), first[-1])
                    areas.append(-1)
                elif any(len(group) > 1 for group in packed_groups):
                    offset = 0
                    for group in packed_groups:
                        if areas:
                            areas[-1] = self._park(parked)

                        def publish_first(tokens):
                            stamp = time.perf_counter()
                            for lane, token in enumerate(tokens, offset):
                                first.append(stamp)
                                publish(lane, (token,), stamp)

                        if len(group) == 1:
                            publish_first((self._begin(group[0], limit),))
                            areas.append(-1)
                        else:
                            early = publish_first if self._packed_stream else None
                            tokens, slots = self._begin_packed(group, limit, parked, early)
                            areas.extend(slots)
                            if early is None:
                                publish_first(tokens)
                        offset += len(group)
                else:
                    roots = {}
                    for lane, row in enumerate(rows):
                        first_lane, last_lane, prefix = shared.get(lane, (lane, lane, 0))
                        if prefix and lane == last_lane:
                            # The last request consumes the original prefix. The
                            # previously produced request takes over its parking slot.
                            root = roots.pop(first_lane)
                            self._call("q27_seq_swap", root)
                            areas.append(root)
                        else:
                            if lane:
                                areas.append(self._park(parked))
                            if prefix:
                                if lane == first_lane:
                                    self._prefill_prefix(row, prefix)
                                    roots[first_lane] = self._park(parked)
                                self._call("q27_seq_fork_prefix", roots[first_lane])
                        token = self._begin(row[prefix:], limit)
                        first.append(time.perf_counter())
                        publish(lane, (token,), first[-1])
                    areas.append(-1)
                active = [lane for lane, end in enumerate(ended) if end is None]
                while active:
                    blocks = self._step([areas[lane] for lane in active])
                    stamp = time.perf_counter()
                    rounds += 1
                    for lane, block in zip(active, blocks, strict=True):
                        publish(lane, block, stamp)
                    active = [lane for lane in active if ended[lane] is None]
        finally:
            try:
                for area in reversed(parked):
                    self._call("q27_seq_drop", area)
                self._call("q27_reset")
            except BaseException:
                self.close()
                raise
        slots = [0] * len(rows)
        for slot, arrival in enumerate(arrival_indices):
            slots[arrival] = slot
        return {
            "generated_token_ids": [outputs[slot] for slot in slots],
            "sampled_tokens_including_stop": [sampled[slot] for slot in slots],
            "stop_token_ids": [end_tokens[slot] for slot in slots],
            "finish_reasons": ["eos" if end_tokens[slot] is not None else "length" for slot in slots],
            "ttft_seconds_per_row": [first[slot] - start for slot in slots],
            "decode_seconds_per_row": [ended[slot] - first[slot] for slot in slots],
            "total_seconds": max(ended) - start,
            "decode_steps": rounds,
            "shared_prefix_tokens": shared_prefix,
            "reused_prefill_tokens": reused,
        }

    def close(self):
        if self._packed_callback_active:
            raise RuntimeError("Cannot close within a native first-token callback")
        if self.handle is not None:
            handle, self.handle = self.handle, None
            self.lib.q27_destroy(handle)


class _CheckpointTokenizer:
    def __init__(self, checkpoint):
        from tokenizers import Tokenizer
        self._tokenizer = Tokenizer.from_file(str(Path(checkpoint) / "tokenizer.json"))

    def encode(self, prompt):
        return self._tokenizer.encode(prompt, add_special_tokens=False).ids

    def decode(self, tokens):
        return self._tokenizer.decode(tokens, skip_special_tokens=False)

    def token_id(self, token):
        return self._tokenizer.token_to_id(token)

    def decode_stream(self):
        from tokenizers.decoders import DecodeStream
        decoder = DecodeStream(skip_special_tokens=False)
        return lambda token: decoder.step(self._tokenizer, token)


class GPUBatchModel:
    """Opt-in text serving on the Windows CPython host and the native B4 ABI."""

    def __init__(self, root, profile, name):
        # The embedded XLang host has failed native calls in this backend.
        # Assert the qualified process host before loading CUDA.
        if os.name != "nt" or sys.implementation.name != "cpython" or Path(sys.executable).stem.lower() not in (
                "python", "pythonw"):
            raise RuntimeError("The Qwen3.8 GPU batch profile requires the Windows CPython worker")
        if name != "Qwen3.8-27B":
            raise ValueError("Qwen3.8 GPU batch model identity mismatch")
        allowed = {"batch", "maxInputTokens", "maxOutputTokens", "prefillChunk", "decodeChunk",
                   "deviceId", "cudaGraph", "weightFormat", "gpuBatchEngine", "queueCapacity", "queuePolicy"}
        if set(profile) - allowed or profile.get("weightFormat", "modelopt_mixed") != "modelopt_mixed":
            raise ValueError("Unsupported Qwen3.8 GPU batch profile")
        batch_size = profile.get("batch")
        queue_capacity = profile.get("queueCapacity", BATCH_SIZE)
        queue_policy = profile.get("queuePolicy", "fifo")
        if type(batch_size) is not int or type(queue_capacity) is not int or (
                batch_size, queue_capacity) not in ((BATCH_SIZE, BATCH_SIZE),
                                                    (ROLLING_BATCH_SIZE, ROLLING_QUEUE_CAPACITY)):
            raise ValueError("Unsupported Qwen3.8 batch and queue geometry")
        geometry = {"decodeChunk": DRAFT_BLOCK, "deviceId": 0}
        prefill_chunk = profile.get("prefillChunk")
        if type(prefill_chunk) is not int or prefill_chunk not in PREFILL_CHUNKS:
            raise ValueError("Native Qwen3.8 prefill chunk must be 512, 1536, 3072, or 3584")
        if any(type(profile.get(key)) is not int or profile[key] != value for key, value in geometry.items()):
            raise ValueError("Qwen3.8 GPU batch profile requires explicit T8 geometry on device 0")
        self.max_input, self.max_output = profile.get("maxInputTokens"), profile.get("maxOutputTokens")
        if (type(self.max_input) is not int or type(self.max_output) is not int or
                self.max_input < 1 or not 1 <= self.max_output <= 1024 or
                self.max_input + self.max_output != CONTEXT or profile.get("cudaGraph") is not True):
            raise ValueError("Invalid Qwen3.8 GPU batch token or execution profile")
        artifact = profile.get("gpuBatchEngine")
        validate_artifact(artifact)

        from xModel.qwen38.vl_27b.model import validate_config
        validate_config(json.loads((Path(root) / "config.json").read_text(encoding="utf8")))
        self.tokenizer = _CheckpointTokenizer(root)
        self.stops = frozenset(self.tokenizer.token_id(token) for token in ("<|im_end|>", "<|endoftext|>"))
        if not self.stops or any(type(token) is not int or not 0 <= token < TOKEN_COUNT for token in self.stops):
            raise ValueError("Checkpoint stop tokens are unavailable")
        self.name, self.profile = name, dict(profile)
        self._lock, self._active = threading.RLock(), False
        self.max_batch_requests = queue_capacity
        self._decoder = GPUBatchDecoder(root, artifact, prefill_chunk,
                                        batch_size=batch_size, queue_capacity=queue_capacity, queue_policy=queue_policy)

    def infer(self, prompt, image, limit, on_token=None):
        result = self.infer_batch([prompt], [image], limit, on_token=on_token)
        result["text"] = result["texts"][0]
        return result

    def infer_batch(self, prompts, images, limit, on_token=None, ignore_eos=False):
        if type(limit) is not int or not 1 <= limit <= self.max_output:
            raise ValueError("Output limit exceeds loaded Qwen3.8 profile")
        if not 1 <= len(prompts) <= self.max_batch_requests or len(images) != len(prompts):
            raise ValueError("Request batch exceeds loaded Qwen3.8 profile")
        if any(images) or not all(isinstance(prompt, str) for prompt in prompts):
            raise ValueError("This Qwen3.8 batch profile accepts text only")
        with self._lock:
            if self._decoder is None or self._active:
                raise RuntimeError("Qwen3.8 batch decoder is closed or already active")
            start = time.perf_counter()
            ids = [self.tokenizer.encode(prompt) for prompt in prompts]
            if any(not row or len(row) > self.max_input for row in ids):
                raise ValueError("Chat input exceeds loaded Qwen3.8 token profile")
            input_seconds = time.perf_counter() - start
            self._active = True
            try:
                generated = self._decoder.generate(ids, limit, self.stops, on_token, ignore_eos)
            finally:
                self._active = False
            first = [input_seconds + seconds for seconds in generated["ttft_seconds_per_row"]]
            output = generated["generated_token_ids"]
            texts = [self.tokenizer.decode(row) for row in output]
            return {**generated,
                    "status": "ok", "model_id": self.name, "backend": "Garnet native Qwen3.8 GPU batch",
                    "batch": len(ids), "texts": texts, "generated_tokens": list(map(len, output)),
                    "prompt_token_ids": ids, "prompt_tokens": list(map(len, ids)),
                    "prompt_sha256": [hashlib.sha256(prompt.encode()).hexdigest() for prompt in prompts],
                    "input_seconds": input_seconds, "ttft_seconds": median(first), "ttft_seconds_per_row": first,
                    "prefill_seconds": median(first) - input_seconds,
                    "decode_seconds": median(generated["decode_seconds_per_row"]),
                    "total_seconds": time.perf_counter() - start, "profile": self.profile, "source": __file__,
                    "visual_tokens": 0, "visual_tokens_per_row": [0] * len(ids),
                    "cache_policy": {"prefix": False, "shared_prefill": generated["reused_prefill_tokens"] > 0,
                                     "image": False, "answer": False},
                    "arithmetic": {"weights": "mixed NVFP4/FP8", "head": "NVFP4 W4A4", "kv_cache": "BF16",
                                   "equivalent_to_transformers_full_bf16": False},
                    "speculative": {"enabled": True, "proposal_source": "DFlash2", "target_verification": True},
                    "decoder_profiles": {"physical_batch": self._decoder.batch_size, "prefill_chunk": self._decoder.prefill_chunk,
                                         "decode_chunk": DRAFT_BLOCK, "capacity": CONTEXT}}

    def close(self):
        with self._lock:
            if self._active:
                raise RuntimeError("Qwen3.8 batch decoder is active")
            if self._decoder is not None:
                self._decoder.close()
                self._decoder = None
