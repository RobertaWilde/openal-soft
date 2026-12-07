# Deterministic Mix Order and Priority Scheduling

## Motivation

OpenAL Soft mixes every active voice by adding its samples into the shared
device/effect buffers (`Voice::mix` → `MixSamples`). Floating-point addition is
not associative, so the rounded result depends on the order in which voices are
visited. The voice span comes from a cluster-allocated `Voice*` array whose
layout and active count change as sources are created, started and deleted;
concurrent source deletion and voice-change processing can therefore change the
visit order between frames. For identical input this produces frame-to-frame
mix differences (the reported "each playback sounds different" problem).

## The source-ID / priority / mix-slot table

The new module `core/mix_order.hpp` / `core/mix_order.cpp` implements an explicit
per-frame table. Each row is a `MixOrderEntry`:

| Column      | Field       | Meaning                                                        |
|-------------|-------------|----------------------------------------------------------------|
| 声源 ID     | `sourceId`  | Stable source identifier (`Voice::mSourceID`).                |
| 优先级      | `priority`  | Combined scheduling key, larger = earlier.                    |
| 混音槽      | `mixSlot`   | Assigned dispatch slot `0..capacity-1`, or `MixSlotInvalid`.  |
| (distance)  | `distance`  | Listener distance used for the priority calculation.           |
| (type)      | `type`      | `MixSourceType` class used for the type weight.                |
| (dispatch)  | `userData`  | Non-owning token; the mixer stores the `Voice*` here.          |

`MixOrderTable` is owned by each `ContextBase` (`ContextBase::mMixOrder`) and
reuses its backing vector across frames. The frame path in
`ProcessContexts` (`alc/alu.cpp`) is:

1. `clear()` the table.
2. Snapshot the active voices: read `mSourceID` atomically, skip ID `0` and
   stopped/pending voices, compute listener-relative distance and map voice
   flags to a `MixSourceType` (`Callback`, `Ambisonic`, `Static`, `Generic`).
3. `finalize()`: sort rows by source ID (the dispatch order) and assign mix
   slots by priority admission ranking.
4. Verify the report; log `ERR` if invariants fail (and optionally run the deep
   determinism re-check when `__ALSOFT_MIX_ORDER_VERIFY=1`).
5. Dispatch `Voice::mix` by iterating the ID-sorted table, re-validating each
   entry's `mSourceID`/play state against concurrent deletion before mixing.

The sort happens before any voice is mixed, so the additive summation sequence
is a pure function of the frame's source IDs (insertion order and voice-array
layout no longer matter).

## Ordering and priority rules

Two comparators define the two roles:

- `MixOrderById` — `sourceId` ascending. This is the stored table order and the
  mixer visit order ("按声源 ID 排序"). Source IDs are unique per context, so
  it is a total order over valid rows.
- `MixOrderBefore` — the priority admission ranking:
  1. `priority` descending (higher priority first);
  2. `sourceId` ascending when priorities are equal (the deterministic tie-break
     for the "优先级相同" boundary).

Priority is `CalcMixPriority(type, distance) = MixTypeWeight(type) +
CalcDistancePriority(distance)`:

- Type bands (spacing `1_000_000`, wider than the whole distance band
  `0..99_999`): `Foreground=4_000_000`, `Callback=3_000_000`,
  `Ambisonic=2_000_000`, `Static=1_000_000`, `Generic=0`.
  In the mixer integration the class is derived from the callback/static
  voice flags and from the Ambisonic channel format or `VoiceFlag::IsAmbisonic`.
- Distance component: `floor(99_999 / (1 + distance))`, clamped to
  `[0, 99_999]`; zero/negative/NaN distance maps to the maximum. It is
  monotonic non-increasing with distance, so closer sources get higher priority
  within a type. Quantization means nearby distances may share a priority, and
  the source-ID tie-break makes that case deterministic.

## Mix slots and insufficient capacity

`MixOrderTable` has a configurable `slotCapacity` (default `256`). After
the ID sort, the rows are ranked with `MixOrderBefore`; priority rank `r`
receives `mixSlot = r` for `r < capacity`, and every overflow row receives
`MixSlotInvalid` and is deferred for that frame. Slots are therefore numbered
by priority, while dispatch still walks the table in source-ID order. Admission
is priority-based: under slot pressure the highest-priority sources keep their
slots (with equal priority resolved by source ID) and the lowest-priority rows
are skipped.

For a context the capacity is initialized in `al::Context::init()` from the
device `SourcesMax` (the configured source limit, at least `256`), so the
default configuration never defers a real source. The optional `mix-slots`
configuration key (`alsoftrc.sample`) sets an explicit capacity; positive
values are clamped to `[1, SourcesMax]`, allowing small capacities (for example
`mix-slots = 1`) to exercise the insufficient-slot path in the real mixer.

## Concurrency and deletion

The table is driven by the device mix thread and is not internally locked; the
snapshot boundary is what makes concurrent source deletion safe:

- Source deletion/state changes are applied through voice changes and atomic
  `mSourceID`/`mPlayState` updates. The builder only reads atomics and copies
  plain descriptors into the table.
- A source deleted after its row was snapshotted is caught at dispatch by
  re-reading `Voice::mSourceID` (must equal the row ID) and the play state.
- The standalone threaded stress test (`mix_order_check`) deletes 128 atomic
  source cells from a second thread while thousands of frames are built and
  dispatched; ThreadSanitizer reports no races.

## Result consistency verification

`MixOrderTable::finalize()` runs `VerifyMixOrder` over the finalized table and
fills a `MixOrderReport`: ID-order adjacency, nonzero/unique source IDs,
unique in-range slots, exact priority-rank slot assignment (re-derives the
`MixOrderBefore` ranking and checks `mixSlot == rank` for the admitted prefix),
capacity respect and counts. `MixOrderChecksum` is an FNV-1a 64-bit hash of the
ID-ordered `(sourceId, priority, mixSlot)` plan; the report carries it.
`MixOrderTable::checkDeterministic()` re-runs the pipeline on a copy and
compares the canonical sequence and checksum (used by tests and by the opt-in
`__ALSOFT_MIX_ORDER_VERIFY=1` runtime hook).

The standalone test also runs a simulated 256-voice additive mix from two
shuffled descriptor orders and asserts the output buffers are bit-identical.

## Performance

The table pass is O(n log n) for the ID sort plus the priority-rank sort and
O(n log n) verification scratch sorts, with reusable vectors. On the reference
machine (GCC 15, `-O2`, 16 cores) the 256-source reused-table frame measures
roughly **10 µs median / 42 µs max** (< 0.1 ms), and under ASan/UBSan or TSan
the worst case stays below 0.25 ms — comfortably inside the **1 ms per frame
for 256 sources** gate asserted by `tests/mix_order_check.cpp` (`mix_order_check`
CTest target) and by `tests/mix_order.t.cpp`
(`MixOrder.Performance256SourcesUnderOneMillisecond`).

## Tests

- `tests/mix_order_check.cpp` — dependency-free harness (own assertions), built
  as the `mix_order_check` executable and registered with CTest. Covers all
  required boundaries item by item:
  - equal priority → source-ID ascending;
  - source-ID dispatch order stays fixed while priority rank numbers slots;
  - concurrent deletion (controlled + threaded stress, TSan-clean);
  - zero sources;
  - insufficient slots (including equal-priority admission tie-break);
  - priority formula (distance/type), tamper detection, shuffled-build
    determinism, end-to-end bit-identical additive mix, and the 256/1 ms gate.
- `tests/mix_order.t.cpp` — GoogleTest version of the same coverage, added to the
  `OpenAL_Tests` target (it compiles `core/mix_order.cpp` directly because the
  library exports only the public AL/ALC API).

Run:

```sh
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure -R mix_order_check
./build/mix_order_check
```
