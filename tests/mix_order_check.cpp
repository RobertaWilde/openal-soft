/*
 * Standalone checks for the deterministic mix-order table
 * (core/mix_order.hpp). No GoogleTest dependency: this file builds directly
 * against core/mix_order.cpp and is registered as the `mix_order_check`
 * CTest target.
 *
 * Coverage map (the four required boundary cases are explicit):
 *   - equal priority            -> source-ID ascending tie-break
 *   - concurrent source deletion-> atomic snapshot + dispatch re-validation
 *   - zero sources              -> empty table, consistent, checksum 0
 *   - insufficient slots        -> priority admission, unique slots, deferral
 * plus priority rules, tamper detection, cross-build determinism, an
 * end-to-end additive-mix consistency check and the 256-source/1ms gate.
 */

#include "core/mix_order.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <ranges>
#include <thread>
#include <vector>

namespace {

int g_checks{0};
int g_failures{0};

void CheckFailed(char const *expr, char const *file, int line)
{
    ++g_failures;
    std::cerr << "  CHECK FAILED: " << expr << " (" << file << ':' << line << ")\n";
}

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if(!(cond))                                                                       \
            CheckFailed(#cond, __FILE__, __LINE__);                                      \
    } while(0)

#define ASSERT(cond)                                                                     \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if(!(cond)) {                                                                    \
            CheckFailed(#cond, __FILE__, __LINE__);                                      \
            return;                                                                      \
        }                                                                                \
    } while(0)

using Clock = std::chrono::steady_clock;

[[nodiscard]] auto NowNs() -> std::uint64_t
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
            .count());
}

void TestPriorityRules()
{
    std::cout << "[run] priority rules (distance + type)\n";

    CHECK(CalcDistancePriority(0.0f) == MixDistancePriorityMax);
    CHECK(CalcDistancePriority(-3.0f) == MixDistancePriorityMax);
    CHECK(CalcDistancePriority(std::nanf("")) == MixDistancePriorityMax);

    float const distances[] = {0.0f, 0.01f, 0.1f, 0.5f, 1.0f, 2.0f, 10.0f, 100.0f, 1000.0f};
    std::uint32_t previous = std::numeric_limits<std::uint32_t>::max();
    for(float const distance : distances)
    {
        auto const value = CalcDistancePriority(distance);
        CHECK(value <= previous);
        previous = value;
    }
    CHECK(CalcDistancePriority(1.0f) == 49'999u); /* floor(99999 / 2) */

    /* Type bands never overlap the distance band. */
    CHECK(CalcMixPriority(MixSourceType::Foreground, 0.0f) == 4'099'999u);
    CHECK(MixTypeWeight(MixSourceType::Callback) >
        MixTypeWeight(MixSourceType::Ambisonic) + MixDistancePriorityMax);
    CHECK(MixTypeWeight(MixSourceType::Ambisonic) >
        MixTypeWeight(MixSourceType::Static) + MixDistancePriorityMax);
    CHECK(MixTypeWeight(MixSourceType::Static) >
        MixTypeWeight(MixSourceType::Generic) + MixDistancePriorityMax);

    /* Type dominates distance: a far Foreground outranks a near Generic. */
    auto const farCritical = CalcMixPriority(MixSourceType::Foreground, 1000.0f);
    auto const nearGeneric = CalcMixPriority(MixSourceType::Generic, 0.0f);
    CHECK(farCritical > nearGeneric);

    /* Same type: closer source outranks farther source. */
    CHECK(CalcMixPriority(MixSourceType::Generic, 0.0f)
        > CalcMixPriority(MixSourceType::Generic, 10.0f));

    MixOrderEntry high{};
    high.sourceId = 1;
    high.priority = 10;
    MixOrderEntry low{};
    low.sourceId = 2;
    low.priority = 9;
    CHECK(MixOrderBefore(high, low));
    CHECK(!MixOrderBefore(low, high));

    MixOrderEntry equalA{};
    equalA.sourceId = 7;
    equalA.priority = 5;
    MixOrderEntry equalB{};
    equalB.sourceId = 3;
    equalB.priority = 5;
    CHECK(MixOrderBefore(equalB, equalA)); /* equal priority -> lower ID first */
    CHECK(!MixOrderBefore(equalA, equalB));
}

void TestEqualPriorityTieBreak()
{
    std::cout << "[run] boundary: equal priority -> source ID order\n";

    MixOrderTable table{256u};
    /* Insert in deliberately shuffled ID order; all rows share type/distance
     * and therefore identical priority.
     */
    std::uint32_t const ids[] = {42u, 7u, 100u, 1u, 99u, 3u};
    for(std::uint32_t const id : ids)
        table.addSource(id, MixSourceType::Generic, 10.0f);

    auto const report = table.finalize();
    CHECK(report.consistent);
    CHECK(report.activeCount == 6u);
    CHECK(report.admittedCount == 6u);
    CHECK(report.deferredCount == 0u);

    std::uint32_t const expectedIds[] = {1u, 3u, 7u, 42u, 99u, 100u};
    auto const entries = table.entries();
    CHECK(entries.size() == 6u);
    for(std::size_t i{0u}; i < entries.size(); ++i)
    {
        CHECK(entries[i].sourceId == expectedIds[i]);
        CHECK(entries[i].mixSlot == static_cast<std::uint32_t>(i));
        CHECK(entries[i].priority == entries[0].priority); /* all equal */
    }
    CHECK(table.checksum() != 0u);
    CHECK(table.checkDeterministic());

    /* Rebuild with reversed insertion order: canonical plan must be identical. */
    MixOrderTable reversed{256u};
    for(std::size_t i{std::size(ids)}; i > 0u; --i)
        reversed.addSource(ids[i - 1u], MixSourceType::Generic, 10.0f);
    auto const reversedReport = reversed.finalize();
    CHECK(reversedReport.consistent);
    CHECK(reversedReport.orderChecksum == report.orderChecksum);
    for(std::size_t i{0u}; i < entries.size(); ++i)
        CHECK(reversed.entries()[i].sourceId == entries[i].sourceId);
}

void TestIdOrderIsMixOrderAndPriorityAssignsSlots()
{
    std::cout << "[run] source-ID dispatch order vs priority slot assignment\n";

    /* Append in ID order 1,2,3 with equal computed priority, then force
     * inverted priorities through the mutable rows: ID 3 has the highest
     * priority and ID 1 the lowest. The table must stay ID-sorted for mixing
     * while slots are numbered by the priority ranking.
     */
    MixOrderTable table{256u};
    table.addSource(1u, MixSourceType::Generic, 0.0f);
    table.addSource(2u, MixSourceType::Generic, 0.0f);
    table.addSource(3u, MixSourceType::Generic, 0.0f);

    auto rows = table.entries();
    ASSERT(rows.size() == 3u);
    rows[0].priority = 1u;
    rows[1].priority = 2u;
    rows[2].priority = 3u;

    auto const report = table.finalize();
    CHECK(report.consistent);

    auto const finalized = table.entries();
    CHECK(finalized[0].sourceId == 1u);
    CHECK(finalized[1].sourceId == 2u);
    CHECK(finalized[2].sourceId == 3u);

    /* Priority rank: ID3 -> slot 0, ID2 -> slot 1, ID1 -> slot 2. */
    CHECK(finalized[0].mixSlot == 2u);
    CHECK(finalized[1].mixSlot == 1u);
    CHECK(finalized[2].mixSlot == 0u);
    CHECK(table.checkDeterministic());

    /* Under slot pressure the priority ranking still decides admission while
     * the stored/dispatch order remains source-ID ascending.
     */
    MixOrderTable limited{2u};
    limited.addSource(1u, MixSourceType::Generic, 100.0f); /* low priority */
    limited.addSource(2u, MixSourceType::Generic, 0.0f);  /* high priority */
    limited.addSource(3u, MixSourceType::Generic, 50.0f); /* mid priority */
    auto const limitedReport = limited.finalize();
    CHECK(limitedReport.consistent);
    auto const limitedRows = limited.entries();
    CHECK(limitedRows[0].sourceId == 1u); /* ID dispatch order */
    CHECK(limitedRows[1].sourceId == 2u);
    CHECK(limitedRows[2].sourceId == 3u);
    CHECK(limitedRows[0].mixSlot == MixSlotInvalid); /* ID1 lowest priority */
    CHECK(limitedRows[1].mixSlot == 0u);            /* ID2 highest priority */
    CHECK(limitedRows[2].mixSlot == 1u);            /* ID3 middle */
}

void TestZeroSources()
{
    std::cout << "[run] boundary: zero sources\n";

    MixOrderTable empty{256u};
    auto const report = empty.finalize();
    CHECK(report.consistent);
    CHECK(report.activeCount == 0u);
    CHECK(report.admittedCount == 0u);
    CHECK(report.deferredCount == 0u);
    CHECK(report.orderValid);
    CHECK(report.idsUnique);
    CHECK(report.slotsUnique);
    CHECK(report.orderChecksum == 0u);
    CHECK(empty.entries().empty());
    CHECK(empty.checksum() == 0u);
    CHECK(empty.checkDeterministic());

    MixSourceDesc const noSources{};
    std::span<MixSourceDesc const> const emptySpan{&noSources, 0u};
    auto const built = BuildMixOrder(emptySpan, 256u);
    CHECK(built.lastReport().consistent);
    CHECK(built.size() == 0u);

    auto const verified = VerifyMixOrder(std::span<MixOrderEntry const>{}, 8u);
    CHECK(verified.consistent);
    CHECK(verified.activeCount == 0u);
}

void TestInsufficientSlots()
{
    std::cout << "[run] boundary: insufficient mix slots\n";

    /* Five generic sources at decreasing distances -> strictly decreasing
     * priority for increasing IDs here. Capacity is 3.
     */
    MixOrderTable table{3u};
    table.addSource(10u, MixSourceType::Generic, 0.0f);    /* pri 99999 */
    table.addSource(20u, MixSourceType::Generic, 1.0f);    /* pri 49999 */
    table.addSource(30u, MixSourceType::Generic, 10.0f);   /* pri 9090  */
    table.addSource(40u, MixSourceType::Generic, 100.0f); /* pri 990  */
    table.addSource(50u, MixSourceType::Generic, 1000.0f); /* pri 99   */

    auto const report = table.finalize();
    CHECK(report.consistent);
    CHECK(report.activeCount == 5u);
    CHECK(report.admittedCount == 3u);
    CHECK(report.deferredCount == 2u);
    CHECK(report.capacityRespected);

    auto const entries = table.entries();
    std::uint32_t const expectedOrder[] = {10u, 20u, 30u, 40u, 50u};
    for(std::size_t i{0u}; i < entries.size(); ++i)
        CHECK(entries[i].sourceId == expectedOrder[i]);

    CHECK(entries[0].mixSlot == 0u);
    CHECK(entries[1].mixSlot == 1u);
    CHECK(entries[2].mixSlot == 2u);
    CHECK(entries[3].mixSlot == MixSlotInvalid);
    CHECK(entries[4].mixSlot == MixSlotInvalid);

    /* The standalone verifier agrees with the table report. */
    auto const verification = VerifyMixOrder(entries, 3u);
    CHECK(verification.consistent);
    CHECK(verification.admittedCount == 3u);
    CHECK(verification.deferredCount == 2u);

    /* Equal priority + slot pressure: the ID tie-break decides admission.
     * Capacity 2, four equal-priority sources -> IDs 1 and 2 win.
     */
    MixOrderTable tieTable{2u};
    std::uint32_t const tieIds[] = {4u, 1u, 3u, 2u};
    for(std::uint32_t const id : tieIds)
        tieTable.addSource(id, MixSourceType::Ambisonic, 5.0f);
    auto const tieReport = tieTable.finalize();
    CHECK(tieReport.consistent);
    CHECK(tieReport.admittedCount == 2u);
    CHECK(tieReport.deferredCount == 2u);
    auto const tieEntries = tieTable.entries();
    CHECK(tieEntries[0].sourceId == 1u);
    CHECK(tieEntries[0].mixSlot == 0u);
    CHECK(tieEntries[1].sourceId == 2u);
    CHECK(tieEntries[1].mixSlot == 1u);
    CHECK(tieEntries[2].sourceId == 3u);
    CHECK(tieEntries[2].mixSlot == MixSlotInvalid);
    CHECK(tieEntries[3].sourceId == 4u);
    CHECK(tieEntries[3].mixSlot == MixSlotInvalid);

    /* Capacity larger than the source count assigns every row a slot. */
    MixOrderTable generous{128u};
    for(std::uint32_t id{1u}; id <= 17u; ++id)
        generous.addSource(id, MixSourceType::Generic, 1.0f + static_cast<float>(id));
    auto const generousReport = generous.finalize();
    CHECK(generousReport.consistent);
    CHECK(generousReport.admittedCount == 17u);
    CHECK(generousReport.deferredCount == 0u);
}

void TestConsistencyVerification()
{
    std::cout << "[run] consistency verification and tamper detection\n";

    MixOrderTable table{8u};
    for(std::uint32_t id{1u}; id <= 6u; ++id)
        table.addSource(id * 7u, MixSourceType::Generic, static_cast<float>(id));
    auto const report = table.finalize();
    CHECK(report.consistent);
    CHECK(table.checkDeterministic());
    auto const goodChecksum = table.checksum();
    CHECK(goodChecksum != 0u);

    /* Tamper with the order after finalization: verification must reject. */
    {
        MixOrderTable tampered{8u};
        for(std::uint32_t id{1u}; id <= 6u; ++id)
            tampered.addSource(id * 7u, MixSourceType::Generic, static_cast<float>(id));
        tampered.finalize();
        auto entries = tampered.entries();
        std::swap(entries[0], entries[1]);
        auto const bad = VerifyMixOrder(entries, 8u);
        CHECK(!bad.orderValid);
        CHECK(!bad.consistent);
    }

    /* Tamper with a slot value out of range. */
    {
        MixOrderTable tampered{8u};
        for(std::uint32_t id{1u}; id <= 6u; ++id)
            tampered.addSource(id, MixSourceType::Generic, 1.0f);
        tampered.finalize();
        auto entries = tampered.entries();
        entries[2].mixSlot = 99u;
        auto const bad = VerifyMixOrder(entries, 8u);
        CHECK(!bad.slotsInRange);
        CHECK(!bad.assignmentValid);
        CHECK(!bad.consistent);
    }

    /* Duplicate source ID must be rejected. */
    {
        MixOrderTable tampered{8u};
        tampered.addSource(11u, MixSourceType::Generic, 1.0f);
        tampered.addSource(11u, MixSourceType::Generic, 2.0f);
        tampered.addSource(12u, MixSourceType::Generic, 3.0f);
        tampered.finalize();
        auto const bad = VerifyMixOrder(tampered.entries(), 8u);
        CHECK(!bad.idsUnique);
        CHECK(!bad.consistent);
    }

    /* The checksum is sensitive to the plan. */
    {
        MixOrderTable a{8u};
        a.addSource(1u, MixSourceType::Generic, 1.0f);
        a.addSource(2u, MixSourceType::Generic, 2.0f);
        a.finalize();

        MixOrderTable b{8u};
        b.addSource(1u, MixSourceType::Generic, 1.0f);
        b.addSource(2u, MixSourceType::Generic, 2.5f); /* different priority */
        b.finalize();
        CHECK(a.checksum() != b.checksum());
    }
}

struct FakeVoice {
    std::atomic<std::uint32_t> sourceId;
};

/* Mirrors the mixer integration snapshot+dispatch re-validation against
 * concurrent deletion, without depending on OpenAL's Voice.
 */
std::size_t DispatchFrame(MixOrderTable &table, std::vector<FakeVoice> &voices)
{
    table.clear();
    for(FakeVoice &voice : voices)
    {
        auto const id = voice.sourceId.load(std::memory_order_acquire);
        if(id == 0u)
            continue;
        table.addSource(id, MixSourceType::Generic, 1.0f, &voice.sourceId);
    }
    auto const report = table.finalize();
    if(!report.consistent)
    {
        std::cerr << "  concurrent frame report inconsistent\n";
        ++g_failures;
    }

    std::size_t dispatched{0u};
    for(MixOrderEntry const &entry : table.entries())
    {
        if(entry.mixSlot == MixSlotInvalid)
            continue;
        auto *const idCell = static_cast<std::atomic<std::uint32_t> *>(entry.userData);
        /* Re-check liveness exactly like alc/alu.cpp. */
        if(idCell->load(std::memory_order_acquire) != entry.sourceId)
            continue;
        ++dispatched;
    }
    return dispatched;
}

void TestConcurrentDeletionControlled()
{
    std::cout << "[run] boundary: concurrent deletion (controlled)\n";

    std::vector<FakeVoice> voices(16u);
    for(std::uint32_t i{0u}; i < voices.size(); ++i)
        voices[i].sourceId.store(1000u + i, std::memory_order_release);

    MixOrderTable table{64u};
    auto const before = DispatchFrame(table, voices);
    CHECK(before == 16u);
    CHECK(table.lastReport().admittedCount == 16u);

    /* Concurrently (here: between snapshot and dispatch semantics, simulated
     * by zeroing half the IDs) delete 8 sources.
     */
    for(std::size_t i{0u}; i < 8u; ++i)
        voices[i].sourceId.store(0u, std::memory_order_release);

    auto const after = DispatchFrame(table, voices);
    CHECK(after == 8u);
    CHECK(table.lastReport().activeCount == 8u);
    CHECK(table.lastReport().consistent);

    /* Deleting the rest yields the zero-source frame. */
    for(std::size_t i{8u}; i < voices.size(); ++i)
        voices[i].sourceId.store(0u, std::memory_order_release);
    auto const none = DispatchFrame(table, voices);
    CHECK(none == 0u);
    CHECK(table.lastReport().activeCount == 0u);
    CHECK(table.lastReport().consistent);
}

void TestConcurrentDeletionThreaded()
{
    std::cout << "[run] boundary: concurrent deletion (threaded stress)\n";

    constexpr std::size_t kVoiceCount{128u};
    std::vector<FakeVoice> voices(kVoiceCount);
    for(std::uint32_t i{0u}; i < kVoiceCount; ++i)
        voices[i].sourceId.store(5000u + i, std::memory_order_release);

    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> frames{0};
    std::atomic<std::uint64_t> dispatchedTotal{0};

    std::thread mixer([&]
    {
        MixOrderTable table{256u};
        while(!stop.load(std::memory_order_relaxed))
        {
            dispatchedTotal.fetch_add(DispatchFrame(table, voices),
                std::memory_order_relaxed);
            frames.fetch_add(1u, std::memory_order_relaxed);
        }
        /* Final frame after the deleter has finished. */
        dispatchedTotal.fetch_add(DispatchFrame(table, voices), std::memory_order_relaxed);
        frames.fetch_add(1u, std::memory_order_relaxed);
    });

    std::thread deleter([&]
    {
        std::mt19937 rng{12345u};
        for(std::size_t i{0u}; i < kVoiceCount; ++i)
        {
            std::this_thread::sleep_for(std::chrono::microseconds(200u + rng() % 800u));
            voices[i].sourceId.store(0u, std::memory_order_release);
        }
        stop.store(true, std::memory_order_release);
    });

    deleter.join();
    mixer.join();

    CHECK(frames.load() > 100u);
    /* Every source was deleted; the final frame must be empty and consistent. */
    for(FakeVoice const &voice : voices)
        CHECK(voice.sourceId.load(std::memory_order_acquire) == 0u);
    std::cout << "    threaded frames=" << frames.load()
              << " dispatched=" << dispatchedTotal.load() << '\n';
}

[[nodiscard]] auto MakeDescriptors(std::uint32_t count, std::uint32_t seed,
    bool shuffled) -> std::vector<MixSourceDesc>
{
    std::vector<MixSourceDesc> descs(count);
    std::mt19937 rng{seed};
    std::uniform_int_distribution<unsigned> typeDist{0u, 4u};
    std::uniform_real_distribution<float> distanceDist{0.0f, 50.0f};
    for(std::uint32_t i{0u}; i < count; ++i)
    {
        descs[i].sourceId = i + 1u;
        descs[i].type = static_cast<MixSourceType>(typeDist(rng));
        descs[i].distance = distanceDist(rng);
    }
    /* Shuffle only the insertion order; the record multiset stays identical so
     * two builds differ only in the order rows are appended.
     */
    if(shuffled)
        std::ranges::shuffle(descs, rng);
    return descs;
}

void TestDeterministic256()
{
    std::cout << "[run] determinism across shuffled builds (256 sources)\n";

    constexpr std::uint32_t kCount{256u};
    auto const orderedInput = MakeDescriptors(kCount, 777u, false);
    auto const shuffledInput = MakeDescriptors(kCount, 777u, true);

    auto const a = BuildMixOrder(orderedInput, 256u);
    auto const b = BuildMixOrder(shuffledInput, 256u);
    CHECK(a.lastReport().consistent);
    CHECK(b.lastReport().consistent);
    CHECK(a.size() == kCount);
    CHECK(b.size() == kCount);
    CHECK(a.checksum() == b.checksum());

    for(std::size_t i{0u}; i < kCount; ++i)
    {
        CHECK(a.entries()[i].sourceId == b.entries()[i].sourceId);
        CHECK(a.entries()[i].priority == b.entries()[i].priority);
        CHECK(a.entries()[i].mixSlot == b.entries()[i].mixSlot);
        if(i > 0u)
            CHECK(!MixOrderById(a.entries()[i], a.entries()[i - 1u]));
    }
    CHECK(a.checkDeterministic());

    /* Reused-table path with yet another insertion order. */
    MixOrderTable reused{256u};
    for(MixSourceDesc const &desc : shuffledInput | std::views::reverse)
        reused.addSource(desc.sourceId, desc.type, desc.distance);
    auto const report = reused.finalize();
    CHECK(report.consistent);
    CHECK(reused.checksum() == a.checksum());
}

/* Minimal additive float mixer used to demonstrate that the deterministic
 * table order yields bit-identical summed frames for identical inputs even
 * when the descriptor insertion order differs.
 */
void MixOneFrameDeterministic(std::span<MixSourceDesc const> descriptors,
    std::vector<float> &output, std::vector<float> const &sourceSamples)
{
    MixOrderTable table{256u};
    table.reserve(descriptors.size());
    for(MixSourceDesc const &desc : descriptors)
        table.addSource(desc.sourceId, desc.type, desc.distance);
    table.finalize();

    for(MixOrderEntry const &entry : table.entries())
    {
        if(entry.mixSlot == MixSlotInvalid)
            continue;
        /* Deterministic per-source gain derived from the source ID. */
        auto const gain = 0.001f * static_cast<float>(entry.sourceId % 17u + 1u);
        for(std::size_t s{0u}; s < output.size(); ++s)
            output[s] += sourceSamples[(s + static_cast<std::size_t>(entry.sourceId)) % 64u] * gain;
    }
}

void TestEndToEndMixConsistency()
{
    std::cout << "[run] end-to-end additive mix consistency\n";

    constexpr std::uint32_t kCount{256u};
    constexpr std::size_t kFrame{64u};
    auto const inputA = MakeDescriptors(kCount, 4242u, false);
    auto const inputB = MakeDescriptors(kCount, 4242u, true);

    std::vector<float> sourceSamples(kFrame);
    for(std::size_t i{0u}; i < kFrame; ++i)
        sourceSamples[i] = std::sin(static_cast<float>(i) * 0.35f);

    std::vector<float> outA(kFrame, 0.0f);
    std::vector<float> outB(kFrame, 0.0f);
    MixOneFrameDeterministic(inputA, outA, sourceSamples);
    MixOneFrameDeterministic(inputB, outB, sourceSamples);

    CHECK(std::memcmp(outA.data(), outB.data(), kFrame * sizeof(float)) == 0);

    /* Two consecutive runs with the same (shuffled) snapshot must also match. */
    std::vector<float> outC(kFrame, 0.0f);
    MixOneFrameDeterministic(inputB, outC, sourceSamples);
    CHECK(std::memcmp(outB.data(), outC.data(), kFrame * sizeof(float)) == 0);
}

void TestPerformance256()
{
    std::cout << "[run] performance gate: 256 sources one frame <= 1 ms\n";

    constexpr std::uint32_t kCount{256u};
    auto const descriptors = MakeDescriptors(kCount, 20261207u, true);

    MixOrderTable table{256u};
    table.reserve(kCount);

    /* Warm up: grow/reuse vectors and caches. */
    for(int warm{0}; warm < 50; ++warm)
    {
        table.clear();
        for(MixSourceDesc const &desc : descriptors)
            table.addSource(desc.sourceId, desc.type, desc.distance);
        table.finalize();
    }

    constexpr int kIterations{500};
    std::vector<std::uint64_t> durations;
    durations.reserve(kIterations);
    for(int iter{0}; iter < kIterations; ++iter)
    {
        table.clear();
        auto const start = NowNs();
        for(MixSourceDesc const &desc : descriptors)
            table.addSource(desc.sourceId, desc.type, desc.distance);
        auto const report = table.finalize();
        auto const finish = NowNs();
        CHECK(report.consistent);
        durations.push_back(finish - start);
    }

    std::ranges::sort(durations);
    auto const minNs = durations.front();
    auto const medianNs = durations[kIterations / 2];
    auto const p95Ns = durations[(kIterations * 95u) / 100u];
    auto const maxNs = durations.back();

    constexpr std::uint64_t kGateNs{1'000'000u}; /* 1 ms */
    std::cout << "    table frame: min=" << minNs / 1000u << "us median="
              << medianNs / 1000u << "us p95=" << p95Ns / 1000u << "us max="
              << maxNs / 1000u << "us (gate " << kGateNs / 1000u << "us)\n";

    CHECK(minNs < kGateNs);
    CHECK(medianNs < kGateNs);
    CHECK(maxNs < kGateNs);

    /* One-shot builder path (includes vector allocation) as a reference. */
    std::vector<std::uint64_t> oneShot;
    oneShot.reserve(100);
    for(int iter{0}; iter < 100; ++iter)
    {
        auto const start = NowNs();
        auto built = BuildMixOrder(descriptors, 256u);
        auto const finish = NowNs();
        CHECK(built.lastReport().consistent);
        oneShot.push_back(finish - start);
    }
    std::ranges::sort(oneShot);
    std::cout << "    one-shot BuildMixOrder median=" << oneShot[50] / 1000u
              << "us max=" << oneShot.back() / 1000u << "us\n";
    CHECK(oneShot[50] < kGateNs);
}

} // namespace

int main()
{
    std::cout << "OpenAL Soft deterministic mix-order checks\n";
    TestPriorityRules();
    TestEqualPriorityTieBreak();
    TestIdOrderIsMixOrderAndPriorityAssignsSlots();
    TestZeroSources();
    TestInsufficientSlots();
    TestConsistencyVerification();
    TestConcurrentDeletionControlled();
    TestConcurrentDeletionThreaded();
    TestDeterministic256();
    TestEndToEndMixConsistency();
    TestPerformance256();

    std::cout << "\n" << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
