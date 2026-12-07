#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <ranges>
#include <thread>
#include <vector>

#include "core/mix_order.hpp"

namespace {

using Clock = std::chrono::steady_clock;

auto MakeDescriptors(std::uint32_t count, std::uint32_t seed, bool shuffled)
    -> std::vector<MixSourceDesc>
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
    if(shuffled)
        std::ranges::shuffle(descs, rng);
    return descs;
}

} // namespace

TEST(MixOrder, PriorityUsesTypeAndDistance)
{
    EXPECT_EQ(CalcDistancePriority(0.0f), MixDistancePriorityMax);
    EXPECT_TRUE(CalcMixPriority(MixSourceType::Foreground, 1000.0f)
        > CalcMixPriority(MixSourceType::Generic, 0.0f));
    EXPECT_TRUE(CalcMixPriority(MixSourceType::Generic, 0.0f)
        > CalcMixPriority(MixSourceType::Generic, 10.0f));
    EXPECT_TRUE(MixTypeWeight(MixSourceType::Callback)
        > MixTypeWeight(MixSourceType::Ambisonic) + MixDistancePriorityMax);
}

TEST(MixOrder, EqualPriorityTieBreaksBySourceId)
{
    MixOrderTable table{256u};
    for(std::uint32_t const id : {42u, 7u, 100u, 1u, 99u, 3u})
        table.addSource(id, MixSourceType::Generic, 10.0f);

    auto report = table.finalize();
    EXPECT_TRUE(report.consistent);

    std::uint32_t const expected[] = {1u, 3u, 7u, 42u, 99u, 100u};
    auto entries = table.entries();
    ASSERT_EQ(entries.size(), 6u);
    for(std::size_t i{0u}; i < entries.size(); ++i)
    {
        EXPECT_EQ(entries[i].sourceId, expected[i]);
        EXPECT_EQ(entries[i].mixSlot, static_cast<std::uint32_t>(i));
    }
}

TEST(MixOrder, SourceIdOrderDrivesDispatchPriorityDrivesSlots)
{
    MixOrderTable table{256u};
    table.addSource(1u, MixSourceType::Generic, 0.0f);
    table.addSource(2u, MixSourceType::Generic, 0.0f);
    table.addSource(3u, MixSourceType::Generic, 0.0f);
    auto rows = table.entries();
    ASSERT_EQ(rows.size(), 3u);
    rows[0].priority = 1u;
    rows[1].priority = 2u;
    rows[2].priority = 3u;

    auto report = table.finalize();
    EXPECT_TRUE(report.consistent);
    auto finalized = table.entries();
    EXPECT_EQ(finalized[0].sourceId, 1u);
    EXPECT_EQ(finalized[1].sourceId, 2u);
    EXPECT_EQ(finalized[2].sourceId, 3u);
    /* Priority ranking: ID3 -> slot 0, ID2 -> slot 1, ID1 -> slot 2. */
    EXPECT_EQ(finalized[0].mixSlot, 2u);
    EXPECT_EQ(finalized[1].mixSlot, 1u);
    EXPECT_EQ(finalized[2].mixSlot, 0u);
    EXPECT_TRUE(table.checkDeterministic());

    MixOrderTable limited{2u};
    limited.addSource(1u, MixSourceType::Generic, 100.0f);
    limited.addSource(2u, MixSourceType::Generic, 0.0f);
    limited.addSource(3u, MixSourceType::Generic, 50.0f);
    EXPECT_TRUE(limited.finalize().consistent);
    auto limitedRows = limited.entries();
    EXPECT_EQ(limitedRows[0].sourceId, 1u);
    EXPECT_EQ(limitedRows[1].sourceId, 2u);
    EXPECT_EQ(limitedRows[2].sourceId, 3u);
    EXPECT_EQ(limitedRows[0].mixSlot, MixSlotInvalid);
    EXPECT_EQ(limitedRows[1].mixSlot, 0u);
    EXPECT_EQ(limitedRows[2].mixSlot, 1u);
}

TEST(MixOrder, ZeroSourcesIsConsistent)
{
    MixOrderTable table{256u};
    auto report = table.finalize();
    EXPECT_TRUE(report.consistent);
    EXPECT_EQ(report.activeCount, 0u);
    EXPECT_EQ(report.admittedCount, 0u);
    EXPECT_EQ(report.orderChecksum, 0u);
    EXPECT_TRUE(table.entries().empty());
    EXPECT_TRUE(table.checkDeterministic());

    auto verified = VerifyMixOrder(std::span<MixOrderEntry const>{}, 8u);
    EXPECT_TRUE(verified.consistent);
}

TEST(MixOrder, InsufficientSlotsAdmitsByPriority)
{
    MixOrderTable table{3u};
    table.addSource(10u, MixSourceType::Generic, 0.0f);
    table.addSource(20u, MixSourceType::Generic, 1.0f);
    table.addSource(30u, MixSourceType::Generic, 10.0f);
    table.addSource(40u, MixSourceType::Generic, 100.0f);
    table.addSource(50u, MixSourceType::Generic, 1000.0f);

    auto report = table.finalize();
    EXPECT_TRUE(report.consistent);
    EXPECT_EQ(report.admittedCount, 3u);
    EXPECT_EQ(report.deferredCount, 2u);

    auto entries = table.entries();
    EXPECT_EQ(entries[0].sourceId, 10u);
    EXPECT_EQ(entries[0].mixSlot, 0u);
    EXPECT_EQ(entries[1].sourceId, 20u);
    EXPECT_EQ(entries[1].mixSlot, 1u);
    EXPECT_EQ(entries[2].sourceId, 30u);
    EXPECT_EQ(entries[2].mixSlot, 2u);
    EXPECT_EQ(entries[3].mixSlot, MixSlotInvalid);
    EXPECT_EQ(entries[4].mixSlot, MixSlotInvalid);
    EXPECT_TRUE(VerifyMixOrder(entries, 3u).consistent);

    /* Equal priority under slot pressure: IDs 1 and 2 win capacity 2. */
    MixOrderTable tie{2u};
    for(std::uint32_t const id : {4u, 1u, 3u, 2u})
        tie.addSource(id, MixSourceType::Ambisonic, 5.0f);
    auto tieReport = tie.finalize();
    EXPECT_TRUE(tieReport.consistent);
    EXPECT_EQ(tieReport.admittedCount, 2u);
    EXPECT_EQ(tie.entries()[0].sourceId, 1u);
    EXPECT_EQ(tie.entries()[1].sourceId, 2u);
    EXPECT_EQ(tie.entries()[2].mixSlot, MixSlotInvalid);
}

TEST(MixOrder, VerificationRejectsTamperedTables)
{
    MixOrderTable table{8u};
    for(std::uint32_t id{1u}; id <= 6u; ++id)
        table.addSource(id * 7u, MixSourceType::Generic, static_cast<float>(id));
    ASSERT_TRUE(table.finalize().consistent);
    EXPECT_TRUE(table.checkDeterministic());

    auto entries = table.entries();
    std::swap(entries[0], entries[1]);
    EXPECT_FALSE(VerifyMixOrder(entries, 8u).orderValid);
    EXPECT_FALSE(VerifyMixOrder(entries, 8u).consistent);
}

TEST(MixOrder, ShuffledBuildsAreIdentical)
{
    auto ordered = MakeDescriptors(256u, 777u, false);
    auto shuffled = MakeDescriptors(256u, 777u, true);
    auto a = BuildMixOrder(ordered, 256u);
    auto b = BuildMixOrder(shuffled, 256u);
    EXPECT_TRUE(a.lastReport().consistent);
    EXPECT_TRUE(b.lastReport().consistent);
    EXPECT_EQ(a.checksum(), b.checksum());
    for(std::size_t i{0u}; i < 256u; ++i)
    {
        EXPECT_EQ(a.entries()[i].sourceId, b.entries()[i].sourceId);
        EXPECT_EQ(a.entries()[i].mixSlot, b.entries()[i].mixSlot);
    }
}

TEST(MixOrder, ConcurrentDeletionSnapshotIsSafe)
{
    std::vector<std::atomic<std::uint32_t>> ids(16u);
    for(std::uint32_t i{0u}; i < 16u; ++i)
        ids[i].store(1000u + i, std::memory_order_release);

    MixOrderTable table{64u};
    auto buildFrame = [&]
    {
        table.clear();
        for(std::size_t i{0u}; i < ids.size(); ++i)
        {
            auto const id = ids[i].load(std::memory_order_acquire);
            if(id != 0u)
                table.addSource(id, MixSourceType::Generic, 1.0f, &ids[i]);
        }
        auto report = table.finalize();
        EXPECT_TRUE(report.consistent);

        std::size_t dispatched{0u};
        for(auto const &entry : table.entries())
        {
            if(entry.mixSlot == MixSlotInvalid)
                continue;
            auto *cell = static_cast<std::atomic<std::uint32_t> *>(entry.userData);
            if(cell->load(std::memory_order_acquire) != entry.sourceId)
                continue;
            ++dispatched;
        }
        return dispatched;
    };

    EXPECT_EQ(buildFrame(), 16u);
    for(std::size_t i{0u}; i < 8u; ++i)
        ids[i].store(0u, std::memory_order_release);
    EXPECT_EQ(buildFrame(), 8u);
    for(auto &id : ids)
        id.store(0u, std::memory_order_release);
    EXPECT_EQ(buildFrame(), 0u);
}

TEST(MixOrder, Performance256SourcesUnderOneMillisecond)
{
    constexpr std::uint32_t kCount{256u};
    auto descriptors = MakeDescriptors(kCount, 20261207u, true);

    MixOrderTable table{256u};
    table.reserve(kCount);
    for(int warm{0}; warm < 50; ++warm)
    {
        table.clear();
        for(auto const &desc : descriptors)
            table.addSource(desc.sourceId, desc.type, desc.distance);
        table.finalize();
    }

    std::uint64_t best = std::numeric_limits<std::uint64_t>::max();
    for(int iter{0}; iter < 500; ++iter)
    {
        table.clear();
        auto const start = Clock::now();
        for(auto const &desc : descriptors)
            table.addSource(desc.sourceId, desc.type, desc.distance);
        auto report = table.finalize();
        auto const elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - start).count();
        EXPECT_TRUE(report.consistent);
        best = std::min(best, static_cast<std::uint64_t>(elapsed));
    }
    EXPECT_LT(best, 1'000'000u);
}
