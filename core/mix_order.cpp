#include "core/mix_order.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

constexpr std::uint64_t FnvOffsetBasis64 = 14695981039346656037ULL;
constexpr std::uint64_t FnvPrime64 = 1099511628211ULL;

void FoldU32(std::uint64_t &hash, std::uint32_t const value) noexcept
{
    for(unsigned byte{0u}; byte < 4u; ++byte)
    {
        auto const shift = static_cast<unsigned>(byte * 8u);
        auto const octet = static_cast<std::uint8_t>((value >> shift) & 0xFFu);
        hash ^= static_cast<std::uint64_t>(octet);
        hash *= FnvPrime64;
    }
}

auto VerifyTable(std::span<MixOrderEntry const> const table,
    std::uint32_t const slotCapacity, std::vector<std::uint32_t> &idScratch,
    std::vector<std::uint32_t> &slotScratch,
    std::vector<std::size_t> &rankScratch) noexcept -> MixOrderReport
{
    MixOrderReport report{};
    report.activeCount = table.size();

    if(table.empty())
    {
        report.orderValid = true;
        report.idsUnique = true;
        report.slotsUnique = true;
        report.slotsInRange = true;
        report.assignmentValid = true;
        report.capacityRespected = true;
        report.checksumValid = true;
        report.consistent = true;
        report.orderChecksum = 0;
        return report;
    }

    /* The table is kept in source-ID ascending dispatch order: adjacent pairs
     * must already satisfy the ID comparator.
     */
    report.orderValid = true;
    for(std::size_t i{1u}; i < table.size(); ++i)
    {
        if(MixOrderById(table[i], table[i - 1u]))
        {
            report.orderValid = false;
            break;
        }
    }

    /* Source IDs must be nonzero and pairwise unique. Sort a scratch copy so
     * the scan is O(n log n) without touching the caller's table order.
     */
    idScratch.clear();
    idScratch.reserve(table.size());
    for(MixOrderEntry const &entry : table)
        idScratch.push_back(entry.sourceId);
    std::ranges::sort(idScratch);

    report.idsUnique = true;
    for(std::size_t i{0u}; i < idScratch.size(); ++i)
    {
        if(idScratch[i] == 0u || (i > 0u && idScratch[i] == idScratch[i - 1u]))
        {
            report.idsUnique = false;
            break;
        }
    }

    /* Slot column checks. Slot assignment follows the priority admission
     * ranking: rank r (priority desc, source ID asc) receives slot r while
     * r < capacity, otherwise MixSlotInvalid. Re-derive the ranking and check
     * every row's slot, which simultaneously proves admission priority,
     * range, uniqueness of admitted slots and the capacity bound.
     */
    auto const capacity = static_cast<std::size_t>(slotCapacity);
    report.assignmentValid = true;
    report.slotsInRange = true;
    report.capacityRespected = true;
    std::size_t admitted{0u};

    rankScratch.clear();
    rankScratch.reserve(table.size());
    for(std::size_t i{0u}; i < table.size(); ++i)
        rankScratch.push_back(i);
    std::ranges::sort(rankScratch, [&table](std::size_t const lhs, std::size_t const rhs) noexcept
    {
        return MixOrderBefore(table[lhs], table[rhs]);
    });

    slotScratch.clear();
    slotScratch.reserve(table.size());
    for(std::size_t rank{0u}; rank < rankScratch.size(); ++rank)
    {
        MixOrderEntry const &entry = table[rankScratch[rank]];
        if(rank < capacity)
        {
            auto const expected = static_cast<std::uint32_t>(rank);
            if(entry.mixSlot != expected)
                report.assignmentValid = false;
            if(entry.mixSlot == MixSlotInvalid || entry.mixSlot >= slotCapacity)
                report.slotsInRange = false;
            slotScratch.push_back(entry.mixSlot);
            ++admitted;
        }
        else
        {
            if(entry.mixSlot != MixSlotInvalid)
                report.assignmentValid = false;
            if(entry.mixSlot != MixSlotInvalid && entry.mixSlot >= slotCapacity)
                report.slotsInRange = false;
        }
    }

    report.capacityRespected = admitted <= capacity;
    report.admittedCount = admitted;
    report.deferredCount = table.size() - admitted;

    std::ranges::sort(slotScratch);
    report.slotsUnique = true;
    for(std::size_t i{1u}; i < slotScratch.size(); ++i)
    {
        if(slotScratch[i] == slotScratch[i - 1u])
        {
            report.slotsUnique = false;
            break;
        }
    }

    report.orderChecksum = MixOrderChecksum(table);
    report.checksumValid = true;
    report.consistent = report.orderValid && report.idsUnique && report.slotsUnique
        && report.slotsInRange && report.assignmentValid && report.capacityRespected
        && report.checksumValid;
    return report;
}

} // namespace

auto CalcDistancePriority(float const distance) noexcept -> std::uint32_t
{
    if(!(distance > 0.0f))
        return MixDistancePriorityMax;

    /* Monotonic inverse-ish mapping, quantized to the integer distance band. */
    auto const scaled = static_cast<float>(MixDistancePriorityMax) / (1.0f + distance);
    auto const quantized = static_cast<std::uint32_t>(std::floor(scaled));
    return std::min(quantized, MixDistancePriorityMax);
}

auto CalcMixPriority(MixSourceType const type, float const distance) noexcept -> std::uint32_t
{
    return MixTypeWeight(type) + CalcDistancePriority(distance);
}

auto MixOrderChecksum(std::span<MixOrderEntry const> const table) noexcept -> std::uint64_t
{
    auto hash = FnvOffsetBasis64;
    for(MixOrderEntry const &entry : table)
    {
        FoldU32(hash, entry.sourceId);
        FoldU32(hash, entry.priority);
        FoldU32(hash, entry.mixSlot);
    }
    return hash;
}

auto VerifyMixOrder(std::span<MixOrderEntry const> const table,
    std::uint32_t const slotCapacity) noexcept -> MixOrderReport
{
    auto idScratch = std::vector<std::uint32_t>{};
    auto slotScratch = std::vector<std::uint32_t>{};
    auto rankScratch = std::vector<std::size_t>{};
    return VerifyTable(table, slotCapacity, idScratch, slotScratch, rankScratch);
}

MixOrderTable::MixOrderTable(std::uint32_t const slotCapacity) noexcept
    : mSlotCapacity{slotCapacity}
{
}

void MixOrderTable::setSlotCapacity(std::uint32_t const slotCapacity) noexcept
{ mSlotCapacity = slotCapacity; }

auto MixOrderTable::slotCapacity() const noexcept -> std::uint32_t
{ return mSlotCapacity; }

void MixOrderTable::clear() noexcept
{ mEntries.clear(); }

void MixOrderTable::reserve(std::size_t const capacity)
{ mEntries.reserve(capacity); }

void MixOrderTable::addSource(std::uint32_t const sourceId, MixSourceType const type,
    float const distance, void *const userData) noexcept
{
    MixOrderEntry entry{};
    entry.sourceId = sourceId;
    entry.type = type;
    entry.distance = distance;
    entry.priority = CalcMixPriority(type, distance);
    entry.mixSlot = MixSlotInvalid;
    entry.userData = userData;
    mEntries.push_back(entry);
}

auto MixOrderTable::finalize() noexcept -> MixOrderReport
{
    /* Deterministic mix dispatch order: source ID ascending. */
    std::ranges::sort(mEntries, MixOrderById);

    auto const capacity = static_cast<std::size_t>(mSlotCapacity);

    /* Priority admission ranking decides the mix-slot numbering. */
    mIndexScratch.clear();
    mIndexScratch.reserve(mEntries.size());
    for(std::size_t i{0u}; i < mEntries.size(); ++i)
        mIndexScratch.push_back(i);
    std::ranges::sort(mIndexScratch, [this](std::size_t const lhs, std::size_t const rhs) noexcept
    {
        return MixOrderBefore(mEntries[lhs], mEntries[rhs]);
    });

    for(std::size_t rank{0u}; rank < mIndexScratch.size(); ++rank)
    {
        MixOrderEntry &entry = mEntries[mIndexScratch[rank]];
        if(rank < capacity)
        {
            entry.mixSlot = static_cast<std::uint32_t>(rank);
        }
        else
        {
            entry.mixSlot = MixSlotInvalid;
        }
    }

    mReport = VerifyTable(mEntries, mSlotCapacity, mIdScratch, mSlotScratch, mIndexScratch);
    return mReport;
}

auto MixOrderTable::entries() const noexcept -> std::span<MixOrderEntry const>
{ return {mEntries.data(), mEntries.size()}; }

auto MixOrderTable::entries() noexcept -> std::span<MixOrderEntry>
{ return {mEntries.data(), mEntries.size()}; }

auto MixOrderTable::size() const noexcept -> std::size_t
{ return mEntries.size(); }

auto MixOrderTable::lastReport() const noexcept -> MixOrderReport const &
{ return mReport; }

auto MixOrderTable::checksum() const noexcept -> std::uint64_t
{ return mReport.orderChecksum; }

auto MixOrderTable::checkDeterministic() const noexcept -> bool
{
    if(mEntries.empty())
        return mReport.consistent;

    MixOrderTable rerun{mSlotCapacity};
    rerun.mEntries = mEntries;
    auto const report = rerun.finalize();
    if(!report.consistent)
        return false;
    if(report.orderChecksum != mReport.orderChecksum)
        return false;
    if(rerun.mEntries.size() != mEntries.size())
        return false;
    for(std::size_t i{0u}; i < mEntries.size(); ++i)
    {
        MixOrderEntry const &current = mEntries[i];
        MixOrderEntry const &replayed = rerun.mEntries[i];
        if(current.sourceId != replayed.sourceId
            || current.priority != replayed.priority
            || current.mixSlot != replayed.mixSlot)
            return false;
    }
    return true;
}

auto MixOrderTable::Build(std::span<MixSourceDesc const> const sources,
    std::uint32_t const slotCapacity) -> MixOrderTable
{
    MixOrderTable table{slotCapacity};
    table.reserve(sources.size());
    for(MixSourceDesc const &source : sources)
        table.addSource(source.sourceId, source.type, source.distance, source.userData);
    table.finalize();
    return table;
}

auto BuildMixOrder(std::span<MixSourceDesc const> const sources,
    std::uint32_t const slotCapacity) -> MixOrderTable
{
    return MixOrderTable::Build(sources, slotCapacity);
}
