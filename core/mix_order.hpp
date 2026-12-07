#ifndef CORE_MIX_ORDER_H
#define CORE_MIX_ORDER_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

/*
 * Deterministic per-frame mix ordering and priority scheduling.
 *
 * Every active voice is summed into the shared mix buffers with plain
 * floating-point addition. Floating-point addition is not associative, so the
 * order in which voices are visited changes the rounded samples; when the
 * voice set or the underlying voice-array layout changes between frames, the
 * resulting mix (and therefore the audible result) differs.
 *
 * This module introduces an explicit "source-ID / priority / mix-slot" table
 * (MixOrderEntry rows held by MixOrderTable). For every frame the table is
 * populated from the active sources and sorted BEFORE any voice is mixed.
 * Two orderings play distinct roles:
 *
 *   - The table itself is kept in source-ID ascending order
 *     (MixOrderById): this is the deterministic order in which admitted
 *     voices are visited by the mixer, so the additive summation sequence is
 *     a pure function of the source IDs present in the frame.
 *   - Priority, derived from the source class (type) and listener distance,
 *     drives mix-slot admission and numbering (MixOrderBefore: higher
 *     priority first, source ID ascending on equal priority). Each admitted
 *     row receives a unique slot equal to its priority rank; when more
 *     sources compete than there are slots, only the highest-priority rows
 *     are admitted and the remainder are marked MixSlotInvalid.
 *
 * VerifyMixOrder/MixOrderTable check the resulting table invariants and
 * provide a stable order checksum for result-consistency verification.
 */

/* Sentinel for a table row that did not win a mix slot this frame. */
inline constexpr std::uint32_t MixSlotInvalid =
    std::numeric_limits<std::uint32_t>::max();

/* Classification of a source for priority weighting. The weights are spaced
 * far enough apart that the quantized distance component can never change the
 * type ordering.
 */
enum class MixSourceType : std::uint8_t {
    Generic = 0,   /* Ordinary source without a special class. */
    Static,        /* Source playing a static (non-callback) buffer. */
    Callback,      /* Source fed by a buffer callback (producer driven). */
    Ambisonic,     /* Ambisonic/B-Format source (spatial bed). */
    Foreground,    /* Explicitly critical/foreground source. */
};

/* Weight of each source type in the combined priority key. Larger means
 * higher priority (mixed first / admitted first under slot pressure).
 */
[[nodiscard]] constexpr auto MixTypeWeight(MixSourceType const type) noexcept
    -> std::uint32_t
{
    switch(type)
    {
    case MixSourceType::Foreground: return 4'000'000u;
    case MixSourceType::Callback:   return 3'000'000u;
    case MixSourceType::Ambisonic:  return 2'000'000u;
    case MixSourceType::Static:     return 1'000'000u;
    case MixSourceType::Generic:    return 0u;
    }
    return 0u;
}

/* Upper bound of the distance priority band (low digits of the priority). */
inline constexpr std::uint32_t MixDistancePriorityMax = 99'999u;

/* Distance priority: closer sources score higher. The mapping is monotonic
 * non-increasing in distance and quantized to an integer so equal distances
 * (and distances that quantize together) yield equal priority, which the
 * source-ID tie-break then resolves deterministically.
 *
 * NaN/negative/zero distance is treated as an immediately adjacent source.
 */
[[nodiscard]] auto CalcDistancePriority(float distance) noexcept -> std::uint32_t;

/* Combined deterministic priority key: type band dominates the distance
 * band. Larger values schedule earlier.
 */
[[nodiscard]] auto CalcMixPriority(MixSourceType type, float distance) noexcept
    -> std::uint32_t;

/* One row of the "source-ID / priority / mix-slot" table.
 *
 * sourceId  : the stable OpenAL source/voice identifier (Voice::mSourceID).
 * priority  : computed scheduling priority (larger first).
 * mixSlot   : priority-admission rank slot, or MixSlotInvalid when deferred.
 * distance  : listener distance used for the priority calculation.
 * type      : source class used for the type weight.
 * userData  : non-owning dispatch token (the Voice* in the mixer integration).
 */
struct MixOrderEntry {
    std::uint32_t sourceId{0u};
    std::uint32_t priority{0u};
    std::uint32_t mixSlot{MixSlotInvalid};
    float distance{0.0f};
    MixSourceType type{MixSourceType::Generic};
    void *userData{nullptr};
};

/* Input descriptor for building a table without touching OpenAL internals. */
struct MixSourceDesc {
    std::uint32_t sourceId{0u};
    MixSourceType type{MixSourceType::Generic};
    float distance{0.0f};
    void *userData{nullptr};
};

/* Result of building/sorting/verifying one frame's table. All boolean fields
 * must be true for `consistent` to hold.
 */
struct MixOrderReport {
    std::size_t activeCount{0u};     /* Rows collected for the frame. */
    std::size_t admittedCount{0u};   /* Rows assigned a valid mix slot. */
    std::size_t deferredCount{0u};   /* Rows dropped for lack of slots. */
    bool orderValid{false};          /* Rows follow source-ID ascending order. */
    bool idsUnique{false};           /* Every sourceId is nonzero and unique. */
    bool slotsUnique{false};         /* Valid mix slots are pairwise distinct. */
    bool slotsInRange{false};        /* Valid slots are < slotCapacity. */
    bool assignmentValid{false};     /* Slots match the priority-rank rule. */
    bool capacityRespected{false};   /* Admitted count <= slotCapacity. */
    bool checksumValid{false};       /* Checksum was recomputed over the table. */
    bool consistent{false};          /* Every invariant above holds. */
    std::uint64_t orderChecksum{0u};  /* Stable hash of the canonical plan. */
};

/* Priority admission ranking:
 *   1. higher priority first;
 *   2. on equal priority, lower source ID first.
 * This makes slot allocation a pure function of the table contents,
 * independent of allocation/layout/thread scheduling.
 */
[[nodiscard]] constexpr auto MixOrderBefore(MixOrderEntry const &lhs,
    MixOrderEntry const &rhs) noexcept -> bool
{
    if(lhs.priority != rhs.priority)
        return lhs.priority > rhs.priority;
    return lhs.sourceId < rhs.sourceId;
}

/* Deterministic mix dispatch order: source ID ascending. Source IDs are unique
 * per context, so this is a total order over valid table rows.
 */
[[nodiscard]] constexpr auto MixOrderById(MixOrderEntry const &lhs,
    MixOrderEntry const &rhs) noexcept -> bool
{
    return lhs.sourceId < rhs.sourceId;
}

/* Stable 64-bit checksum of the ordered (sourceId, priority, mixSlot) plan. */
[[nodiscard]] auto MixOrderChecksum(std::span<MixOrderEntry const> table) noexcept
    -> std::uint64_t;

/* Validate a finalized (or raw) table against the ID-order and priority-slot
 * rules and the given slot capacity, using reusable scratch vectors.
 */
[[nodiscard]] auto VerifyMixOrder(std::span<MixOrderEntry const> table,
    std::uint32_t slotCapacity) noexcept -> MixOrderReport;

/* Reusable per-context table. clear()+addSource()+finalize() is the per-frame
 * path; the backing vector is retained to avoid repeated allocations.
 *
 * The table is not internally synchronized: like the voices it references it
 * is owned and driven by the device mix thread. The snapshot descriptors are
 * collected atomically by the caller before finalize, which is what makes
 * concurrent source deletion safe (see the mixer integration).
 */
class MixOrderTable {
public:
    MixOrderTable() noexcept = default;
    explicit MixOrderTable(std::uint32_t slotCapacity) noexcept;

    void setSlotCapacity(std::uint32_t slotCapacity) noexcept;
    [[nodiscard]] auto slotCapacity() const noexcept -> std::uint32_t;

    /* Remove all rows while keeping the reserved storage. */
    void clear() noexcept;

    /* Reserve room for at least `capacity` rows (no effect if already large). */
    void reserve(std::size_t capacity);

    /* Append one source row. The priority is computed from type/distance; the
     * row is not sorted or slot-assigned until finalize().
     */
    void addSource(std::uint32_t sourceId, MixSourceType type, float distance,
        void *userData = nullptr) noexcept;

    /* Sort rows by source ID (the deterministic mix order), assign mix slots
     * by priority admission ranking, run the consistency checks and return
     * the report.
     */
    MixOrderReport finalize() noexcept;

    [[nodiscard]] auto entries() const noexcept -> std::span<MixOrderEntry const>;
    [[nodiscard]] auto entries() noexcept -> std::span<MixOrderEntry>;
    [[nodiscard]] auto size() const noexcept -> std::size_t;

    [[nodiscard]] auto lastReport() const noexcept -> MixOrderReport const &;
    [[nodiscard]] auto checksum() const noexcept -> std::uint64_t;

    /* Cross-check that re-running the canonical pipeline on the current rows
     * reproduces the same order, slot assignment and checksum. This is the
     * result-consistency (determinism) verification hook.
     */
    [[nodiscard]] auto checkDeterministic() const noexcept -> bool;

    /* One-shot helper: build, sort, assign and verify a table from descriptors. */
    [[nodiscard]] static auto Build(std::span<MixSourceDesc const> sources,
        std::uint32_t slotCapacity = 256u) -> MixOrderTable;

private:
    std::vector<MixOrderEntry> mEntries;
    std::vector<std::uint32_t> mIdScratch;
    std::vector<std::uint32_t> mSlotScratch;
    std::vector<std::size_t> mIndexScratch;
    std::uint32_t mSlotCapacity{256u};
    MixOrderReport mReport{};
};

/* Convenience free function matching MixOrderTable::Build. */
[[nodiscard]] auto BuildMixOrder(std::span<MixSourceDesc const> sources,
    std::uint32_t slotCapacity = 256u) -> MixOrderTable;

#endif /* CORE_MIX_ORDER_H */
