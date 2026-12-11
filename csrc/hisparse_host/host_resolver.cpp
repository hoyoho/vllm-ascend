// SPDX-License-Identifier: Apache-2.0
// Host (CPU) implementation of the A3 HiSparse resolver hot path.
//
// Same algorithm as csrc/attention/hisparse_resolve_residency/op_kernel/arch22/
// hisparse_resolver_kernel.h, with the open-addressing table replaced by a
// host-indexed state inverse and an optional lazy intrusive-DLL LRU cache
// (host ids are dense: host = page * block + offset). Verified bit-identical
// against the device kernel and baseline host resolver.
//
// Threading: one thread per request group, so the caller's worker keeps its own
// core budget; TP16 workers each need <= requests threads.
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <algorithm>
#include <acl/acl.h>

#define HISPARSE_HOST_OWNED 1

namespace {

constexpr uint16_t kSlotBit = 0x8000;
constexpr int32_t kSlotLimit = 0x7FFF;

struct View {
    const int32_t *logical, *requests, *states, *source, *resident, *hotTable;
    int32_t *tags, *output, *attention, *resolved, *counts, *swapHost, *swapDevice, *errors;
    int32_t *swapCounts;
    int16_t *lru;
    int32_t rows, topk, hot, hostRows, nStates, nRequests, cols, block, hotBlocks, gap, nullBlock;
    int32_t compact, attentionCapacity, attentionStride;
    int32_t validRows;
    int32_t blockShift, blockMask;
};

static inline uint32_t next_pow2(uint32_t n)
{
    uint32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

static void advise_hugepage(void *ptr, size_t bytes)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (bytes < (2u << 20)) return;
    constexpr uintptr_t kPage = 4096u;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = (addr + kPage - 1u) & ~(kPage - 1u);
    if (aligned >= addr + bytes) return;
    ::madvise(reinterpret_cast<void *>(aligned), (addr + bytes) - aligned, MADV_HUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
#endif
}

// Bounded open-addressing AoS table for the per-group cold union. Capacity
// follows the group's token count (distinct hosts <= tokens), so the table is
// O(rows * topk) and stays cache-resident instead of O(host_rows).
struct UnionEntry {
    uint32_t key;  // host + 1; 0 = empty
    uint16_t val;  // cold index or (kSlotBit | slot)
    uint16_t _pad;
};

struct UnionTable {
    std::vector<UnionEntry> entries;
    // Slots touched by the current group, cleared at the next begin() so a
    // group pays O(distinct hosts) instead of O(capacity) to reset.
    std::vector<uint32_t> used;
    uint32_t mask = 0;

    void begin(uint32_t tokens)
    {
        const uint32_t want = next_pow2(std::max<uint32_t>(64, 2 * tokens));
        if (entries.size() != want) {
            entries.assign(want, UnionEntry{0, 0, 0});
            used.clear();
            mask = want - 1;
        } else {
            for (const uint32_t i : used) entries[i].key = 0;
            used.clear();
        }
    }

    inline uint32_t hash_slot(int32_t host) const
    {
        return (uint32_t(host) * 2654435761u) & mask;
    }

    inline uint32_t slot(int32_t host) const
    {
        uint32_t i = hash_slot(host);
        while (entries[i].key != 0 && entries[i].key != uint32_t(host) + 1) i = (i + 1) & mask;
        return i;
    }

    inline uint32_t insert_or_find(int32_t host, uint16_t value, bool &inserted)
    {
        const uint32_t i = slot(host);
        if (entries[i].key == 0) {
            used.push_back(i);
            entries[i].key = uint32_t(host) + 1;
            entries[i].val = value;
            inserted = true;
        } else {
            inserted = false;
        }
        return i;
    }

    inline void set_at(uint32_t idx, uint16_t value)
    {
        entries[idx].val = value;
    }

    inline void prefetch(int32_t host, int rw) const
    {
        __builtin_prefetch(&entries[hash_slot(host)], rw);
    }
};

struct Scratch {
    // Union table: payload is either the cold-reference index of the first
    // occurrence, or (kSlotBit | slot) after the walk / Pass 2 marks a hit.
    UnionTable unionTable;

    std::vector<int32_t> coldHost;
    std::vector<int32_t> coldRel;
    std::vector<uint32_t> coldIdx;
    std::vector<int16_t> perm;
    std::vector<int16_t> victimBuf;
    std::vector<int16_t> hitBuf;
    std::vector<int32_t> rowOut;
    std::vector<uint64_t> hitKeys;
    // Per-group "this slot is a union hit" flag, cleared sparsely in O(hits).
    std::vector<uint8_t> hitFlag;

    void begin_group(int32_t tokens)
    {
        unionTable.begin(uint32_t(tokens));
    }

    inline void prefetch(int32_t host, int rw) const { unionTable.prefetch(host, rw); }
};

#if defined(HISPARSE_HOST_OWNED)
// Host-owned hot state: host -> slot inverse, one bounded AoS table per state
// stored inside a flat contiguous allocation for THP / cache locality.
struct SlotEntry {
    uint32_t key;  // host + 1; 0 = empty
    int16_t val;   // slot
    int16_t _pad;
};

struct SlotTableView {
    SlotEntry *entries = nullptr;
    uint32_t capacity = 0;
    uint32_t mask = 0;

    void clear()
    {
        if (entries && capacity > 0) {
            std::memset(entries, 0, size_t(capacity) * sizeof(SlotEntry));
        }
    }

    inline void prefetch(int32_t host) const
    {
        const uint32_t i = (uint32_t(host) * 2654435761u) & mask;
        __builtin_prefetch(&entries[i], 0);
    }

    inline uint32_t slot(int32_t host) const
    {
        uint32_t i = (uint32_t(host) * 2654435761u) & mask;
        while (entries[i].key != 0 && entries[i].key != uint32_t(host) + 1) i = (i + 1) & mask;
        return i;
    }

    inline int16_t find(int32_t host) const
    {
        const uint32_t i = slot(host);
        return entries[i].key == 0 ? int16_t(-1) : entries[i].val;
    }

    inline void set(int32_t host, int16_t slotValue)
    {
        const uint32_t i = slot(host);
        entries[i].key = uint32_t(host) + 1;
        entries[i].val = slotValue;
    }

    inline void erase(int32_t host)
    {
        const uint32_t i = slot(host);
        if (entries[i].key == 0) return;
        entries[i].key = 0;
        entries[i].val = -1;
        // Backward-shift deletion keeps linear probing valid.
        uint32_t j = (i + 1) & mask;
        while (entries[j].key != 0) {
            const uint32_t k = entries[j].key;
            const int16_t v = entries[j].val;
            entries[j].key = 0;
            entries[j].val = -1;
            const uint32_t at = slot(int32_t(k - 1));
            entries[at].key = k;
            entries[at].val = v;
            j = (j + 1) & mask;
        }
    }
};

// Intrusive doubly-linked list node for O(misses + hits log hits) lazy LRU.
// `order` is strictly increasing from head (LRU) to tail (MRU).
struct LruNode {
    int16_t prev;
    int16_t next;
    uint32_t order;
};

struct LruMeta {
    int16_t head = -1;
    int16_t tail = -1;
    uint32_t tick = 0;
    uint8_t valid = 0;
    uint8_t dirty = 0;
};

static inline void dll_move_to_tail(LruNode *nodes, LruMeta &meta, int16_t s)
{
    if (s != meta.tail) {
        const int16_t p = nodes[s].prev;
        const int16_t n = nodes[s].next;
        if (p >= 0) nodes[p].next = n;
        else meta.head = n;
        if (n >= 0) nodes[n].prev = p;
        // Now s is detached; append after meta.tail.
        nodes[s].prev = meta.tail;
        nodes[s].next = -1;
        if (meta.tail >= 0) nodes[meta.tail].next = s;
        else meta.head = s;
        meta.tail = s;
    }
    nodes[s].order = ++meta.tick;
}

static void dll_renumber(LruNode *nodes, LruMeta &meta)
{
    uint32_t ord = 0;
    for (int16_t cur = meta.head; cur >= 0; cur = nodes[cur].next) {
        nodes[cur].order = ++ord;
    }
    meta.tick = ord;
}

static void dll_flush_state(const LruNode *nodes, LruMeta &meta, int16_t *lru, int32_t hot)
{
    if (!meta.valid || !meta.dirty || lru == nullptr) return;
    int32_t p = 0;
    for (int16_t cur = meta.head; cur >= 0 && p < hot; cur = nodes[cur].next) {
        lru[p++] = cur;
    }
    meta.dirty = 0;
}

static bool dll_build_from_lru(LruNode *nodes, LruMeta &meta, const int16_t *lru, int32_t hot)
{
    if (hot <= 0) return false;
    for (int32_t i = 0; i < hot; ++i) nodes[i].prev = -2;
    int16_t prev = -1;
    for (int32_t p = 0; p < hot; ++p) {
        const int16_t s = lru[p];
        if (s < 0 || s >= hot || nodes[s].prev != -2) {
            meta.valid = 0;
            meta.dirty = 0;
            return false;
        }
        nodes[s].prev = prev;
        nodes[s].next = -1;
        nodes[s].order = uint32_t(p + 1);
        if (prev >= 0) nodes[prev].next = s;
        prev = s;
    }
    meta.head = lru[0];
    meta.tail = lru[hot - 1];
    meta.tick = uint32_t(hot);
    meta.valid = 1;
    meta.dirty = 0;
    return true;
}

struct InvState {
    int32_t hot = -1;
    int32_t nStates = -1;
    uint32_t tableCap = 0;
    std::vector<SlotEntry> slotData;
    std::vector<LruNode> lruNodes;
    std::vector<LruMeta> lruMeta;
    std::vector<uint8_t> ready;
    // Set when an epoch change invalidated the inverse: the next plain walk
    // must clear the table before rebuilding it, otherwise a host evicted by
    // the device resolver would keep its old slot and read back as a hit.
    std::vector<uint8_t> stale;
    // The inverse is a cache of `tags`, so it is only valid while this process
    // is the only writer of `tags`/`lru`.  The caller vouches for that with a
    // state epoch: 0 (the default) means "do not trust the inverse" and every
    // call takes the plain walk; a non-zero epoch that never changes enables
    // the inverse.  A different epoch means the state was restored or written
    // by the device resolver, so the inverse is dropped.  Without this, a
    // device prefill between two host calls would leave the inverse pointing
    // at slots the device has already reused.
    int32_t epochApplied = 0;

    inline SlotTableView table_view(int32_t st)
    {
        return SlotTableView{
            slotData.data() + size_t(st) * size_t(tableCap),
            tableCap,
            tableCap - 1u,
        };
    }
};

static std::mutex &inv_map_mutex()
{
    static std::mutex mapMutex;
    return mapMutex;
}

static std::unordered_map<const int32_t *, std::unique_ptr<InvState>> &inv_state_map()
{
    static std::unordered_map<const int32_t *, std::unique_ptr<InvState>> states;
    return states;
}

static InvState &inv_state(const int32_t *tags)
{
    // One inverse per `tags` buffer, i.e. per host-resident index group.  The
    // map itself is shared, so it needs the lock; the InvState behind it is
    // touched only by calls that carry the same `tags`, and a group's resolve
    // calls are ordered by its own stream.  Keying by the pointer (instead of a
    // single process-global table) is what keeps two index groups in one worker
    // from overwriting each other's state 0.
    std::lock_guard<std::mutex> lock(inv_map_mutex());
    auto &states = inv_state_map();
    std::unique_ptr<InvState> &slot = states[tags];
    if (!slot) slot = std::make_unique<InvState>();
    return *slot;
}
#endif

// Pack attention and counts from `groupOut` in row order.  Kept separate from
// the emit so the compact layout and the swap order stay identical to the
// device kernel (which packs in row order).
void emit_attention_tail(const View &v, const int32_t *groupOut, int32_t first, int32_t end, int32_t topk)
{
    const bool identityMap = (v.gap == v.block);
    const int32_t attCap = v.attentionCapacity;
    for (int32_t row = first; row < end; ++row) {
        const int32_t *outRow = groupOut + size_t(row - first) * topk;
        int32_t count = 0;
        int32_t compactCount = 0;
        int32_t *attRow = v.attention ? v.attention + size_t(row) * v.attentionStride : nullptr;
        if (identityMap) {
            if (!v.compact) {
                for (int32_t base = 0; base < topk; ++base) {
                    const int32_t device = outRow[base];
                    if (attRow != nullptr) attRow[base] = device;
                    count += device >= 0;
                }
            } else {
                for (int32_t base = 0; base < topk; ++base) {
                    const int32_t device = outRow[base];
                    if (device >= 0 && device < attCap) {
                        if (attRow != nullptr) attRow[compactCount] = device;
                        ++compactCount;
                    }
                }
            }
        } else {
            if (!v.compact) {
                for (int32_t base = 0; base < topk; ++base) {
                    const int32_t device = outRow[base];
                    const int32_t mapped = device < 0 ? -1
                        : (device >> v.blockShift) * v.gap + (device & v.blockMask);
                    if (attRow != nullptr) attRow[base] = mapped;
                    count += device >= 0;
                }
            } else {
                for (int32_t base = 0; base < topk; ++base) {
                    const int32_t device = outRow[base];
                    const int32_t mapped = device < 0 ? -1
                        : (device >> v.blockShift) * v.gap + (device & v.blockMask);
                    if (mapped >= 0 && mapped < attCap) {
                        if (attRow != nullptr) attRow[compactCount] = mapped;
                        ++compactCount;
                    }
                }
            }
        }
        if (v.compact) {
            if (attRow != nullptr) {
                for (int32_t i = compactCount; i < topk; ++i) attRow[i] = -1;
            }
            if (v.counts) v.counts[row] = compactCount;
        } else if (v.counts) {
            v.counts[row] = count;
        }
    }
}

void resolve_group(const View &v, int32_t first, int32_t end, Scratch &s,
                   SlotTableView inv, uint8_t *ready, uint8_t *stale,
                   LruNode *lruNodes, LruMeta *lruMeta, bool allowInverse, bool lazyLru)
{
    const int32_t request = v.requests[first];
    const int32_t state = (request >= 0 && request < v.nStates) ? v.states[request] : -1;
    if (state < 0 || state >= v.nStates) {
        for (int32_t row = first; row < end; ++row) {
            if (v.errors) {
                for (int32_t i = 0; i < 8; ++i) v.errors[size_t(row) * 8 + i] = 0;
            }
            if (v.counts) v.counts[row] = 0;
            for (int32_t i = 0; i < v.topk; ++i) {
                if (v.output) v.output[size_t(row) * v.topk + i] = -1;
                if (v.attention) v.attention[size_t(row) * v.attentionStride + i] = -1;
                if (v.resolved) v.resolved[size_t(row) * v.topk + i] = -1;
            }
        }
        return;
    }

    const int32_t topk = v.topk;
    const int32_t hot = v.hot;

    const int32_t validRows = v.validRows > 0 ? std::min(v.validRows, v.rows) : v.rows;
    if (first >= validRows) {
        for (int32_t row = first; row < end; ++row) {
            for (int32_t i = 0; i < topk; ++i) {
                if (v.output) v.output[size_t(row) * topk + i] = -1;
                if (v.attention) v.attention[size_t(row) * v.attentionStride + i] = -1;
                if (v.resolved) v.resolved[size_t(row) * topk + i] = -1;
            }
            if (v.counts) v.counts[row] = 0;
            if (v.swapCounts) v.swapCounts[row] = 0;
            if (v.errors) {
                for (int32_t i = 0; i < 8; ++i) v.errors[size_t(row) * 8 + i] = 0;
            }
        }
        return;
    }

    s.begin_group(int32_t(size_t(end - first) * size_t(topk)));

#if defined(HISPARSE_HOST_OWNED)
    const bool useInverse = (allowInverse && inv.entries != nullptr && ready != nullptr && *ready != 0);
    const bool useLazyDll = (useInverse && lazyLru && lruNodes != nullptr && lruMeta != nullptr && lruMeta->valid != 0);
    if (useInverse) {
        if (s.hitFlag.size() != size_t(hot)) s.hitFlag.assign(size_t(hot), 0);
    } else if (inv.entries != nullptr && stale != nullptr && *stale != 0) {
        // An epoch change invalidated the inverse: drop every entry before the
        // walk rebuilds the table, or a host evicted by the device resolver
        // would keep its old slot and read back as a hit.
        inv.clear();
        *stale = 0;
    }
#else
    (void)inv;
    (void)ready;
    (void)stale;
    (void)lruNodes;
    (void)lruMeta;
    (void)allowInverse;
    (void)lazyLru;
    constexpr bool useInverse = false;
    constexpr bool useLazyDll = false;
#endif

    const size_t groupTok = size_t(end - first) * topk;
    if (s.coldHost.size() < groupTok) {
        s.coldHost.assign(groupTok, -1);
        s.coldRel.assign(groupTok, 0);
        s.coldIdx.assign(groupTok, 0);
    }
    int32_t *groupOut = nullptr;
    if (v.output != nullptr) {
        groupOut = v.output + size_t(first) * topk;
    } else {
        if (s.rowOut.size() < groupTok) s.rowOut.assign(groupTok, -1);
        groupOut = s.rowOut.data();
    }
    int32_t *coldHost = s.coldHost.data();
    int32_t *coldRel = s.coldRel.data();
    uint32_t *coldIdx = s.coldIdx.data();
    int32_t *tags = v.tags + size_t(state) * hot;
    int16_t *lru = v.lru + size_t(state) * hot;
    const bool needResolved = v.resolved != nullptr;

    const int32_t base0 = first * topk;
    const int32_t *srcRow = v.source + size_t(request) * v.cols;
    const int32_t *resRow = v.resident + size_t(state) * v.cols;

    // Pass 1: translate each reference, emit residents immediately, keep only
    // cold references for the union.  A 1-entry register cache avoids repeated
    // gathers when consecutive top-k tokens fall in the same block.
    int32_t references = 0;
    int32_t lastCol = -1;
    int32_t lastHostBase = -1;
    int32_t lastDevBase = -1;
    for (int32_t row = first; row < end; ++row) {
        const size_t rowBase = size_t(row) * topk;
        const size_t localBase = size_t(row - first) * topk;
        for (int32_t base = 0; base < topk; ++base) {
            const int32_t token = v.logical[rowBase + base];
            int32_t host = -1;
            int32_t device = -1;
            if (token >= 0) {
                const int32_t col = token >> v.blockShift;
                if (col < v.cols) {
                    const int32_t off = token & v.blockMask;
                    if (col != lastCol) {
                        const int32_t page = srcRow[col];
                        const int32_t rp = resRow[col];
                        lastCol = col;
                        lastHostBase = page > 0 ? (page << v.blockShift) : -1;
                        lastDevBase = (rp >= 0 && rp != v.nullBlock) ? (rp << v.blockShift) : -1;
                    }
                    host = lastHostBase >= 0 ? lastHostBase + off : -1;
                    device = lastDevBase >= 0 ? lastDevBase + off : -1;
                    if (host >= v.hostRows) host = -1;
                }
            }
            const bool cold = device < 0 && host >= 0;
            if (cold) {
                coldHost[references] = host;
                coldRel[references] = int32_t(localBase) + base;
                ++references;
            } else {
                groupOut[localBase + base] = device;
            }
            if (needResolved) v.resolved[rowBase + base] = host;
        }
    }

    if (references == 0) {
        // Every reference is resident (or invalid): no union, no walk, no
        // permutation change.  The device kernel returns early here too.
        emit_attention_tail(v, groupOut, first, end, topk);
        for (int32_t row = first; row < end; ++row) {
            if (v.swapCounts) v.swapCounts[row] = 0;
            if (v.errors) {
                for (int32_t i = 0; i < 8; ++i) v.errors[size_t(row) * 8 + i] = 0;
            }
        }
        return;
    }

    // Pass 2: insert the cold union and record exact table slot indices so the
    // emit pass avoids re-probing.  When `useInverse` is active, resolve hits
    // immediately via the per-state host->slot table.
    int32_t inserted = 0;
    int32_t hits = 0;
#if defined(HISPARSE_HOST_OWNED)
    if (useLazyDll) s.hitKeys.clear();
#endif
    for (int32_t i = 0; i < references; ++i) {
        const int32_t host = coldHost[i];
        if (i + 12 < references) {
            const int32_t ahead = coldHost[i + 12];
            s.prefetch(ahead, 1);
#if defined(HISPARSE_HOST_OWNED)
            if (useInverse) inv.prefetch(ahead);
#endif
        }
        bool isNew = false;
        const uint32_t idx = s.unionTable.insert_or_find(host, uint16_t(i), isNew);
        coldIdx[i] = idx;
        if (isNew) {
            ++inserted;
#if defined(HISPARSE_HOST_OWNED)
            if (useInverse) {
                const int16_t slot = inv.find(host);
                if (slot >= 0 && slot < hot) {
                    s.unionTable.set_at(idx, uint16_t(kSlotBit | slot));
                    if (!s.hitFlag[size_t(slot)]) {
                        s.hitFlag[size_t(slot)] = 1;
                        ++hits;
                        if (useLazyDll) {
                            s.hitKeys.push_back((uint64_t(lruNodes[slot].order) << 16) | uint16_t(slot));
                        }
                    }
                }
            }
#endif
        }
    }

    int32_t error = 0;
    const int32_t misses = inserted - hits;

#if defined(HISPARSE_HOST_OWNED)
    if (useLazyDll) {
        // Steady-state lazy DLL LRU: O(misses + hits log hits), zero per-step
        // `lru[hot]` scans and zero `memset(hot)`.
        if (misses > 0) {
            if (int32_t(s.victimBuf.size()) < misses) s.victimBuf.resize(size_t(misses));
            int32_t collected = 0;
            for (int16_t cur = lruMeta->head; cur >= 0 && collected < misses; cur = lruNodes[cur].next) {
                if (!s.hitFlag[size_t(cur)]) {
                    s.victimBuf[collected++] = cur;
                }
            }
        }
        if (hits > 1) {
            std::sort(s.hitKeys.begin(), s.hitKeys.end());
        }
        // Clear only the hitFlag entries touched by this group.
        for (const uint64_t key : s.hitKeys) {
            s.hitFlag[size_t(key & 0xFFFFu)] = 0;
        }
    } else if (useInverse) {
        // Steady-state eager LRU: single-pass in-place compaction on `lru`
        // without `perm[hot]`.  Clear only touched hitFlag slots below.
        if (int32_t(s.victimBuf.size()) < misses) s.victimBuf.resize(size_t(misses));
        if (int32_t(s.hitBuf.size()) < hits) s.hitBuf.resize(size_t(hits));
        int32_t nonHits = 0;
        int32_t w = 0;
        int32_t hIdx = 0;
        for (int32_t p = 0; p < hot; ++p) {
            const int32_t slot = lru[p];
            if (slot < 0 || slot >= hot) {
                error = -1;
                break;
            }
            if (s.hitFlag[size_t(slot)]) {
                s.hitFlag[size_t(slot)] = 0;
                s.hitBuf[hIdx++] = int16_t(slot);
            } else if (nonHits < misses) {
                s.victimBuf[nonHits++] = int16_t(slot);
            } else {
                lru[w++] = int16_t(slot);
            }
        }
        if (error != 0) {
            for (int32_t p = 0; p < hot; ++p) s.hitFlag[size_t(p)] = 0;
        }
    } else
#endif
    {
        if (s.perm.size() != size_t(hot)) s.perm.assign(size_t(hot), 0);
        int16_t *perm = s.perm.data();
        int32_t evictable = 0;
        int32_t plainHits = 0;
        for (int32_t p = 0; p < hot; ++p) {
            if (p + 16 < hot) {
                const int32_t sa = lru[p + 16];
                if (sa >= 0 && sa < hot) __builtin_prefetch(&tags[sa], 0);
            }
            const int32_t slot = lru[p];
            if (slot < 0 || slot >= hot) {
                error = -1;
                break;
            }
            const int32_t host = tags[slot];
            bool hit = false;
            if (host >= 0 && host < v.hostRows) {
                const uint32_t idx = s.unionTable.slot(host);
                if (s.unionTable.entries[idx].key != 0) {
                    hit = true;
                    const uint16_t want = uint16_t(kSlotBit | slot);
                    const uint16_t cur = s.unionTable.entries[idx].val;
                    if (cur < kSlotBit || cur > want) s.unionTable.set_at(idx, want);
                }
            }
#if defined(HISPARSE_HOST_OWNED)
            if (allowInverse && host >= 0 && host < v.hostRows) inv.set(host, int16_t(slot));
#endif
            perm[hit ? plainHits++ : hot - 1 - evictable++] = int16_t(slot);
        }
        hits = plainHits;
#if defined(HISPARSE_HOST_OWNED)
        if (allowInverse && error == 0 && ready != nullptr) *ready = 1;
#endif
    }

    const int32_t actualMisses = inserted - hits;
    const int32_t *hotRow = v.hotTable + size_t(request) * v.hotBlocks;
    int32_t lastHotBlock = -1;
    int32_t lastHotBase = -1;

    // Emit cold references.  The first occurrence of a miss consumes a victim
    // in exact rank order; later occurrences read the slot directly via coldIdx.
    int32_t rank = 0;
    for (int32_t i = 0; i < references; ++i) {
        const int32_t host = coldHost[i];
        const uint32_t idx = coldIdx[i];
        const uint16_t cur = s.unionTable.entries[idx].val;
        int32_t device = -1;
        if (int32_t(cur) != i) {
            const int32_t slot = int32_t(cur & kSlotLimit);
            const int32_t hb = slot >> v.blockShift;
            if (hb != lastHotBlock) {
                lastHotBlock = hb;
                lastHotBase = hotRow[hb] << v.blockShift;
            }
            device = lastHotBase + (slot & v.blockMask);
        } else {
            const int32_t slot = useInverse ? int32_t(s.victimBuf[rank]) : int32_t(s.perm[hot - 1 - rank]);
            const int32_t hb = slot >> v.blockShift;
            if (hb != lastHotBlock) {
                lastHotBlock = hb;
                lastHotBase = hotRow[hb] << v.blockShift;
            }
            const int32_t addr = lastHotBase + (slot & v.blockMask);
#if defined(HISPARSE_HOST_OWNED)
            if (allowInverse) {
                const int32_t oldHost = tags[slot];
                if (oldHost >= 0 && oldHost < v.hostRows) inv.erase(oldHost);
                inv.set(host, int16_t(slot));
            }
#endif
            s.unionTable.set_at(idx, uint16_t(kSlotBit | slot));
            tags[slot] = host;
            if (v.swapHost) v.swapHost[base0 + rank] = host;
            if (v.swapDevice) v.swapDevice[base0 + rank] = addr;
            ++rank;
            device = addr;
        }
        groupOut[coldRel[i]] = device;
    }

    emit_attention_tail(v, groupOut, first, end, topk);

    for (int32_t row = first; row < end; ++row) {
        int32_t swaps = actualMisses - (row - first) * topk;
        swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
        if (v.swapCounts) v.swapCounts[row] = swaps;
        if (v.errors) {
            int32_t *e = v.errors + size_t(row) * 8;
            for (int32_t i = 0; i < 8; ++i) e[i] = 0;
            if (row == first) {
                e[0] = error;
                e[1] = error ? 0 : references - actualMisses;
                e[2] = error ? 0 : actualMisses;
            }
        }
    }

    // Update LRU state (either lazy DLL in O(misses + hits), eager in-place
    // append, or plain perm write + one-time DLL construction).
#if defined(HISPARSE_HOST_OWNED)
    if (useLazyDll) {
        if (lruMeta->tick > 0xFFFF0000u - uint32_t(actualMisses + hits + 16)) {
            dll_renumber(lruNodes, *lruMeta);
        }
        for (int32_t r = 0; r < actualMisses; ++r) {
            dll_move_to_tail(lruNodes, *lruMeta, s.victimBuf[r]);
        }
        for (const uint64_t key : s.hitKeys) {
            dll_move_to_tail(lruNodes, *lruMeta, int16_t(key & 0xFFFFu));
        }
        lruMeta->dirty = 1;
    } else if (useInverse) {
        if (error == 0) {
            const int32_t remaining = hot - hits - actualMisses;
            if (remaining >= 0) {
                if (actualMisses > 0) {
                    std::memcpy(lru + remaining, s.victimBuf.data(), size_t(actualMisses) * sizeof(int16_t));
                }
                if (hits > 0) {
                    std::memcpy(lru + remaining + actualMisses, s.hitBuf.data(), size_t(hits) * sizeof(int16_t));
                }
            }
        }
    } else
#endif
    {
        const int16_t *perm = s.perm.data();
        const int32_t remaining = hot - hits - actualMisses;
        for (int32_t p = 0; p < hot; ++p) {
            const int32_t source = p < remaining ? hot - 1 - actualMisses - p
                : (p < remaining + actualMisses ? hot - 1 - (p - remaining) : p - remaining - actualMisses);
            lru[p] = perm[source];
        }
#if defined(HISPARSE_HOST_OWNED)
        if (allowInverse && lazyLru && error == 0 && lruNodes != nullptr && lruMeta != nullptr) {
            dll_build_from_lru(lruNodes, *lruMeta, lru, hot);
        }
#endif
    }
}

static int resolve_impl(
    const int32_t *logical, const int32_t *requests, const int32_t *states,
    const int32_t *source, const int32_t *resident, const int32_t *hotTable,
    int32_t *tags, int16_t *lru,
    int32_t *output, int32_t *attention, int32_t *resolved, int32_t *counts,
    int32_t *swapHost, int32_t *swapDevice, int32_t *swapCounts, int32_t *errors,
    int32_t rows, int32_t topk, int32_t hot, int32_t hostRows, int32_t nStates,
    int32_t nRequests, int32_t cols, int32_t block, int32_t hotBlocks,
    int32_t gap, int32_t nullBlock, int32_t compact, int32_t attentionCapacity,
    int32_t attentionStride, int32_t validRows, int32_t threads, int32_t stateEpoch,
    int32_t lazyLru)
{
    if (block <= 0 || (block & (block - 1)) != 0) return -2;
    if (hostRows <= 0 || hot <= 0 || topk <= 0 || rows <= 0) return -3;
    if (hot >= kSlotLimit) return -4;
    if (int64_t(rows / std::max(1, nRequests)) * topk > kSlotLimit) return -5;
    if (compact && attentionCapacity <= 0) return -6;
    if (output == nullptr && attention == nullptr) return -7;

    View v{};
    v.logical = logical;
    v.requests = requests;
    v.states = states;
    v.source = source;
    v.resident = resident;
    v.hotTable = hotTable;
    v.tags = tags;
    v.lru = lru;
    v.output = output;
    v.attention = attention;
    v.resolved = resolved;
    v.counts = counts;
    v.swapHost = swapHost;
    v.swapDevice = swapDevice;
    v.swapCounts = swapCounts;
    v.errors = errors;
    v.rows = rows;
    v.topk = topk;
    v.hot = hot;
    v.hostRows = hostRows;
    v.nStates = nStates;
    v.nRequests = nRequests;
    v.cols = cols;
    v.block = block;
    v.hotBlocks = hotBlocks;
    v.gap = gap;
    v.nullBlock = nullBlock;
    v.compact = compact;
    v.attentionCapacity = attentionCapacity;
    v.attentionStride = attentionStride > 0 ? attentionStride : topk;
    v.validRows = validRows > 0 ? validRows : rows;
    v.blockShift = __builtin_ctz(uint32_t(block));
    v.blockMask = block - 1;

    std::vector<std::pair<int32_t, int32_t>> groups;
    groups.reserve(size_t(std::max(1, nRequests)));
    for (int32_t row = 0; row < rows; ++row) {
        if (row == 0 || requests[row] != requests[row - 1]) groups.push_back({row, row});
        groups.back().second = row + 1;
    }

    // Per-thread scratch, not a process-wide vector indexed by team member: two
    // index groups resolve concurrently on their own streams, and two OpenMP
    // teams would otherwise index the same entries.
    thread_local Scratch scratch;
    const int32_t nThreads = std::min<int32_t>(std::max(1, threads), int32_t(groups.size()));

#if defined(HISPARSE_HOST_OWNED)
    const bool allowInverse = (stateEpoch > 0);
    const bool useLazy = (allowInverse && lazyLru != 0);
    InvState &inv = inv_state(tags);
    if (inv.nStates != nStates || inv.hot != hot) {
        const uint32_t capacity = next_pow2(uint32_t(std::max(64, 2 * hot)));
        inv.tableCap = capacity;
        inv.slotData.assign(size_t(nStates) * size_t(capacity), SlotEntry{0, -1, 0});
        advise_hugepage(inv.slotData.data(), inv.slotData.size() * sizeof(SlotEntry));
        inv.lruNodes.assign(size_t(nStates) * size_t(hot), LruNode{-1, -1, 0});
        advise_hugepage(inv.lruNodes.data(), inv.lruNodes.size() * sizeof(LruNode));
        inv.lruMeta.assign(size_t(nStates), LruMeta{});
        inv.ready.assign(size_t(nStates), 0);
        inv.stale.assign(size_t(nStates), 0);
        inv.nStates = nStates;
        inv.hot = hot;
        inv.epochApplied = stateEpoch;
    }
    if (stateEpoch <= 0) {
        for (int32_t st = 0; st < nStates; ++st) {
            if (inv.lruMeta[size_t(st)].dirty) {
                dll_flush_state(
                    inv.lruNodes.data() + size_t(st) * size_t(hot),
                    inv.lruMeta[size_t(st)],
                    lru + size_t(st) * size_t(hot),
                    hot);
            }
            inv.lruMeta[size_t(st)].valid = 0;
            inv.lruMeta[size_t(st)].dirty = 0;
        }
        std::fill(inv.ready.begin(), inv.ready.end(), 0);
        inv.epochApplied = 0;
    } else if (stateEpoch != inv.epochApplied) {
        std::fill(inv.ready.begin(), inv.ready.end(), 0);
        std::fill(inv.stale.begin(), inv.stale.end(), 1);
        for (auto &m : inv.lruMeta) {
            m.valid = 0;
            m.dirty = 0;
        }
        inv.epochApplied = stateEpoch;
    } else if (!useLazy) {
        // Switching from lazy DLL to eager `hisparse_host_resolve` on the same
        // epoch: flush any dirty DLL state back to `lru` before proceeding.
        for (int32_t st = 0; st < nStates; ++st) {
            if (inv.lruMeta[size_t(st)].dirty) {
                dll_flush_state(
                    inv.lruNodes.data() + size_t(st) * size_t(hot),
                    inv.lruMeta[size_t(st)],
                    lru + size_t(st) * size_t(hot),
                    hot);
                inv.lruMeta[size_t(st)].valid = 0;
            }
        }
    }
    auto group_state = [&](int32_t first) -> int32_t {
        const int32_t req = requests[first];
        return (req >= 0 && req < nStates) ? states[req] : -1;
    };
#endif

    auto run_group = [&](int32_t first, int32_t end, Scratch &s) {
#if defined(HISPARSE_HOST_OWNED)
        const int32_t st = group_state(first);
        if (st >= 0 && st < nStates) {
            resolve_group(
                v, first, end, s,
                inv.table_view(st),
                &inv.ready[size_t(st)],
                &inv.stale[size_t(st)],
                inv.lruNodes.data() + size_t(st) * size_t(hot),
                &inv.lruMeta[size_t(st)],
                allowInverse,
                useLazy);
        } else {
            resolve_group(v, first, end, s, SlotTableView{}, nullptr, nullptr, nullptr, nullptr, false, false);
        }
#else
        resolve_group(v, first, end, s, SlotTableView{}, nullptr, nullptr, nullptr, nullptr, false, false);
#endif
    };

    if (nThreads <= 1) {
        for (auto &g : groups) run_group(g.first, g.second, scratch);
        return 0;
    }
#if defined(_OPENMP)
    // proc_bind(close) keeps the team on one NUMA node.  Guided scheduling
    // batches early chunks for cache locality and low atomic overhead while
    // still balancing tail latency across cores.
    #pragma omp parallel for num_threads(nThreads) schedule(guided) proc_bind(close)
    for (int32_t i = 0; i < int32_t(groups.size()); ++i) {
        run_group(groups[i].first, groups[i].second, scratch);
    }
#else
    std::vector<std::thread> pool;
    for (int32_t t = 0; t < nThreads; ++t) {
        const size_t lo = groups.size() * size_t(t) / size_t(nThreads);
        const size_t hi = groups.size() * size_t(t + 1) / size_t(nThreads);
        if (lo >= hi) continue;
        pool.emplace_back([&, lo, hi]() {
            thread_local Scratch local;
            for (size_t i = lo; i < hi; ++i) {
                run_group(groups[i].first, groups[i].second, local);
            }
        });
    }
    for (auto &th : pool) th.join();
#endif
    return 0;
}

}  // namespace

extern "C" int hisparse_host_resolve(
    const int32_t *logical, const int32_t *requests, const int32_t *states,
    const int32_t *source, const int32_t *resident, const int32_t *hotTable,
    int32_t *tags, int16_t *lru,
    int32_t *output, int32_t *attention, int32_t *resolved, int32_t *counts,
    int32_t *swapHost, int32_t *swapDevice, int32_t *swapCounts, int32_t *errors,
    int32_t rows, int32_t topk, int32_t hot, int32_t hostRows, int32_t nStates,
    int32_t nRequests, int32_t cols, int32_t block, int32_t hotBlocks,
    int32_t gap, int32_t nullBlock, int32_t compact, int32_t attentionCapacity,
    int32_t attentionStride, int32_t validRows, int32_t threads, int32_t stateEpoch)
{
    return resolve_impl(
        logical, requests, states, source, resident, hotTable, tags, lru,
        output, attention, resolved, counts, swapHost, swapDevice, swapCounts, errors,
        rows, topk, hot, hostRows, nStates, nRequests, cols, block, hotBlocks,
        gap, nullBlock, compact, attentionCapacity, attentionStride, validRows,
        threads, stateEpoch, /*lazyLru=*/0);
}

extern "C" int hisparse_host_resolve_ex(
    const int32_t *logical, const int32_t *requests, const int32_t *states,
    const int32_t *source, const int32_t *resident, const int32_t *hotTable,
    int32_t *tags, int16_t *lru,
    int32_t *output, int32_t *attention, int32_t *resolved, int32_t *counts,
    int32_t *swapHost, int32_t *swapDevice, int32_t *swapCounts, int32_t *errors,
    int32_t rows, int32_t topk, int32_t hot, int32_t hostRows, int32_t nStates,
    int32_t nRequests, int32_t cols, int32_t block, int32_t hotBlocks,
    int32_t gap, int32_t nullBlock, int32_t compact, int32_t attentionCapacity,
    int32_t attentionStride, int32_t validRows, int32_t threads, int32_t stateEpoch,
    int32_t lazyLru)
{
    return resolve_impl(
        logical, requests, states, source, resident, hotTable, tags, lru,
        output, attention, resolved, counts, swapHost, swapDevice, swapCounts, errors,
        rows, topk, hot, hostRows, nStates, nRequests, cols, block, hotBlocks,
        gap, nullBlock, compact, attentionCapacity, attentionStride, validRows,
        threads, stateEpoch, lazyLru);
}

extern "C" void hisparse_host_flush_lru(const int32_t *tags, int16_t *lru, int32_t nStates, int32_t hot)
{
#if defined(HISPARSE_HOST_OWNED)
    if (tags == nullptr || lru == nullptr || nStates <= 0 || hot <= 0) return;
    InvState *invPtr = nullptr;
    {
        std::lock_guard<std::mutex> lock(inv_map_mutex());
        auto &states = inv_state_map();
        auto it = states.find(tags);
        if (it == states.end()) return;
        invPtr = it->second.get();
    }
    InvState &inv = *invPtr;
    if (inv.nStates != nStates || inv.hot != hot) return;
    for (int32_t st = 0; st < nStates; ++st) {
        if (inv.lruMeta[size_t(st)].dirty) {
            dll_flush_state(
                inv.lruNodes.data() + size_t(st) * size_t(hot),
                inv.lruMeta[size_t(st)],
                lru + size_t(st) * size_t(hot),
                hot);
        }
    }
#else
    (void)tags;
    (void)lru;
    (void)nStates;
    (void)hot;
#endif
}

// ---------------------------------------------------------------------------
// Graph-capturable enqueue API.
//
// The Python side owns pinned host buffers and a persistent handle.  Each
// call enqueues D2H copies, aclrtLaunchHostFunc and H2D copies on the caller's
// ACL stream.  When the stream is capturing, these become graph nodes; on
// replay the host callback runs again with the freshly copied inputs.
// ---------------------------------------------------------------------------
struct HostCopyDesc {
    uint64_t dev;
    uint64_t host;
    uint64_t bytes;
};

struct HostResolveHandle {
    const int32_t *logical;
    const int32_t *requests;
    const int32_t *states;
    const int32_t *source;
    const int32_t *resident;
    const int32_t *hotTable;
    int32_t *tags;
    int16_t *lru;
    int32_t *output;
    int32_t *attention;
    int32_t *resolved;
    int32_t *counts;
    int32_t *swapHost;
    int32_t *swapDevice;
    int32_t *swapCounts;
    int32_t *errors;
    int32_t *validRowsPtr;
    const int32_t *stateEpochPtr;
    int32_t rows, topk, hot, hostRows, nStates, nRequests, cols, block, hotBlocks;
    int32_t gap, nullBlock, compact, attentionCapacity, attentionStride, threads;
};

static void host_enqueue_cb(void *p)
{
    HostResolveHandle *h = static_cast<HostResolveHandle *>(p);
    const int32_t validRows = h->validRowsPtr != nullptr ? *h->validRowsPtr : h->rows;
    // Read the live epoch every replay: the caller bumps it whenever the device
    // resolver has written `dgi`/`lru` since the last host call.
    const int32_t stateEpoch = h->stateEpochPtr != nullptr ? *h->stateEpochPtr : 0;
    resolve_impl(
        h->logical, h->requests, h->states, h->source, h->resident, h->hotTable,
        h->tags, h->lru, h->output, h->attention, h->resolved, h->counts,
        h->swapHost, h->swapDevice, h->swapCounts, h->errors,
        h->rows, h->topk, h->hot, h->hostRows, h->nStates, h->nRequests, h->cols,
        h->block, h->hotBlocks, h->gap, h->nullBlock, h->compact,
        h->attentionCapacity, h->attentionStride, validRows, h->threads, stateEpoch,
        /*lazyLru=*/1);
}

extern "C" HostResolveHandle *hisparse_host_handle_create()
{
    return new HostResolveHandle{};
}

extern "C" void hisparse_host_handle_destroy(HostResolveHandle *h)
{
    delete h;
}

extern "C" void hisparse_host_handle_set(
    HostResolveHandle *h,
    const int32_t *logical, const int32_t *requests, const int32_t *states,
    const int32_t *source, const int32_t *resident, const int32_t *hotTable,
    int32_t *tags, int16_t *lru,
    int32_t *output, int32_t *attention, int32_t *resolved, int32_t *counts,
    int32_t *swapHost, int32_t *swapDevice, int32_t *swapCounts, int32_t *errors,
    int32_t *validRowsPtr, const int32_t *stateEpochPtr,
    int32_t rows, int32_t topk, int32_t hot, int32_t hostRows, int32_t nStates,
    int32_t nRequests, int32_t cols, int32_t block, int32_t hotBlocks,
    int32_t gap, int32_t nullBlock, int32_t compact, int32_t attentionCapacity,
    int32_t attentionStride, int32_t threads)
{
    h->logical = logical; h->requests = requests; h->states = states;
    h->source = source; h->resident = resident; h->hotTable = hotTable;
    h->tags = tags; h->lru = lru; h->output = output; h->attention = attention;
    h->resolved = resolved; h->counts = counts;
    h->swapHost = swapHost; h->swapDevice = swapDevice; h->swapCounts = swapCounts;
    h->errors = errors; h->validRowsPtr = validRowsPtr;
    h->stateEpochPtr = stateEpochPtr;
    h->rows = rows; h->topk = topk; h->hot = hot; h->hostRows = hostRows;
    h->nStates = nStates; h->nRequests = nRequests; h->cols = cols;
    h->block = block; h->hotBlocks = hotBlocks; h->gap = gap;
    h->nullBlock = nullBlock; h->compact = compact;
    h->attentionCapacity = attentionCapacity; h->attentionStride = attentionStride;
    h->threads = threads;
}

extern "C" int hisparse_host_enqueue(
    HostResolveHandle *h, uint64_t stream,
    const HostCopyDesc *d2h, int32_t nD2H,
    const HostCopyDesc *h2d, int32_t nH2D)
{
    aclrtStream s = reinterpret_cast<aclrtStream>(stream);
    for (int32_t i = 0; i < nD2H; ++i) {
        aclError e = aclrtMemcpyAsync(reinterpret_cast<void *>(d2h[i].host), d2h[i].bytes,
                                      reinterpret_cast<const void *>(d2h[i].dev), d2h[i].bytes,
                                      ACL_MEMCPY_DEVICE_TO_HOST, s);
        if (e != ACL_SUCCESS) return int(e);
    }
    aclError e = aclrtLaunchHostFunc(s, host_enqueue_cb, h);
    if (e != ACL_SUCCESS) return int(e);
    for (int32_t i = 0; i < nH2D; ++i) {
        e = aclrtMemcpyAsync(reinterpret_cast<void *>(h2d[i].dev), h2d[i].bytes,
                             reinterpret_cast<const void *>(h2d[i].host), h2d[i].bytes,
                             ACL_MEMCPY_HOST_TO_DEVICE, s);
        if (e != ACL_SUCCESS) return int(e);
    }
    return 0;
}
