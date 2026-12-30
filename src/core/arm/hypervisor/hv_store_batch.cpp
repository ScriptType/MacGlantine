// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>

#include <fmt/format.h>

#include "common/logging.h"
#include "core/arm/hypervisor/hv_store_batch.h"
#include "core/arm/hypervisor/hv_vm.h"
#include "core/memory.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "video_core/nx2_gate_diag.h"

namespace Core::Hv::StoreBatch {
namespace {

constexpr u64 PageSize = 0x1000;
constexpr u64 PageMask = PageSize - 1;
/// GPUDirtyMemoryManager::Collect takes ranges within one 2 KiB half page.
constexpr u64 CollectSpan = 0x800;
/// A page of a memset loop is 768 instructions, of a memcpy loop 640.
constexpr u64 MaxSteps = 2048;

// The guest SDK's memset and __memcpy_aarch64 (Ocarina of Time: sdk+0x78f300 and sdk+0x7bcdc0),
// whole. A fault inside either is recognised by these words around the faulting PC.
constexpr u32 MemsetWords[] = {
    0xb40006c2, 0x8b020008, 0x39000001, 0x381ff101, 0xf1000c5f, 0x54000623,
    0x39000401, 0x39000801, 0x381fe101, 0x381fd101, 0xf1001c5f, 0x54000563,
    0x39000c01, 0x381fc101, 0xf100245f, 0x540004e3, 0x4b0003e8, 0x3200c3eb,
    0x92400509, 0x8b090008, 0xcb090049, 0x927ef52a, 0x12001c29, 0x1b0b7d29,
    0x8b0a010b, 0xb9000109, 0xb81fc169, 0xf100255f, 0x54000343, 0x2900a509,
    0x293ea569, 0xf100655f, 0x540002c3, 0x2901a509, 0x2902a509, 0x293ca569,
    0x293da569, 0x927e010b, 0xb27d056b, 0xcb0b014a, 0xf100815f, 0x540001a3,
    0xaa098129, 0x8b0b0108, 0xd503201f, 0xd503201f, 0xd503201f, 0xd503201f,
    0xa9002509, 0xa9012509, 0xd100814a, 0x91008108, 0xf1007d5f, 0x54ffff68,
    0xd65f03c0,
};
constexpr u32 MemcpyWords[] = {
    0x8b020024, 0x8b020005, 0xf102005f, 0x540007a8, 0xf100805f, 0x540003e8,
    0xf100405f, 0x540000c3, 0xa9401c26, 0xa97f348c, 0xa9001c06, 0xa93f34ac,
    0xd65f03c0, 0x361800e2, 0xf9400026, 0xf85f8087, 0xf9000006, 0xf81f80a7,
    0xd65f03c0, 0xd503201f, 0x361000c2, 0xb9400026, 0xb85fc088, 0xb9000006,
    0xb81fc0a8, 0xd65f03c0, 0xb4000102, 0xd341fc4e, 0x39400026, 0x385ff08a,
    0x386e6828, 0x39000006, 0x382e6808, 0x381ff0aa, 0xd65f03c0, 0xd503201f,
    0xa9401c26, 0xa9412428, 0xa97e2c8a, 0xa97f348c, 0xf101005f, 0x540000e8,
    0xa9001c06, 0xa9012408, 0xa93e2caa, 0xa93f34ac, 0xd65f03c0, 0xd503201f,
    0xa9423c2e, 0xa9434430, 0xf101805f, 0x540000a9, 0xa97c0c82, 0xa97d1081,
    0xa93c0ca2, 0xa93d10a1, 0xa9001c06, 0xa9012408, 0xa9023c0e, 0xa9034410,
    0xa93e2caa, 0xa93f34ac, 0xd65f03c0, 0xd503201f, 0xcb01000e, 0xb4fffc2e,
    0xeb0201df, 0x540004a3, 0xa940342c, 0x92400c0e, 0x927cec03, 0xcb0e0021,
    0x8b0e0042, 0xa9411c26, 0xa900340c, 0xa9422428, 0xa9432c2a, 0xa9c4342c,
    0xf1024042, 0x54000169, 0xa9011c66, 0xa9411c26, 0xa9022468, 0xa9422428,
    0xa9032c6a, 0xa9432c2a, 0xa984346c, 0xa9c4342c, 0xf1010042, 0x54fffee8,
    0xa97c3c8e, 0xa9011c66, 0xa97d1c86, 0xa9022468, 0xa97e2488, 0xa9032c6a,
    0xa97f2c8a, 0xa904346c, 0xa93c3cae, 0xa93d1ca6, 0xa93e24a8, 0xa93f2caa,
    0xd65f03c0, 0xd503201f, 0xa97f348c, 0x92400cae, 0xcb0e0084, 0xcb0e0042,
    0xa97f1c86, 0xa93f34ac, 0xa97e2488, 0xa97d2c8a, 0xa9fc348c, 0xcb0e00a5,
    0xf1020042, 0x54000169, 0xa93f1ca6, 0xa97f1c86, 0xa93e24a8, 0xa97e2488,
    0xa93d2caa, 0xa97d2c8a, 0xa9bc34ac, 0xa9fc348c, 0xf1010042, 0x54fffee8,
    0xa9430c22, 0xa93f1ca6, 0xa9421c26, 0xa93e24a8, 0xa9412428, 0xa93d2caa,
    0xa9402c2a, 0xa93c34ac, 0xa9030c02, 0xa9021c06, 0xa9012408, 0xa9002c0a,
    0xd65f03c0,
};
constexpr std::span<const u32> Patterns[] = {MemsetWords, MemcpyWords};

bool CodeMatches(Memory::Memory& memory, u64 base, std::span<const u32> words) {
    const u64 size = words.size_bytes();
    const auto* expected = reinterpret_cast<const u8*>(words.data());
    for (u64 done = 0; done < size;) {
        const u64 address = base + done;
        const u64 chunk = std::min(size - done, PageSize - (address & PageMask));
        const u8* code = memory.GetPointerSilent(address);
        if (code == nullptr || std::memcmp(code, expected + done, chunk) != 0) {
            return false;
        }
        done += chunk;
    }
    return true;
}

u64 Bits(u32 insn, u32 hi, u32 lo) {
    return (insn >> lo) & ((1U << (hi - lo + 1)) - 1);
}

u64 SignExtend(u64 value, u32 bits) {
    const u64 sign = u64{1} << (bits - 1);
    return (value ^ sign) - sign;
}

u64 Truncate(u64 value, bool is64) {
    return is64 ? value : static_cast<u32>(value);
}

u32 Nzcv(bool n, bool z, bool c, bool v) {
    return (u32{n} << 31) | (u32{z} << 30) | (u32{c} << 29) | (u32{v} << 28);
}

u64 AddWithCarry(u64 a, u64 b, u64 carry, bool is64, u32& nzcv) {
    if (is64) {
        const unsigned __int128 sum = static_cast<unsigned __int128>(a) + b + carry;
        const u64 result = static_cast<u64>(sum);
        nzcv = Nzcv(result >> 63, result == 0, (sum >> 64) != 0,
                    ((~(a ^ b) & (a ^ result)) >> 63) != 0);
        return result;
    }
    const u64 a32 = static_cast<u32>(a);
    const u64 b32 = static_cast<u32>(b);
    const u64 sum = a32 + b32 + carry;
    const u64 result = static_cast<u32>(sum);
    nzcv = Nzcv((result >> 31) & 1, result == 0, (sum >> 32) != 0,
                (((~(a32 ^ b32) & (a32 ^ result)) >> 31) & 1) != 0);
    return result;
}

u64 ShiftRegister(u64 value, u32 type, u32 amount, bool is64) {
    const u32 width = is64 ? 64 : 32;
    value = Truncate(value, is64);
    if (amount == 0) {
        return value;
    }
    switch (type) {
    case 0:
        return Truncate(value << amount, is64);
    case 1:
        return value >> amount;
    case 2:
        return is64 ? static_cast<u64>(static_cast<s64>(value) >> amount)
                    : static_cast<u32>(static_cast<s32>(static_cast<u32>(value)) >> amount);
    default:
        return Truncate((value >> amount) | (value << (width - amount)), is64);
    }
}

/// The bitmask immediate of AND/ORR/EOR/ANDS (immediate); 0 if the encoding is reserved.
u64 DecodeBitMasks(u32 n, u32 imms, u32 immr, bool is64) {
    const u32 combined = (n << 6) | (~imms & 0x3F);
    if (combined == 0) {
        return 0;
    }
    const u32 len = 31 - static_cast<u32>(std::countl_zero(combined));
    if (len < 1) {
        return 0;
    }
    const u32 esize = 1U << len;
    const u32 levels = esize - 1;
    const u32 s = imms & levels;
    const u32 r = immr & levels;
    if (s == levels) {
        return 0;
    }
    const u64 element_mask = esize == 64 ? ~u64{0} : (u64{1} << esize) - 1;
    const u64 welem = (u64{1} << (s + 1)) - 1;
    const u64 rotated =
        r == 0 ? welem : ((welem >> r) | (welem << (esize - r))) & element_mask;
    u64 result = 0;
    for (u32 i = 0; i < (is64 ? 64U : 32U); i += esize) {
        result |= rotated << i;
    }
    return result;
}

bool ConditionHolds(u32 cond, u32 nzcv) {
    const bool n = (nzcv >> 31) & 1;
    const bool z = (nzcv >> 30) & 1;
    const bool c = (nzcv >> 29) & 1;
    const bool v = (nzcv >> 28) & 1;
    bool result{};
    switch (cond >> 1) {
    case 0:
        result = z;
        break;
    case 1:
        result = c;
        break;
    case 2:
        result = n;
        break;
    case 3:
        result = v;
        break;
    case 4:
        result = c && !z;
        break;
    case 5:
        result = n == v;
        break;
    case 6:
        result = n == v && !z;
        break;
    default:
        return true;
    }
    return (cond & 1) != 0 ? !result : result;
}

/// The bytes a batch stored into its page, and which ones.
struct Overlay {
    std::array<u8, PageSize> data;
    std::array<u64, PageSize / 64> dirty{};
    u64 lo{PageSize};
    u64 hi{0};

    bool IsDirty(u64 offset) const {
        return ((dirty[offset >> 6] >> (offset & 63)) & 1) != 0;
    }
    void Put(u64 offset, const u8* bytes, u64 size) {
        std::memcpy(data.data() + offset, bytes, size);
        for (u64 i = offset; i < offset + size; ++i) {
            dirty[i >> 6] |= u64{1} << (i & 63);
        }
        lo = std::min(lo, offset);
        hi = std::max(hi, offset + size);
    }
    /// Calls f(begin, end) for every maximal run of stored bytes.
    template <typename F>
    void ForEachRun(F&& f) const {
        u64 offset = lo;
        while (offset < hi) {
            const u64 set = dirty[offset >> 6] >> (offset & 63);
            if (set == 0) {
                offset = ((offset >> 6) + 1) << 6;
                continue;
            }
            offset += static_cast<u64>(std::countr_zero(set));
            if (offset >= hi) {
                break;
            }
            const u64 begin = offset;
            while (offset < hi) {
                const u64 clear = ~dirty[offset >> 6] >> (offset & 63);
                if (clear == 0) {
                    offset = ((offset >> 6) + 1) << 6;
                    continue;
                }
                offset += static_cast<u64>(std::countr_zero(clear));
                break;
            }
            offset = std::min(offset, hi);
            f(begin, offset);
        }
    }
    bool SameStores(const Overlay& other) const {
        if (dirty != other.dirty) {
            return false;
        }
        bool same = true;
        ForEachRun([&](u64 begin, u64 end) {
            same = same && std::memcmp(data.data() + begin, other.data.data() + begin,
                                       end - begin) == 0;
        });
        return same;
    }
};

/// The bytes a straight-line run stored, per page.
struct PageStores {
    static constexpr size_t MaxPages = 4;
    std::array<u64, MaxPages> pages{};
    std::array<Overlay, MaxPages> overlays;
    size_t count{};

    /// Stores `size` bytes at `address` (at most two pages); false if more than MaxPages pages
    /// would hold stores (nothing stored then).
    bool Put(u64 address, const u8* bytes, u64 size) {
        const u64 first = address & ~PageMask;
        const u64 last = (address + size - 1) & ~PageMask;
        const size_t added = (Slot(first, false) == nullptr ? 1 : 0) +
                             (last != first && Slot(last, false) == nullptr ? 1 : 0);
        if (count + added > MaxPages) {
            return false;
        }
        for (u64 done = 0; done < size;) {
            const u64 at = address + done;
            const u64 chunk = std::min(size - done, PageSize - (at & PageMask));
            Slot(at & ~PageMask, true)->Put(at & PageMask, bytes + done, chunk);
            done += chunk;
        }
        return true;
    }
    Overlay* Slot(u64 page, bool add) {
        for (size_t i = 0; i < count; ++i) {
            if (pages[i] == page) {
                return &overlays[i];
            }
        }
        if (!add || count == MaxPages) {
            return nullptr;
        }
        pages[count] = page;
        overlays[count] = Overlay{};
        return &overlays[count++];
    }
    bool SameStores(PageStores& other) {
        if (count != other.count) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            const Overlay* theirs = other.Slot(pages[i], false);
            if (theirs == nullptr || !overlays[i].SameStores(*theirs)) {
                return false;
            }
        }
        return true;
    }
    std::string Describe() const {
        std::string text;
        for (size_t i = 0; i < count; ++i) {
            overlays[i].ForEachRun([&](u64 begin, u64 end) {
                text += fmt::format(" [{:#x},{:#x})", pages[i] + begin, pages[i] + end);
            });
        }
        return text;
    }
};

/// The stores of a straight-line run in program order, each at most 8 bytes: applied one by one
/// with naturally sized writes, so aligned stores stay single-copy atomic and stores through
/// aliased pages land in program order.
struct StoreLog {
    struct Record {
        u64 address;
        u64 value;
        u8 size;
    };
    std::array<Record, 128> records;
    size_t count{};

    /// Adds `size` bytes as accesses of `unit` bytes (a register of a pair; 8 for Q registers:
    /// two single-copy atomic 64-bit accesses). False if the log is full (nothing added then).
    bool Add(u64 address, const u8* bytes, u64 size, u64 unit) {
        unit = std::min<u64>(unit, 8);
        const u64 parts = size / unit;
        if (count + parts > records.size()) {
            return false;
        }
        for (u64 part = 0; part < parts; ++part) {
            const u64 part_size = unit;
            Record& record = records[count++];
            record.address = address + part * part_size;
            record.size = static_cast<u8>(part_size);
            record.value = 0;
            std::memcpy(&record.value, bytes + part * part_size, part_size);
        }
        return true;
    }
    /// The final bytes per page, for the cross-check (false: more pages than PageStores holds).
    bool Collect(PageStores& out) const {
        for (size_t i = 0; i < count; ++i) {
            if (!out.Put(records[i].address, reinterpret_cast<const u8*>(&records[i].value),
                         records[i].size)) {
                return false;
            }
        }
        return true;
    }
};

/// Guest memory as a native load sees it: the backing of readable pages, with the batch's own
/// stores into its page on top.
class Reader {
public:
    Reader(u64 page, const Overlay& overlay) : m_page{page}, m_overlay{overlay} {}

    bool Read(u64 address, u64 size, u8* out) {
        for (u64 done = 0; done < size;) {
            const u64 at = address + done;
            const u64 page = at & ~PageMask;
            const u64 offset = at & PageMask;
            const u64 chunk = std::min(size - done, PageSize - offset);
            const u8* source = Source(page);
            if (source == nullptr) {
                return false;
            }
            std::memcpy(out + done, source + offset, chunk);
            if (page == m_page) {
                for (u64 i = 0; i < chunk; ++i) {
                    if (m_overlay.IsDirty(offset + i)) {
                        out[done + i] = m_overlay.data[offset + i];
                    }
                }
            }
            done += chunk;
        }
        return true;
    }

private:
    const u8* Source(u64 page) {
        for (const auto& entry : m_sources) {
            if (entry.page == page) {
                return entry.pointer;
            }
        }
        auto& vm = Vm::Get();
        const auto state = vm.Query(page);
        const u8* pointer =
            state.mapped && state.readable ? vm.BackingPointer(state.paddr, PageSize) : nullptr;
        m_sources[m_next] = {page, pointer};
        m_next = (m_next + 1) % m_sources.size();
        return pointer;
    }

    struct SourcePage {
        u64 page{~u64{0}};
        const u8* pointer{};
    };
    u64 m_page;
    const Overlay& m_overlay;
    std::array<SourcePage, 2> m_sources{};
    size_t m_next{};
};

/// Runs recognised code instruction by instruction on a copy of the state. Stops before an
/// instruction it does not handle, a store outside the page, a load from a page the guest could
/// not read natively, a return or a branch out of the code.
class Executor {
public:
    Executor(State& state, u64 page, u64 code_base, std::span<const u32> code)
        : m_state{state}, m_page{page}, m_code_base{code_base}, m_code{code},
          m_reader{page, overlay} {}

    u64 Run() {
        u64 steps = 0;
        while (steps < MaxSteps) {
            const u64 pc = m_state.pc;
            if (pc < m_code_base || pc - m_code_base >= m_code.size_bytes() || (pc & 3) != 0) {
                break;
            }
            if (!Step(m_code[(pc - m_code_base) / 4])) {
                break;
            }
            ++steps;
        }
        return steps;
    }

    Overlay overlay;

private:
    u64 X(u64 r) const {
        return r == 31 ? 0 : m_state.x[r];
    }
    void SetX(u64 r, u64 value) {
        if (r != 31) {
            m_state.x[r] = value;
        }
    }
    void Next() {
        m_state.pc += 4;
    }
    void Branch(bool taken, u64 offset) {
        m_state.pc = taken ? m_state.pc + offset : m_state.pc + 4;
    }

    bool Store(u64 address, const u8* bytes, u64 size) {
        if ((address & ~PageMask) != m_page || address + size < address ||
            ((address + size - 1) & ~PageMask) != m_page) {
            return false;
        }
        overlay.Put(address & PageMask, bytes, size);
        return true;
    }

    bool Step(u32 insn) {
        if (insn == 0xD503201F) { // NOP
            Next();
            return true;
        }
        if ((insn & 0xFF000010) == 0x54000000) { // B.cond
            Branch(ConditionHolds(insn & 0xF, m_state.nzcv), SignExtend(Bits(insn, 23, 5), 19) * 4);
            return true;
        }
        if ((insn & 0x7E000000) == 0x34000000) { // CBZ, CBNZ
            const bool is64 = (insn >> 31) != 0;
            const bool nonzero = ((insn >> 24) & 1) != 0;
            const u64 value = Truncate(X(insn & 31), is64);
            Branch((value != 0) == nonzero, SignExtend(Bits(insn, 23, 5), 19) * 4);
            return true;
        }
        if ((insn & 0x7E000000) == 0x36000000) { // TBZ, TBNZ
            const u64 bit = ((insn >> 31) << 5) | Bits(insn, 23, 19);
            const bool nonzero = ((insn >> 24) & 1) != 0;
            const bool set = ((X(insn & 31) >> bit) & 1) != 0;
            Branch(set == nonzero, SignExtend(Bits(insn, 18, 5), 14) * 4);
            return true;
        }
        if ((insn & 0x1F800000) == 0x11000000) { // ADD, ADDS, SUB, SUBS (immediate)
            const bool is64 = (insn >> 31) != 0;
            const bool sub = ((insn >> 30) & 1) != 0;
            const bool set_flags = ((insn >> 29) & 1) != 0;
            const u64 rn = Bits(insn, 9, 5);
            const u64 rd = Bits(insn, 4, 0);
            if (rn == 31 || (rd == 31 && !set_flags)) {
                return false; // SP
            }
            const u64 imm = Bits(insn, 21, 10) << (((insn >> 22) & 1) != 0 ? 12 : 0);
            u32 nzcv{};
            const u64 result = AddWithCarry(X(rn), sub ? ~imm : imm, sub ? 1 : 0, is64, nzcv);
            SetX(rd, result);
            if (set_flags) {
                m_state.nzcv = nzcv;
            }
            Next();
            return true;
        }
        if ((insn & 0x1F200000) == 0x0B000000) { // ADD, ADDS, SUB, SUBS (shifted register)
            const bool is64 = (insn >> 31) != 0;
            const bool sub = ((insn >> 30) & 1) != 0;
            const bool set_flags = ((insn >> 29) & 1) != 0;
            const u32 shift = static_cast<u32>(Bits(insn, 23, 22));
            const u32 amount = static_cast<u32>(Bits(insn, 15, 10));
            if (shift == 3 || (!is64 && amount >= 32)) {
                return false;
            }
            const u64 operand = ShiftRegister(X(Bits(insn, 20, 16)), shift, amount, is64);
            u32 nzcv{};
            const u64 result =
                AddWithCarry(X(Bits(insn, 9, 5)), sub ? ~operand : operand, sub ? 1 : 0, is64, nzcv);
            SetX(Bits(insn, 4, 0), result);
            if (set_flags) {
                m_state.nzcv = nzcv;
            }
            Next();
            return true;
        }
        if ((insn & 0x1F800000) == 0x12000000) { // AND, ORR, EOR, ANDS (immediate)
            const bool is64 = (insn >> 31) != 0;
            const u32 opc = static_cast<u32>(Bits(insn, 30, 29));
            const u32 n = (insn >> 22) & 1;
            const u64 rd = Bits(insn, 4, 0);
            if ((!is64 && n != 0) || (rd == 31 && opc != 3)) {
                return false;
            }
            const u64 imm = DecodeBitMasks(n, static_cast<u32>(Bits(insn, 15, 10)),
                                           static_cast<u32>(Bits(insn, 21, 16)), is64);
            if (imm == 0) {
                return false;
            }
            Logical(opc, Truncate(X(Bits(insn, 9, 5)), is64), imm, is64, rd);
            Next();
            return true;
        }
        if ((insn & 0x1F000000) == 0x0A000000) { // AND, BIC, ORR, ORN, EOR, EON, ANDS, BICS
            const bool is64 = (insn >> 31) != 0;
            const u32 amount = static_cast<u32>(Bits(insn, 15, 10));
            if (!is64 && amount >= 32) {
                return false;
            }
            u64 operand = ShiftRegister(X(Bits(insn, 20, 16)),
                                        static_cast<u32>(Bits(insn, 23, 22)), amount, is64);
            if (((insn >> 21) & 1) != 0) {
                operand = Truncate(~operand, is64);
            }
            Logical(static_cast<u32>(Bits(insn, 30, 29)), Truncate(X(Bits(insn, 9, 5)), is64),
                    operand, is64, Bits(insn, 4, 0));
            Next();
            return true;
        }
        if ((insn & 0x7FE00000) == 0x1B000000) { // MADD, MSUB
            const bool is64 = (insn >> 31) != 0;
            const u64 product = X(Bits(insn, 9, 5)) * X(Bits(insn, 20, 16));
            const u64 addend = X(Bits(insn, 14, 10));
            const bool subtract = ((insn >> 15) & 1) != 0;
            SetX(Bits(insn, 4, 0), Truncate(subtract ? addend - product : addend + product, is64));
            Next();
            return true;
        }
        if ((insn & 0x3F000000) == 0x39000000) { // LDR, STR (unsigned offset), no SIMD&FP
            const u32 size = static_cast<u32>(Bits(insn, 31, 30));
            return Single(insn, size, X(Bits(insn, 9, 5)) + (Bits(insn, 21, 10) << size), {}, 0);
        }
        if ((insn & 0x3F200000) == 0x38000000) { // LDUR, STUR, LDR, STR (pre/post-index)
            const u32 size = static_cast<u32>(Bits(insn, 31, 30));
            const u64 index = Bits(insn, 11, 10);
            if (index == 2) {
                return false; // unprivileged
            }
            const u64 base = X(Bits(insn, 9, 5));
            const u64 offset = SignExtend(Bits(insn, 20, 12), 9);
            if (index == 0) {
                return Single(insn, size, base + offset, {}, 0);
            }
            return Single(insn, size, index == 1 ? base : base + offset, Bits(insn, 9, 5),
                          base + offset);
        }
        if ((insn & 0x3F200C00) == 0x38200800) { // LDR, STR (register, LSL)
            const u32 size = static_cast<u32>(Bits(insn, 31, 30));
            if (Bits(insn, 15, 13) != 3) {
                return false;
            }
            const u32 shift = ((insn >> 12) & 1) != 0 ? size : 0;
            return Single(insn, size, X(Bits(insn, 9, 5)) + (X(Bits(insn, 20, 16)) << shift), {},
                          0);
        }
        if ((insn & 0x3E000000) == 0x28000000) { // LDP, STP (also non-temporal), no SIMD&FP
            return Pair(insn);
        }
        return false; // RET and anything else
    }

    void Logical(u32 opc, u64 a, u64 b, bool is64, u64 rd) {
        u64 result{};
        switch (opc) {
        case 0:
        case 3:
            result = a & b;
            break;
        case 1:
            result = a | b;
            break;
        default:
            result = a ^ b;
            break;
        }
        result = Truncate(result, is64);
        if (opc == 3) {
            m_state.nzcv = Nzcv(((result >> (is64 ? 63 : 31)) & 1) != 0, result == 0, false, false);
        }
        SetX(rd, result);
    }

    /// A single-register load or store of 1 << size bytes; `writeback` names the base register
    /// to set to `new_base` (pre/post-index).
    bool Single(u32 insn, u32 size, u64 address, std::optional<u64> writeback, u64 new_base) {
        const u64 opc = Bits(insn, 23, 22);
        const u64 rt = Bits(insn, 4, 0);
        const u64 rn = Bits(insn, 9, 5);
        if (opc > 1 || rn == 31 || (writeback && rt == rn)) {
            return false; // sign-extending loads, prefetches, SP-relative, unpredictable
        }
        const u64 bytes = u64{1} << size;
        if (opc == 0) {
            const u64 value = X(rt);
            u8 buffer[8];
            std::memcpy(buffer, &value, sizeof(buffer));
            if (!Store(address, buffer, bytes)) {
                return false;
            }
        } else {
            u8 buffer[8]{};
            if (!m_reader.Read(address, bytes, buffer)) {
                return false;
            }
            u64 value{};
            std::memcpy(&value, buffer, sizeof(value));
            SetX(rt, value);
        }
        if (writeback) {
            SetX(*writeback, new_base);
        }
        Next();
        return true;
    }

    bool Pair(u32 insn) {
        const u64 opc = Bits(insn, 31, 30);
        if (opc != 0 && opc != 2) {
            return false; // LDPSW, STGP
        }
        const bool is64 = opc == 2;
        const u64 size = is64 ? 8 : 4;
        const u64 mode = Bits(insn, 24, 23);
        const bool load = ((insn >> 22) & 1) != 0;
        const u64 rt = Bits(insn, 4, 0);
        const u64 rt2 = Bits(insn, 14, 10);
        const u64 rn = Bits(insn, 9, 5);
        const bool writeback = mode == 1 || mode == 3;
        if (rn == 31 || (load && rt == rt2) || (writeback && (rt == rn || rt2 == rn))) {
            return false; // SP-relative, unpredictable
        }
        const u64 base = X(rn);
        const u64 offset = SignExtend(Bits(insn, 21, 15), 7) * size;
        const u64 address = mode == 1 ? base : base + offset;
        u8 buffer[16]{};
        if (load) {
            if (!m_reader.Read(address, size * 2, buffer)) {
                return false;
            }
            u64 first{};
            u64 second{};
            std::memcpy(&first, buffer, size);
            std::memcpy(&second, buffer + size, size);
            SetX(rt, first);
            SetX(rt2, second);
        } else {
            const u64 first = X(rt);
            const u64 second = X(rt2);
            std::memcpy(buffer, &first, size);
            std::memcpy(buffer + size, &second, size);
            if (!Store(address, buffer, size * 2)) {
                return false;
            }
        }
        if (writeback) {
            SetX(rn, base + offset);
        }
        Next();
        return true;
    }

    State& m_state;
    u64 m_page;
    u64 m_code_base;
    std::span<const u32> m_code;
    Reader m_reader;
};

/// An instruction of a straight-line run (RunStraight), decoded from its word alone.
struct RunInsn {
    enum class Kind : u8 {
        Stop, ///< Anything a run does not take: it ends before it
        Nop,
        AddSubImm,
        AddSubReg,
        LogicImm,
        LogicReg,
        MovWide,
        MulAdd,
        Store,     ///< STR/STUR of a general or SIMD&FP register
        StorePair, ///< STP/STNP
        StoreLane, ///< ST1 (single structure), no offset
    };
    Kind kind{Kind::Stop};
    bool is64{};
    bool simd{};      ///< The stored registers are SIMD&FP registers
    bool flags{};     ///< Sets NZCV
    bool writeback{}; ///< Pre/post-index: the base register changes
    bool post{};      ///< Post-index: the address is the old base
    bool reg_offset{};
    u8 rd{}, rn{}, rm{}, ra{}, rt{}, rt2{};
    u8 bytes{};       ///< Bytes per stored register
    u8 option{};      ///< Logical/AddSub/MulAdd sub-operation, register-offset extend
    u8 shift{};       ///< Shift type (shifted register) or register-offset scale
    u8 amount{};      ///< Shift amount, MOVK/MOVZ/MOVN half-word shift, lane index
    u64 imm{};        ///< ALU immediate or sign-extended byte offset
};

RunInsn DecodeRunInsn(u32 insn) {
    using Kind = RunInsn::Kind;
    RunInsn d;
    const auto reg = [](u32 word, u32 lo) { return static_cast<u8>((word >> lo) & 31); };
    if (insn == 0xD503201F) { // NOP
        d.kind = Kind::Nop;
        return d;
    }
    if ((insn & 0x1F800000) == 0x11000000) { // ADD, ADDS, SUB, SUBS (immediate)
        d.is64 = (insn >> 31) != 0;
        d.option = static_cast<u8>((insn >> 30) & 1); // sub
        d.flags = ((insn >> 29) & 1) != 0;
        d.rn = reg(insn, 5); // 31: SP
        d.rd = reg(insn, 0); // 31: SP without flags (not taken), ZR with them
        if (d.rd == 31 && !d.flags) {
            return {};
        }
        d.imm = Bits(insn, 21, 10) << (((insn >> 22) & 1) != 0 ? 12 : 0);
        d.kind = Kind::AddSubImm;
        return d;
    }
    if ((insn & 0x1F200000) == 0x0B000000) { // ADD, ADDS, SUB, SUBS (shifted register)
        d.is64 = (insn >> 31) != 0;
        d.option = static_cast<u8>((insn >> 30) & 1);
        d.flags = ((insn >> 29) & 1) != 0;
        d.shift = static_cast<u8>(Bits(insn, 23, 22));
        d.amount = static_cast<u8>(Bits(insn, 15, 10));
        if (d.shift == 3 || (!d.is64 && d.amount >= 32)) {
            return {};
        }
        d.rm = reg(insn, 16);
        d.rn = reg(insn, 5);
        d.rd = reg(insn, 0);
        d.kind = Kind::AddSubReg;
        return d;
    }
    if ((insn & 0x1F800000) == 0x12000000) { // AND, ORR, EOR, ANDS (immediate)
        d.is64 = (insn >> 31) != 0;
        d.option = static_cast<u8>(Bits(insn, 30, 29));
        const u32 n = (insn >> 22) & 1;
        d.rn = reg(insn, 5);
        d.rd = reg(insn, 0);
        if ((!d.is64 && n != 0) || (d.rd == 31 && d.option != 3)) {
            return {}; // reserved, or writes SP
        }
        d.imm = DecodeBitMasks(n, static_cast<u32>(Bits(insn, 15, 10)),
                               static_cast<u32>(Bits(insn, 21, 16)), d.is64);
        if (d.imm == 0) {
            return {};
        }
        d.kind = Kind::LogicImm;
        return d;
    }
    if ((insn & 0x1F000000) == 0x0A000000) { // AND, BIC, ORR, ORN, EOR, EON, ANDS, BICS
        d.is64 = (insn >> 31) != 0;
        d.option = static_cast<u8>(Bits(insn, 30, 29));
        d.flags = ((insn >> 21) & 1) != 0; // here: the second operand is inverted
        d.shift = static_cast<u8>(Bits(insn, 23, 22));
        d.amount = static_cast<u8>(Bits(insn, 15, 10));
        if (!d.is64 && d.amount >= 32) {
            return {};
        }
        d.rm = reg(insn, 16);
        d.rn = reg(insn, 5);
        d.rd = reg(insn, 0);
        d.kind = Kind::LogicReg;
        return d;
    }
    if ((insn & 0x1F800000) == 0x12800000) { // MOVN, MOVZ, MOVK
        d.is64 = (insn >> 31) != 0;
        d.option = static_cast<u8>(Bits(insn, 30, 29));
        d.amount = static_cast<u8>(Bits(insn, 22, 21) * 16);
        if (d.option == 1 || (!d.is64 && d.amount >= 32)) {
            return {};
        }
        d.imm = Bits(insn, 20, 5);
        d.rd = reg(insn, 0);
        d.kind = Kind::MovWide;
        return d;
    }
    if ((insn & 0x7FE00000) == 0x1B000000) { // MADD, MSUB
        d.is64 = (insn >> 31) != 0;
        d.option = static_cast<u8>((insn >> 15) & 1);
        d.rm = reg(insn, 16);
        d.ra = reg(insn, 10);
        d.rn = reg(insn, 5);
        d.rd = reg(insn, 0);
        d.kind = Kind::MulAdd;
        return d;
    }
    // Loads and stores: bits 29..27 = 111 (single register) or 101 (pair), bit 26 = SIMD&FP.
    const bool simd = ((insn >> 26) & 1) != 0;
    const u32 size = static_cast<u32>(Bits(insn, 31, 30));
    const u32 opc = static_cast<u32>(Bits(insn, 23, 22));
    // The bytes a single-register store of this size/opc writes, 0 if it is not a store.
    const auto single_bytes = [&]() -> u8 {
        if (!simd) {
            return opc == 0 ? static_cast<u8>(1U << size) : 0;
        }
        if (opc == 0) {
            return static_cast<u8>(1U << size);
        }
        return opc == 2 && size == 0 ? 16 : 0; // STR Qt
    };
    if ((insn & 0x3B000000) == 0x39000000) { // STR (immediate, unsigned offset)
        d.bytes = single_bytes();
        if (d.bytes == 0) {
            return {}; // loads, sign-extending loads, prefetches
        }
        d.simd = simd;
        d.imm = Bits(insn, 21, 10) * d.bytes;
        d.rn = reg(insn, 5);
        d.rt = reg(insn, 0);
        d.kind = Kind::Store;
        return d;
    }
    if ((insn & 0x3B200000) == 0x38000000) { // STUR, STR (pre/post-index)
        const u32 index = static_cast<u32>(Bits(insn, 11, 10));
        d.bytes = single_bytes();
        if (d.bytes == 0 || index == 2) {
            return {}; // loads, unprivileged
        }
        d.simd = simd;
        d.imm = SignExtend(Bits(insn, 20, 12), 9);
        d.writeback = index != 0;
        d.post = index == 1;
        d.rn = reg(insn, 5);
        d.rt = reg(insn, 0);
        if (d.writeback && (d.rn == 31 || (!simd && d.rt == d.rn))) {
            return {}; // SP write, unpredictable
        }
        d.kind = Kind::Store;
        return d;
    }
    if ((insn & 0x3B200C00) == 0x38200800) { // STR (register offset)
        d.bytes = single_bytes();
        d.option = static_cast<u8>(Bits(insn, 15, 13));
        if (d.bytes == 0 || (d.option != 2 && d.option != 3 && d.option != 6 && d.option != 7)) {
            return {};
        }
        d.simd = simd;
        d.reg_offset = true;
        d.shift = ((insn >> 12) & 1) != 0 ? static_cast<u8>(std::countr_zero(u32{d.bytes})) : 0;
        d.rm = reg(insn, 16);
        d.rn = reg(insn, 5);
        d.rt = reg(insn, 0);
        d.kind = Kind::Store;
        return d;
    }
    if ((insn & 0x3A000000) == 0x28000000) { // STP, STNP
        const u32 mode = static_cast<u32>(Bits(insn, 24, 23));
        if (((insn >> 22) & 1) != 0) {
            return {}; // loads
        }
        if (simd) {
            if (size == 3) {
                return {};
            }
            d.bytes = static_cast<u8>(4U << size);
        } else {
            if (size != 0 && size != 2) {
                return {}; // STGP
            }
            d.bytes = size == 2 ? 8 : 4;
        }
        d.simd = simd;
        d.imm = SignExtend(Bits(insn, 21, 15), 7) * d.bytes;
        d.writeback = mode == 1 || mode == 3;
        d.post = mode == 1;
        d.rt = reg(insn, 0);
        d.rt2 = reg(insn, 10);
        d.rn = reg(insn, 5);
        if (d.writeback && (d.rn == 31 || (!simd && (d.rt == d.rn || d.rt2 == d.rn)))) {
            return {};
        }
        d.kind = Kind::StorePair;
        return d;
    }
    if ((insn & 0xBFFF2000) == 0x0D000000) { // ST1 (single structure), no offset
        const u32 q = (insn >> 30) & 1;
        const u32 s_bit = (insn >> 12) & 1;
        const u32 lane_size = static_cast<u32>(Bits(insn, 11, 10));
        switch (Bits(insn, 15, 14)) {
        case 0: // B
            d.bytes = 1;
            d.amount = static_cast<u8>((q << 3) | (s_bit << 2) | lane_size);
            break;
        case 1: // H
            if ((lane_size & 1) != 0) {
                return {};
            }
            d.bytes = 2;
            d.amount = static_cast<u8>((q << 2) | (s_bit << 1) | (lane_size >> 1));
            break;
        case 2:
            if (lane_size == 0) { // S
                d.bytes = 4;
                d.amount = static_cast<u8>((q << 1) | s_bit);
            } else if (lane_size == 1 && s_bit == 0) { // D
                d.bytes = 8;
                d.amount = static_cast<u8>(q);
            } else {
                return {};
            }
            break;
        default:
            return {};
        }
        d.simd = true;
        d.rn = reg(insn, 5);
        d.rt = reg(insn, 0);
        d.kind = Kind::StoreLane;
        return d;
    }
    return {};
}

/// The registers an instruction of a run reads or writes.
struct RunUses {
    u32 gpr{};  ///< Bit n: Xn (31 is never set: ZR, or SP in `sp`)
    u32 simd{}; ///< Bit n: Qn
    bool sp{};
};

RunUses UsesOf(const RunInsn& d) {
    using Kind = RunInsn::Kind;
    RunUses uses;
    const auto gpr = [&](u8 r) {
        if (r != 31) {
            uses.gpr |= 1U << r;
        }
    };
    const auto base = [&](u8 r) {
        if (r == 31) {
            uses.sp = true;
        } else {
            uses.gpr |= 1U << r;
        }
    };
    switch (d.kind) {
    case Kind::AddSubImm:
        base(d.rn);
        gpr(d.rd);
        break;
    case Kind::AddSubReg:
    case Kind::LogicReg:
        gpr(d.rn);
        gpr(d.rm);
        gpr(d.rd);
        break;
    case Kind::LogicImm:
        gpr(d.rn);
        gpr(d.rd);
        break;
    case Kind::MovWide:
        gpr(d.rd);
        break;
    case Kind::MulAdd:
        gpr(d.rn);
        gpr(d.rm);
        gpr(d.ra);
        gpr(d.rd);
        break;
    case Kind::Store:
    case Kind::StorePair:
    case Kind::StoreLane:
        base(d.rn);
        if (d.reg_offset) {
            gpr(d.rm);
        }
        if (d.simd) {
            uses.simd |= 1U << d.rt;
            if (d.kind == Kind::StorePair) {
                uses.simd |= 1U << d.rt2;
            }
        } else {
            gpr(d.rt);
            if (d.kind == Kind::StorePair) {
                gpr(d.rt2);
            }
        }
        break;
    default:
        break;
    }
    return uses;
}

bool IsStore(const RunInsn& d) {
    return d.kind == RunInsn::Kind::Store || d.kind == RunInsn::Kind::StorePair ||
           d.kind == RunInsn::Kind::StoreLane;
}

constexpr u32 MaxRunLength = 64;

/// Runs a straight-line run (RunStraight) on a copy of the state, the stores into `stores`.
class RunExecutor {
public:
    RunExecutor(RunState& state, const RunPlan& plan, u64 fault_page, u64 code_first_page,
                u64 code_last_page)
        : m_state{state}, m_plan{plan}, m_fault_page{fault_page},
          m_code_first_page{code_first_page}, m_code_last_page{code_last_page} {}

    u64 Run(std::span<const u32> words) {
        u64 steps = 0;
        for (const u32 word : words) {
            const RunInsn d = DecodeRunInsn(word);
            const RunUses uses = UsesOf(d);
            // Only registers the plan had read (the words may have changed since it was made).
            if (d.kind == RunInsn::Kind::Stop || (uses.gpr & ~m_plan.gpr_mask) != 0 ||
                (uses.simd & ~m_plan.simd_mask) != 0 || (uses.sp && !m_plan.sp) ||
                !Step(d)) {
                break;
            }
            ++steps;
        }
        return steps;
    }

    StoreLog log;

private:
    u64 X(u8 r) const {
        return r == 31 ? 0 : m_state.x[r];
    }
    u64 XOrSp(u8 r) const {
        return r == 31 ? m_state.sp : m_state.x[r];
    }
    void SetX(u8 r, u64 value) {
        if (r != 31) {
            m_state.x[r] = value;
        }
    }

    /// The page may take an emulated store: the faulting one, or one the guest could write
    /// natively or the GPU caches protect, but not one holding the run's code or traced.
    bool Writable(u64 page) {
        // The code pages first: a fault page that also holds the run's code takes no emulated store.
        if (page >= m_code_first_page && page <= m_code_last_page) {
            return false;
        }
        if (page == m_fault_page) {
            return true;
        }
        for (size_t i = 0; i < m_checked_count; ++i) {
            if (m_checked[i] == page) {
                return true;
            }
        }
        if (m_checked_count == m_checked.size()) {
            return false; // a run stores to at most PageStores::MaxPages pages
        }
        const auto state = Vm::Get().Query(page);
        using VideoCommon::GateDiag::Key;
        VideoCommon::GateDiag::Add(Key::BatchPages);
        // A leased page ends the run: the GPU still has to read (or write) it, and the stores below reserve nothing (3.7n). The store then
        // faults by itself, and the fault waits for that work.
        if (!state.mapped || state.traced || !(state.writable || (state.cached && !state.leased))) {
            if (VideoCommon::GateDiag::On && state.mapped && !state.traced && state.cached && state.leased) VideoCommon::GateDiag::Add(Key::BatchPagesLeased);
            return false;
        }
        m_checked[m_checked_count++] = page;
        return true;
    }

    /// Stores `size` bytes as accesses of `unit` bytes each (pairs: one per register).
    bool Store(u64 address, const u8* bytes, u64 size, u64 unit) {
        if (address + size < address || !Writable(address & ~PageMask) ||
            !Writable((address + size - 1) & ~PageMask)) {
            return false;
        }
        return log.Add(address, bytes, size, unit);
    }

    /// The register `r`'s low `bytes` bytes, little-endian.
    void Value(const RunInsn& d, u8 r, u8* out) const {
        if (d.simd) {
            std::memcpy(out, m_state.v[r].data(), d.bytes);
        } else {
            const u64 value = X(r);
            std::memcpy(out, &value, d.bytes);
        }
    }

    bool Step(const RunInsn& d) {
        using Kind = RunInsn::Kind;
        switch (d.kind) {
        case Kind::Nop:
            break;
        case Kind::AddSubImm: {
            u32 nzcv{};
            const bool sub = d.option != 0;
            const u64 result =
                AddWithCarry(XOrSp(d.rn), sub ? ~d.imm : d.imm, sub ? 1 : 0, d.is64, nzcv);
            SetX(d.rd, result);
            if (d.flags) {
                m_state.nzcv = nzcv;
            }
            break;
        }
        case Kind::AddSubReg: {
            u32 nzcv{};
            const bool sub = d.option != 0;
            const u64 operand = ShiftRegister(X(d.rm), d.shift, d.amount, d.is64);
            const u64 result =
                AddWithCarry(X(d.rn), sub ? ~operand : operand, sub ? 1 : 0, d.is64, nzcv);
            SetX(d.rd, result);
            if (d.flags) {
                m_state.nzcv = nzcv;
            }
            break;
        }
        case Kind::LogicImm:
            Logical(d.option, Truncate(X(d.rn), d.is64), d.imm, d.is64, d.rd);
            break;
        case Kind::LogicReg: {
            u64 operand = ShiftRegister(X(d.rm), d.shift, d.amount, d.is64);
            if (d.flags) {
                operand = Truncate(~operand, d.is64);
            }
            Logical(d.option, Truncate(X(d.rn), d.is64), operand, d.is64, d.rd);
            break;
        }
        case Kind::MovWide: {
            const u64 value = d.imm << d.amount;
            u64 result{};
            switch (d.option) {
            case 0: // MOVN
                result = ~value;
                break;
            case 2: // MOVZ
                result = value;
                break;
            default: // MOVK
                result = (X(d.rd) & ~(u64{0xFFFF} << d.amount)) | value;
                break;
            }
            SetX(d.rd, Truncate(result, d.is64));
            break;
        }
        case Kind::MulAdd: {
            const u64 product = X(d.rn) * X(d.rm);
            const u64 addend = X(d.ra);
            SetX(d.rd, Truncate(d.option != 0 ? addend - product : addend + product, d.is64));
            break;
        }
        case Kind::Store: {
            const u64 base = XOrSp(d.rn);
            u64 offset = d.imm;
            if (d.reg_offset) {
                const u64 index = X(d.rm);
                switch (d.option) {
                case 2: // UXTW
                    offset = static_cast<u32>(index);
                    break;
                case 6: // SXTW
                    offset = static_cast<u64>(static_cast<s64>(static_cast<s32>(index)));
                    break;
                default: // LSL (UXTX), SXTX
                    offset = index;
                    break;
                }
                offset <<= d.shift;
            }
            const u64 address = d.post ? base : base + offset;
            u8 buffer[16];
            Value(d, d.rt, buffer);
            if (!Store(address, buffer, d.bytes, d.bytes)) {
                return false;
            }
            if (d.writeback) {
                SetX(d.rn, base + offset);
            }
            break;
        }
        case Kind::StorePair: {
            const u64 base = XOrSp(d.rn);
            const u64 address = d.post ? base : base + d.imm;
            u8 buffer[32];
            Value(d, d.rt, buffer);
            Value(d, d.rt2, buffer + d.bytes);
            if (!Store(address, buffer, u64{d.bytes} * 2, d.bytes)) {
                return false;
            }
            if (d.writeback) {
                SetX(d.rn, base + d.imm);
            }
            break;
        }
        case Kind::StoreLane: {
            u8 buffer[16];
            std::memcpy(buffer, m_state.v[d.rt].data(), sizeof(buffer));
            if (!Store(XOrSp(d.rn), buffer + u64{d.amount} * d.bytes, d.bytes, d.bytes)) {
                return false;
            }
            break;
        }
        default:
            return false;
        }
        m_state.pc += 4;
        return true;
    }

    void Logical(u32 opc, u64 a, u64 b, bool is64, u8 rd) {
        u64 result{};
        switch (opc) {
        case 0:
        case 3:
            result = a & b;
            break;
        case 1:
            result = a | b;
            break;
        default:
            result = a ^ b;
            break;
        }
        result = Truncate(result, is64);
        if (opc == 3) {
            m_state.nzcv = Nzcv(((result >> (is64 ? 63 : 31)) & 1) != 0, result == 0, false, false);
        }
        SetX(rd, result);
    }

    RunState& m_state;
    const RunPlan& m_plan;
    u64 m_fault_page;
    u64 m_code_first_page;
    u64 m_code_last_page;
    std::array<u64, PageStores::MaxPages - 1> m_checked{}; ///< Pages besides the fault page
    size_t m_checked_count{};
};

/// Copies up to out.size() instruction words from `pc`, stopping at a page the guest could not
/// execute (native execution would take an instruction abort there).
size_t ReadWords(Memory::Memory& memory, u64 pc, std::span<u32> out) {
    size_t count = 0;
    while (count < out.size()) {
        const u64 address = pc + count * 4;
        const auto page_state = Vm::Get().Query(address);
        const u8* code = page_state.mapped && page_state.executable
                             ? memory.GetPointerSilent(address)
                             : nullptr;
        if (code == nullptr) {
            break;
        }
        const size_t chunk =
            std::min<size_t>(out.size() - count, (PageSize - (address & PageMask)) / 4);
        std::memcpy(out.data() + count, code, chunk * 4);
        count += chunk;
    }
    return count;
}

// EDEN_NX2_HV_BATCH_CHECK: the reference, Dynarmic interpreting the guest's own code.
class ReferenceCallbacks final : public Dynarmic::A64::UserCallbacks {
public:
    std::optional<std::uint32_t> MemoryReadCode(u64 vaddr) override {
        return memory->Read32(vaddr);
    }
    u64 MemoryRead(u64 vaddr, std::size_t size) override {
        u64 value{};
        if (!reader->Read(vaddr, size, reinterpret_cast<u8*>(&value))) {
            Fail("read of an unreadable page", vaddr);
        }
        return value;
    }
    Dynarmic::A64::Vector MemoryRead128(u64 vaddr) override {
        Dynarmic::A64::Vector value{};
        if (!reader->Read(vaddr, 16, reinterpret_cast<u8*>(value.data()))) {
            Fail("read of an unreadable page", vaddr);
        }
        return value;
    }
    void MemoryWrite(u64 vaddr, u64 value, std::size_t size) override {
        Write(vaddr, reinterpret_cast<const u8*>(&value), size);
    }
    void MemoryWrite128(u64 vaddr, Dynarmic::A64::Vector value) override {
        Write(vaddr, reinterpret_cast<const u8*>(value.data()), 16);
    }
    void CallSVC(std::uint32_t) override {
        Fail("SVC", 0);
    }
    void ExceptionRaised(u64 pc, Dynarmic::A64::Exception) override {
        Fail("exception", pc);
    }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override {
        return 0;
    }
    u64 GetCNTPCT() override {
        return 0;
    }

    void Write(u64 vaddr, const u8* bytes, u64 size) {
        if (log != nullptr) {
            if (!log->Add(vaddr, bytes, size, size)) {
                Fail("too many writes", vaddr);
            }
            return;
        }
        if ((vaddr & ~PageMask) != page || ((vaddr + size - 1) & ~PageMask) != page) {
            Fail("write outside the page", vaddr);
            return;
        }
        overlay->Put(vaddr & PageMask, bytes, size);
    }
    void Fail(const char* what, u64 address) {
        if (failure == nullptr) {
            failure = what;
            failure_address = address;
        }
        if (jit != nullptr) {
            jit->HaltExecution();
        }
    }

    Memory::Memory* memory{};
    Reader* reader{};
    Overlay* overlay{};
    StoreLog* log{}; ///< Straight-line runs: writes to any page go here
    u64 page{};
    const char* failure{};
    u64 failure_address{};
    Dynarmic::A64::Jit* jit{};
};

struct Checker {
    std::mutex mutex;
    ReferenceCallbacks callbacks;
    std::unique_ptr<Dynarmic::A64::Jit> jit;
    u64 tpidr{};
    u64 tpidrro{};
    u64 code_generation{};
    u64 checked{};
    u64 mismatches{};
};

u64 CheckInterval() {
    static const u64 interval = [] {
        const char* value = std::getenv("EDEN_NX2_HV_BATCH_CHECK");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
    }();
    return interval;
}

std::string RegisterDiff(const State& batch, const State& reference) {
    std::string diff;
    for (size_t i = 0; i < batch.x.size(); ++i) {
        if (batch.x[i] != reference.x[i]) {
            diff += fmt::format(" x{}={:#x}/{:#x}", i, batch.x[i], reference.x[i]);
        }
    }
    if (batch.pc != reference.pc) {
        diff += fmt::format(" pc={:#x}/{:#x}", batch.pc, reference.pc);
    }
    if (batch.nzcv != reference.nzcv) {
        diff += fmt::format(" nzcv={:#x}/{:#x}", batch.nzcv >> 28, reference.nzcv >> 28);
    }
    return diff;
}

/// Runs the reference from `before` for `steps` instructions and compares it with the batch's
/// result. On a mismatch, `after` and `overlay` take the reference's result.
Checker& GetChecker() {
    static Checker checker;
    return checker;
}

/// The reference JIT, set up, its code cache valid for the current guest code (checker locked).
Dynarmic::A64::Jit& ReferenceJit(Checker& checker) {
    auto& cb = checker.callbacks;
    if (!checker.jit) {
        Dynarmic::A64::UserConfig config;
        config.callbacks = &cb;
        config.tpidr_el0 = &checker.tpidr;
        config.tpidrro_el0 = &checker.tpidrro;
        config.code_cache_size = 8 * 1024 * 1024;
        config.enable_cycle_counting = false;
        config.define_unpredictable_behaviour = true;
        config.optimizations = Dynarmic::no_optimizations;
        checker.jit = std::make_unique<Dynarmic::A64::Jit>(config);
        cb.jit = checker.jit.get();
        LOG_INFO(Core_ARM, "Hypervisor: store batch cross-check every {} batches",
                 CheckInterval());
    }
    auto& jit = *checker.jit;
    const u64 code_generation = Vm::Get().CodeGeneration();
    if (code_generation != checker.code_generation) {
        jit.ClearCache();
        checker.code_generation = code_generation;
    }
    return jit;
}

void NoteChecked(Checker& checker) {
    if ((++checker.checked & 0xFFF) == 0) {
        LOG_INFO(Core_ARM, "Hypervisor: store batch cross-check: {} checked, {} mismatches",
                 checker.checked, checker.mismatches);
    }
}

void Check(Memory::Memory& memory, const State& before, State& after, Overlay& overlay, u64 page,
           u64 steps, size_t core) {
    auto& checker = GetChecker();
    std::scoped_lock lk{checker.mutex};
    auto& cb = checker.callbacks;
    auto& jit = ReferenceJit(checker);

    Overlay reference_overlay;
    Reader reader{page, reference_overlay};
    cb.memory = &memory;
    cb.reader = &reader;
    cb.overlay = &reference_overlay;
    cb.log = nullptr;
    cb.page = page;
    cb.failure = nullptr;
    jit.SetRegisters(before.x);
    jit.SetSP(0);
    jit.SetPC(before.pc);
    jit.SetPstate(before.nzcv);
    for (u64 i = 0; i < steps && cb.failure == nullptr; ++i) {
        jit.Step();
    }
    State reference{};
    reference.x = jit.GetRegisters();
    reference.pc = jit.GetPC();
    reference.nzcv = jit.GetPstate() & 0xF000'0000;

    NoteChecked(checker);
    const bool registers_match = reference.x == after.x && reference.pc == after.pc &&
                                 reference.nzcv == after.nzcv;
    const bool stores_match = overlay.SameStores(reference_overlay);
    if (cb.failure != nullptr || !registers_match || !stores_match) {
        ++checker.mismatches;
        if (checker.mismatches <= 32) {
            std::string stores;
            overlay.ForEachRun([&](u64 begin, u64 end) {
                stores += fmt::format(" [{:#x},{:#x})", page + begin, page + end);
            });
            std::string reference_stores;
            reference_overlay.ForEachRun([&](u64 begin, u64 end) {
                reference_stores += fmt::format(" [{:#x},{:#x})", page + begin, page + end);
            });
            LOG_ERROR(Core_ARM,
                      "Hypervisor core {}: store batch MISMATCH from pc {:#x}, {} steps:{}{}{} "
                      "stores{} reference{}",
                      core, before.pc, steps,
                      cb.failure != nullptr ? fmt::format(" reference {} at {:#x};", cb.failure,
                                                          cb.failure_address)
                                            : std::string{},
                      RegisterDiff(after, reference), stores_match ? "" : " bytes differ;",
                      stores, reference_stores);
        }
        if (cb.failure == nullptr) {
            after = reference;
            overlay = reference_overlay;
        }
    }
}

/// Check for a straight-line run: the reference also gets SP and the SIMD&FP registers, and may
/// store to several pages. Only the registers of the plan are compared (the others were not read
/// from the vCPU).
void CheckRun(Memory::Memory& memory, const RunPlan& plan, const RunState& before, RunState& after,
              StoreLog& log, u64 page, u64 steps, size_t core) {
    auto& checker = GetChecker();
    std::scoped_lock lk{checker.mutex};
    auto& cb = checker.callbacks;
    auto& jit = ReferenceJit(checker);

    StoreLog reference_log;
    Overlay unused_overlay;
    Reader reader{page, unused_overlay};
    cb.memory = &memory;
    cb.reader = &reader;
    cb.overlay = &unused_overlay;
    cb.log = &reference_log;
    cb.page = page;
    cb.failure = nullptr;
    jit.SetRegisters(before.x);
    jit.SetSP(before.sp);
    jit.SetPC(before.pc);
    jit.SetPstate(before.nzcv);
    jit.SetVectors(before.v);
    for (u64 i = 0; i < steps && cb.failure == nullptr; ++i) {
        jit.Step();
    }
    RunState reference = after;
    const auto x = jit.GetRegisters();
    for (u32 r = 0; r < 31; ++r) {
        if (((plan.gpr_mask >> r) & 1) != 0) {
            reference.x[r] = x[r];
        }
    }
    reference.pc = jit.GetPC();
    reference.nzcv = jit.GetPstate() & 0xF000'0000;
    const bool sp_match = jit.GetSP() == before.sp; // runs never write SP

    NoteChecked(checker);
    const bool registers_match = reference.x == after.x && reference.pc == after.pc &&
                                 reference.nzcv == after.nzcv && sp_match;
    // The final bytes per page and which ones were written (the reference may split or merge
    // accesses differently).
    PageStores stores;
    PageStores reference_stores;
    const bool stores_match = log.Collect(stores) && reference_log.Collect(reference_stores) &&
                              stores.SameStores(reference_stores);
    if (cb.failure != nullptr || !registers_match || !stores_match) {
        ++checker.mismatches;
        if (checker.mismatches <= 32) {
            State batch_state{after.x, after.pc, after.nzcv};
            State reference_state{reference.x, reference.pc, reference.nzcv};
            LOG_ERROR(Core_ARM,
                      "Hypervisor core {}: straight store run MISMATCH from pc {:#x}, {} steps:{}"
                      "{}{}{} stores{} reference{}",
                      core, before.pc, steps,
                      cb.failure != nullptr ? fmt::format(" reference {} at {:#x};", cb.failure,
                                                          cb.failure_address)
                                            : std::string{},
                      RegisterDiff(batch_state, reference_state), sp_match ? "" : " sp changed;",
                      stores_match ? "" : " bytes differ;", stores.Describe(),
                      reference_stores.Describe());
        }
        if (cb.failure == nullptr && sp_match) {
            after = reference;
            log = reference_log;
        }
    }
}

} // namespace

std::optional<Code> Recognise(Memory::Memory& memory, u64 pc, u32 insn) {
    struct Verdict {
        u64 pc{~u64{0}};
        u64 generation{};
        u32 insn{};
        u32 pattern{}; ///< Index + 1 into Patterns; 0: none.
        u64 base{};
    };
    thread_local std::array<Verdict, 1024> verdicts;
    const u64 generation = Vm::Get().CodeGeneration();
    Verdict& verdict = verdicts[((pc >> 2) * 0x9E3779B97F4A7C15ULL) >> 54];
    if (verdict.pc == pc && verdict.insn == insn && verdict.generation == generation) {
        if (verdict.pattern == 0) {
            return std::nullopt;
        }
        const auto words = Patterns[verdict.pattern - 1];
        if (CodeMatches(memory, verdict.base, words)) {
            return Code{verdict.base, words};
        }
    }
    verdict = {pc, generation, insn, 0, 0};
    if ((pc & 3) != 0) {
        return std::nullopt;
    }
    for (u32 pattern = 0; pattern < std::size(Patterns); ++pattern) {
        const auto words = Patterns[pattern];
        for (size_t i = 0; i < words.size(); ++i) {
            if (words[i] != insn || pc < i * 4) {
                continue;
            }
            const u64 base = pc - i * 4;
            if (CodeMatches(memory, base, words)) {
                verdict.pattern = pattern + 1;
                verdict.base = base;
                return Code{base, words};
            }
        }
    }
    return std::nullopt;
}

u64 Run(Memory::Memory& memory, const Code& code, State& state, u64 fault_page, size_t core) {
    const State before = state;
    State after = state;
    Executor executor{after, fault_page, code.base, code.words};
    const u64 steps = executor.Run();
    if (steps == 0 || executor.overlay.hi == 0) {
        return 0;
    }
    static std::atomic<u64> batches{};
    const u64 interval = CheckInterval();
    if (interval != 0 && batches.fetch_add(1, std::memory_order_relaxed) % interval == 0) {
        Check(memory, before, after, executor.overlay, fault_page, steps, core);
    }
    executor.overlay.ForEachRun([&](u64 begin, u64 end) {
        while (begin < end) {
            const u64 chunk = std::min(end, (begin | (CollectSpan - 1)) + 1) - begin;
            memory.WriteBlock(fault_page + begin, executor.overlay.data.data() + begin, chunk);
            begin += chunk;
        }
    });
    state = after;
    return steps;
}

std::optional<RunPlan> PlanRun(Memory::Memory& memory, u64 pc, u32 insn) {
    struct Verdict {
        u64 pc{~u64{0}};
        u64 generation{};
        u32 insn{};
        RunPlan plan{}; ///< length 0: not worth a run
    };
    thread_local std::array<Verdict, 1024> verdicts;
    const u64 generation = Vm::Get().CodeGeneration();
    Verdict& verdict = verdicts[((pc >> 2) * 0x9E3779B97F4A7C15ULL) >> 54];
    if (verdict.pc != pc || verdict.insn != insn || verdict.generation != generation) {
        verdict = {pc, generation, insn, RunPlan{}};
        std::array<u32, MaxRunLength> words;
        const size_t count = (pc & 3) == 0 ? ReadWords(memory, pc, words) : 0;
        RunPlan plan{};
        u32 stores = 0;
        for (size_t i = 0; i < count; ++i) {
            const RunInsn d = DecodeRunInsn(words[i]);
            if (d.kind == RunInsn::Kind::Stop) {
                break;
            }
            const RunUses uses = UsesOf(d);
            plan.gpr_mask |= uses.gpr;
            plan.simd_mask |= uses.simd;
            plan.sp = plan.sp || uses.sp;
            plan.length = static_cast<u32>(i + 1);
            stores += IsStore(d) ? 1 : 0;
        }
        if (count != 0 && words[0] == insn && IsStore(DecodeRunInsn(insn)) && stores >= 2) {
            verdict.plan = plan;
        }
    }
    if (verdict.plan.length == 0) {
        return std::nullopt;
    }
    return verdict.plan;
}

u64 RunStraight(Memory::Memory& memory, const RunPlan& plan, RunState& state, u64 fault_page,
                size_t core) {
    std::array<u32, MaxRunLength> words;
    const size_t count = ReadWords(memory, state.pc, std::span{words}.first(plan.length));
    if (count == 0) {
        return 0;
    }
    const RunState before = state;
    RunState after = state;
    RunExecutor executor{after, plan, fault_page, state.pc & ~PageMask,
                         (state.pc + count * 4 - 1) & ~PageMask};
    const u64 steps = executor.Run(std::span{words}.first(count));
    if (steps == 0) {
        return 0;
    }
    static std::atomic<u64> runs{};
    const u64 interval = CheckInterval();
    if (interval != 0 && runs.fetch_add(1, std::memory_order_relaxed) % interval == 0) {
        CheckRun(memory, plan, before, after, executor.log, fault_page, steps, core);
    }
    for (size_t i = 0; i < executor.log.count; ++i) {
        const auto& record = executor.log.records[i];
        if (((record.address ^ (record.address + record.size - 1)) & ~PageMask) != 0) {
            memory.WriteBlock(record.address, &record.value, record.size); // crosses a page
            continue;
        }
        switch (record.size) {
        case 1:
            memory.Write8(record.address, static_cast<u8>(record.value));
            break;
        case 2:
            memory.Write16(record.address, static_cast<u16>(record.value));
            break;
        case 4:
            memory.Write32(record.address, static_cast<u32>(record.value));
            break;
        default:
            memory.Write64(record.address, record.value);
            break;
        }
    }
    state = after;
    return steps;
}

} // namespace Core::Hv::StoreBatch
