// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/native_indirect_dimensions.h"
#include "video_core/native_indirect_draw.h"
#include "video_core/native_qmd.h"

namespace {
using Scheduler = Tegra::NativeQmdScheduler;
using Address = Scheduler::Address;
using Word = Scheduler::Word;
using Descriptor = Scheduler::Descriptor;

enum class Event { Dispatch, Release };

struct Record {
    Descriptor descriptor{};
    std::optional<Address> indirect_grid;
};

struct QmdMemory {
    Address Add(Word dependencies = 0) {
        static Address next_address = 0x400000;
        const Address address = next_address;
        next_address += 0x100;
        auto& descriptor = records[address].descriptor;
        descriptor[4] = dependencies << 14;
        descriptor[18] = 0x30;
        descriptor[24] = 0x800000;
        descriptor[25] = (1U << 30) | (1U << 23);
        descriptor[26] = 1;
        return address;
    }

    auto Reader() {
        return [this](Address address, Descriptor& descriptor, std::optional<Address>& grid) {
            ++reads;
            const auto it = records.find(address);
            if (it == records.end())
                return false;
            descriptor = it->second.descriptor;
            // A reader need only supply metadata when a grid has a GPU source.
            if (it->second.indirect_grid)
                grid = it->second.indirect_grid;
            return true;
        };
    }

    auto Releaser() {
        return [this](Address, Word payload, Word) {
            events.push_back(Event::Release);
            releases.push_back(payload);
            return true;
        };
    }

    auto Dispatcher() {
        return [this](const Descriptor& descriptor, std::optional<Address> grid) {
            events.push_back(Event::Dispatch);
            dispatched_grids.push_back(grid);
            dispatched_descriptors.push_back(descriptor);
            return true;
        };
    }

    std::unordered_map<Address, Record> records;
    std::vector<Event> events;
    std::vector<Word> releases;
    std::vector<std::optional<Address>> dispatched_grids;
    std::vector<Descriptor> dispatched_descriptors;
    unsigned reads{};
};

std::array<Word, 3> MakeInstruction(Word operation, Word source, Word immediate, bool end) {
    std::array<Word, 3> bits{};
    const auto set = [&](Word offset, Word size, Word value) {
        for (Word bit = 0; bit < size; ++bit) {
            if (value & (1U << bit))
                bits[(offset + bit) / 32] |= 1U << ((offset + bit) % 32);
        }
    };
    set(0, 1, end);
    set(5, 5, 24);
    set(10, 5, operation);
    set(15, 5, 24);
    set(20, 5, source);
    set(25, 5, 24);
    set(30, 16, immediate);
    set(51, 5, 24);
    set(56, 5, 24);
    set(61, 5, 24);
    return {bits[2], bits[1], bits[0]};
}

std::vector<Word> Program(std::initializer_list<std::array<Word, 3>> instructions) {
    std::vector<Word> code;
    for (const auto& instruction : instructions)
        code.insert(code.end(), instruction.begin(), instruction.end());
    return code;
}
} // namespace

TEST_CASE("Native QMD dispatches an indirect grid despite zero CPU dimensions",
          "[video_core][native_qmd]") {
    Scheduler scheduler;
    QmdMemory memory;
    const Address address = memory.Add();
    memory.records[address].indirect_grid = address + 0x30;

    REQUIRE(scheduler.Signal(address, 3, memory.Reader(), memory.Releaser(), memory.Dispatcher())
                .empty());
    CHECK(memory.reads == 2);
    REQUIRE(memory.dispatched_grids.size() == 1);
    CHECK(memory.dispatched_grids[0] == address + 0x30);
    CHECK(memory.dispatched_descriptors[0][12] == 0);
    CHECK(memory.events == std::vector{Event::Dispatch, Event::Release});
    CHECK(memory.releases == std::vector<Word>{1});
}

TEST_CASE("Native QMD retains legacy direct and empty grid callbacks", "[video_core][native_qmd]") {
    Scheduler scheduler;
    QmdMemory memory;
    const Address address = memory.Add();
    const auto read = [&](Address source, Descriptor& descriptor) {
        descriptor = memory.records.at(source).descriptor;
        return true;
    };
    unsigned dispatches{};
    const auto dispatch = [&](const Descriptor& descriptor) {
        ++dispatches;
        CHECK(descriptor[12] == 2);
        return true;
    };
    REQUIRE(scheduler.Signal(address, 3, read, memory.Releaser(), dispatch).empty());
    CHECK(dispatches == 0);
    CHECK(memory.releases == std::vector<Word>{1});

    auto& descriptor = memory.records[address].descriptor;
    descriptor[12] = 2;
    descriptor[13] = descriptor[14] = 1;
    REQUIRE(scheduler.Signal(address, 3, read, memory.Releaser(), dispatch).empty());
    CHECK(dispatches == 1);
    CHECK(memory.releases == std::vector<Word>{1, 1});
}

TEST_CASE("Native QMD reloads indirect metadata and releases when another channel unblocks it",
          "[video_core][native_qmd]") {
    Scheduler producer;
    Scheduler consumer;
    QmdMemory memory;
    const Address address = memory.Add(1);
    memory.records[address].indirect_grid = 0x900000;
    REQUIRE(producer.Signal(address, 3, memory.Reader(), memory.Releaser(), memory.Dispatcher())
                .empty());
    CHECK(memory.reads == 1);
    CHECK(memory.events.empty());

    memory.records[address].indirect_grid = 0xa00000;
    memory.records[address].descriptor[26] = 42;
    REQUIRE(consumer.Signal(address, 7, memory.Reader(), memory.Releaser(), memory.Dispatcher())
                .empty());
    CHECK(memory.reads == 2);
    REQUIRE(memory.dispatched_grids.size() == 1);
    CHECK(memory.dispatched_grids[0] == 0xa00000);
    CHECK(memory.events == std::vector{Event::Dispatch, Event::Release});
    CHECK(memory.releases == std::vector<Word>{42});
}

TEST_CASE("Native QMD forgets indirect metadata when a deferred grid is overwritten",
          "[video_core][native_qmd]") {
    Scheduler scheduler;
    QmdMemory memory;
    const Address address = memory.Add(1);
    memory.records[address].indirect_grid = 0x900000;
    REQUIRE(scheduler.Signal(address, 3, memory.Reader(), memory.Releaser(), memory.Dispatcher())
                .empty());
    memory.records[address].indirect_grid.reset();

    SECTION("A zero CPU grid completes without a dispatch") {
        REQUIRE(
            scheduler.Signal(address, 7, memory.Reader(), memory.Releaser(), memory.Dispatcher())
                .empty());
        CHECK(memory.dispatched_grids.empty());
        CHECK(memory.events == std::vector{Event::Release});
    }
    SECTION("A nonzero CPU grid dispatches directly") {
        auto& descriptor = memory.records[address].descriptor;
        descriptor[12] = 3;
        descriptor[13] = descriptor[14] = 1;
        REQUIRE(
            scheduler.Signal(address, 7, memory.Reader(), memory.Releaser(), memory.Dispatcher())
                .empty());
        REQUIRE(memory.dispatched_grids.size() == 1);
        CHECK_FALSE(memory.dispatched_grids[0].has_value());
        CHECK(memory.dispatched_descriptors[0][12] == 3);
        CHECK(memory.events == std::vector{Event::Dispatch, Event::Release});
    }
    CHECK(memory.releases == std::vector<Word>{1});
}

TEST_CASE("Native QMD chains retain distinct indirect grids and release order",
          "[video_core][native_qmd]") {
    Scheduler scheduler;
    QmdMemory memory;
    const Address first = memory.Add();
    const Address second = memory.Add();
    memory.records[first].indirect_grid = first + 0x30;
    memory.records[second].indirect_grid = second + 0x30;
    auto& descriptor = memory.records[first].descriptor;
    descriptor[15] = static_cast<Word>(second >> 8);
    descriptor[16] = (3U << 1) | 1;
    memory.records[second].descriptor[26] = 2;

    REQUIRE(scheduler.Signal(first, 3, memory.Reader(), memory.Releaser(), memory.Dispatcher())
                .empty());
    REQUIRE(memory.dispatched_grids.size() == 2);
    CHECK(memory.dispatched_grids[0] == first + 0x30);
    CHECK(memory.dispatched_grids[1] == second + 0x30);
    CHECK(memory.events ==
          std::vector{Event::Dispatch, Event::Release, Event::Dispatch, Event::Release});
    CHECK(memory.releases == std::vector<Word>{1, 2});
}

TEST_CASE("Native QMD cannot pass unknown indirect dimensions to a legacy dispatcher",
          "[video_core][native_qmd]") {
    Scheduler scheduler;
    QmdMemory memory;
    const Address address = memory.Add();
    auto& record = memory.records[address];
    record.indirect_grid = address + 0x30;
    record.descriptor[12] = record.descriptor[13] = record.descriptor[14] = 1;
    unsigned dispatches{};
    const auto dispatch = [&](const Descriptor&) {
        ++dispatches;
        return true;
    };

    CHECK(scheduler.Signal(address, 3, memory.Reader(), memory.Releaser(), dispatch) ==
          "native shader dispatch required");
    CHECK(dispatches == 0);
    CHECK(memory.releases == std::vector<Word>{1});
}

TEST_CASE(
    "Native dimension setter recognition checks every instruction word and supports relocation",
    "[video_core][native_qmd][native_indirect]") {
    const std::array<Word, 6> setter{0x00000087, 0xb9c7c008, 0x399c7f01,
                                     0x00000003, 0x18c00008, 0xb99c7f00};
    CHECK(Tegra::IsNativeDimensionsSetter(setter, 0));
    CHECK_FALSE(Tegra::IsNativeDimensionsSetter(std::span{setter}.first(5), 0));
    CHECK_FALSE(Tegra::IsNativeDimensionsSetter(setter, 1));
    std::vector<Word> relocated(9);
    relocated.insert(relocated.end(), setter.begin(), setter.end());
    CHECK(Tegra::IsNativeDimensionsSetter(relocated, 3));
    for (std::size_t word = 0; word < setter.size(); ++word) {
        auto changed = setter;
        changed[word] ^= 1;
        CHECK_FALSE(Tegra::IsNativeDimensionsSetter(changed, 0));
    }
    Tegra::TuringMacroInterpreter interpreter;
    std::vector<Word> arguments{123, 456, 789};
    const auto result = interpreter.Execute(
        setter, 0, arguments, [](Word) { return 0U; }, [](Word, Word) { return false; });
    REQUIRE(result.success);
    CHECK(result.consumed == 3);
    CHECK(interpreter.dram[0x20] == 123);
    CHECK(interpreter.dram[0x21] == 456);
    CHECK(interpreter.dram[0x22] == 789);
}

TEST_CASE("Native dimension access checks branches and delay slots conservatively",
          "[video_core][native_qmd][native_indirect]") {
    const auto nop = MakeInstruction(0, 24, 0, false);
    const auto end = MakeInstruction(0, 24, 0, true);
    const auto read = MakeInstruction(30, 25, 0x20, true);
    CHECK_FALSE(Tegra::NativeMacroMayAccessDimensions(Program({end, nop, read, nop}), 0));
    CHECK(Tegra::NativeMacroMayAccessDimensions(Program({end, read}), 0));
    CHECK_FALSE(Tegra::NativeMacroMayAccessDimensions(
        Program({MakeInstruction(30, 25, 0x27, true), nop}), 0));
    CHECK(
        Tegra::NativeMacroMayAccessDimensions(Program({MakeInstruction(30, 0, 0, true), nop}), 0));
    CHECK(Tegra::NativeMacroMayAccessDimensions(Program({MakeInstruction(31, 25, 0x21, true), nop}),
                                                0));
    CHECK(Tegra::NativeMacroMayAccessDimensions(
        Program({MakeInstruction(29, 24, 0x8004, false), end, nop, nop, read, nop}), 0));
    CHECK(Tegra::NativeMacroMayAccessDimensions(Program({nop}), 0));
}

TEST_CASE("Native dimension access cache follows code generations and storage changes",
          "[video_core][native_qmd][native_indirect]") {
    Tegra::NativeDimensionsAccessCache cache;
    const auto nop = MakeInstruction(0, 24, 0, false);
    auto code = Program({MakeInstruction(30, 25, 0x27, true), nop});
    CHECK_FALSE(cache.MayAccess(code, 0, 1));
    const auto read = MakeInstruction(30, 25, 0x20, true);
    std::copy(read.begin(), read.end(), code.begin());
    CHECK(cache.MayAccess(code, 0, 2));
    const auto different = Program({MakeInstruction(30, 25, 0x27, true), nop});
    CHECK_FALSE(cache.MayAccess(different, 0, 2));
}

TEST_CASE("Native macro extended emitters receive the executed PC and output lane",
          "[video_core][native_qmd][native_indirect]") {
    auto first = MakeInstruction(0, 24, 0x5f7, true);
    // Method=imm0, value=load0; method=imm1, value=load1.
    first[0] |= (5U << 18) | (3U << 21) | (6U << 25) | (4U << 28);
    first[0] |= 0x5f8U << 2;
    auto delay = MakeInstruction(0, 24, 0x585, false);
    delay[0] |= (5U << 18) | (8U << 21);
    const auto code = Program({first, delay});
    std::vector<Word> arguments{11, 22};
    std::vector<std::tuple<Word, Word, Word, Word>> outputs;
    Tegra::TuringMacroInterpreter interpreter;
    const auto result = interpreter.Execute(
        code, 0, arguments, [](Word) { return 0U; },
        [&](Word method, Word value, Word pc, Word lane) {
            outputs.emplace_back(method, value, pc, lane);
            return true;
        });
    REQUIRE(result.success);
    REQUIRE(outputs.size() == 3);
    CHECK(outputs[0] == std::tuple<Word, Word, Word, Word>{0x5f7, 11, 0, 0});
    CHECK(outputs[1] == std::tuple<Word, Word, Word, Word>{0x5f8, 22, 0, 1});
    CHECK(outputs[2] == std::tuple<Word, Word, Word, Word>{0x585, 0, 1, 0});
    std::vector<std::pair<Word, Word>> legacy_outputs;
    const auto legacy = interpreter.Execute(
        code, 0, arguments, [](Word) { return 0U; },
        [&](Word method, Word value) {
            legacy_outputs.emplace_back(method, value);
            return true;
        });
    REQUIRE(legacy.success);
    REQUIRE(legacy_outputs.size() == outputs.size());
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        CHECK(legacy_outputs[i].first == std::get<0>(outputs[i]));
        CHECK(legacy_outputs[i].second == std::get<1>(outputs[i]));
    }
}

TEST_CASE("Native multi-draw guard checks code, signed count and exact contiguous payload",
          "[video_core][native_qmd][native_indirect]") {
    const auto code = Tegra::NativeMultiDrawInstructions;
    CHECK(Tegra::IsNativeMultiDraw(code, 0));
    CHECK_FALSE(Tegra::IsNativeMultiDraw(std::span{code}.first(code.size() - 1), 0));
    for (size_t word = 0; word < code.size(); ++word) {
        auto changed = code;
        changed[word] ^= 1;
        CHECK_FALSE(Tegra::IsNativeMultiDraw(changed, 0));
    }
    std::vector<Word> relocated(21);
    relocated.insert(relocated.end(), code.begin(), code.end());
    CHECK(Tegra::IsNativeMultiDraw(relocated, 7));
    std::array<Word, 5> prefix{0, 76, 4, 0, 76};
    REQUIRE(Tegra::NativeMultiDrawCount(prefix, 380) == 76);
    CHECK_FALSE(Tegra::NativeMultiDrawCount(prefix, 379));
    CHECK_FALSE(Tegra::NativeMultiDrawCount(prefix, 381));
    prefix[4] = 3;
    CHECK(Tegra::NativeMultiDrawCount(prefix, 15) == 3);
    prefix[1] = 2;
    CHECK(Tegra::NativeMultiDrawCount(prefix, 10) == 2);
    for (const auto index : {0U, 3U}) {
        auto unsupported = prefix;
        unsupported[index] = 1;
        CHECK_FALSE(Tegra::NativeMultiDrawCount(unsupported, 10));
    }
    for (const auto index : {1U, 4U}) {
        for (const Word invalid : {0U, 0x80000000U, 0xffffffffU}) {
            auto unsupported = prefix;
            unsupported[index] = invalid;
            CHECK_FALSE(Tegra::NativeMultiDrawCount(unsupported, 10));
        }
    }
}

TEST_CASE("Native multi-draw deferred register summary agrees with the native interpreter",
          "[video_core][native_qmd][native_indirect]") {
    for (Word first_instances = 0; first_instances <= 3; ++first_instances) {
        for (Word last_instances = 0; last_instances <= 3; ++last_instances) {
            std::vector<Word> args{0,  3, 4,   0, 3,  17, first_instances, 101, 7,  11,
                                   21, 0, 201, 9, 13, 31, last_instances,  301, 15, 19};
            Tegra::TuringMacroInterpreter interpreter;
            std::unordered_map<Word, Word> registers;
            registers[0x5f8] = 123;
            registers[0x586] = 456;
            registers[0x585] = 789;
            unsigned ends{};
            std::vector<Word> draw_ids;
            const auto result = interpreter.Execute(
                Tegra::NativeMultiDrawInstructions, 0, args, [](Word) { return 0U; },
                [&](Word method, Word value) {
                    registers[method] = value;
                    if (method == 0x585)
                        ++ends;
                    if (method == 0x8e6)
                        draw_ids.push_back(value);
                    return true;
                });
            REQUIRE(result.success);
            REQUIRE(result.consumed == args.size());
            const auto summary = Tegra::SummarizeNativeMultiDraw(std::span{args}.subspan(5));
            CHECK(summary.first_index == registers[0x5f7]);
            CHECK(ends == first_instances + last_instances);
            if (summary.last_draw) {
                const auto& draw = *summary.last_draw;
                CHECK(registers[0x5f8] == draw[0]);
                CHECK(registers[0x586] == (4U | (draw[1] > 1 ? 1U << 26 : 0)));
                CHECK(registers[0x585] == 0);
            } else {
                CHECK(registers[0x5f8] == 123);
                CHECK(registers[0x586] == 456);
                CHECK(registers[0x585] == 789);
            }
            CHECK(registers[0x446] == 0);
            CHECK(registers[0x50d] == 0);
            CHECK(registers[0x50e] == 0);
            CHECK(registers[0x8e3] == 0x640);
            CHECK(registers.at(0x8e4) == 0);
            CHECK(registers.at(0x8e5) == 0);
            CHECK(registers.at(0x8e6) == 0);
            CHECK(draw_ids == std::vector<Word>{0, 1, 2, 0});
        }
    }
}

TEST_CASE("Native indirect retirement stops at an unfinished prefix without observing later data",
          "[video_core][native_qmd][native_indirect]") {
    struct Pending {
        Word words{5};
        std::array<Word, 5> data;
        bool ready{};
    };
    std::vector<Pending> pending{
        {5, {17, 2, 101, 7, 11}, true},
        {5, {21, 0, 201, 9, 13}, false},
        {5, {31, 3, 301, 15, 19}, true},
    };
    Word first_index{};
    std::optional<std::array<Word, 5>> last_draw;
    unsigned reads{};
    const auto read = [&](const Pending& entry, std::span<Word> words) {
        ++reads;
        if (!entry.ready)
            return false;
        std::copy(entry.data.begin(), entry.data.end(), words.begin());
        return true;
    };
    const auto apply = [&](const Pending&, const Tegra::NativeMultiDrawFinalState& result) {
        first_index = result.first_index;
        if (result.last_draw)
            last_draw = result.last_draw;
    };
    CHECK(Tegra::RetireNativeIndirectPrefix(pending, read, apply) == 1);
    REQUIRE(pending.size() == 2);
    CHECK(reads == 2);
    CHECK(first_index == 101);
    REQUIRE(last_draw);
    CHECK((*last_draw)[0] == 17);
    CHECK(Tegra::RetireNativeIndirectPrefix(pending, read, apply) == 0);
    CHECK(first_index == 101);
    pending[0].ready = true;
    pending[1].ready = false;
    CHECK(Tegra::RetireNativeIndirectPrefix(pending, read, apply) == 1);
    CHECK(first_index == 201);
    CHECK((*last_draw)[0] == 17);
    pending[0].ready = true;
    CHECK(Tegra::RetireNativeIndirectPrefix(pending, read, apply) == 1);
    CHECK(pending.empty());
    CHECK(first_index == 301);
    CHECK((*last_draw)[0] == 31);
}

TEST_CASE(
    "Native indirect long history retires incrementally and retains zero-instance inheritance",
    "[video_core][native_qmd][native_indirect]") {
    struct Pending {
        Word words{5};
        Word sequence{};
    };
    std::vector<Pending> pending;
    for (Word i = 1; i <= 2048; ++i)
        pending.push_back({5, i});
    Word completed{};
    Word first_index{};
    Word inherited_count{999};
    Word inherited_instances{3};
    for (completed = 1; completed <= 2048; completed += 31) {
        const auto retired = Tegra::RetireNativeIndirectPrefix(
            pending,
            [&](const Pending& entry, std::span<Word> output) {
                if (entry.sequence > completed)
                    return false;
                output[0] = entry.sequence * 7;
                output[1] = entry.sequence % 127 == 0 ? 2 : 0;
                output[2] = entry.sequence;
                output[3] = output[4] = 0;
                return true;
            },
            [&](const Pending&, const Tegra::NativeMultiDrawFinalState& result) {
                first_index = result.first_index;
                if (result.last_draw) {
                    inherited_count = (*result.last_draw)[0];
                    inherited_instances = (*result.last_draw)[1];
                }
            });
        CHECK(retired == (completed == 1 ? 1 : 31));
        CHECK(first_index == completed);
        CHECK(inherited_count == (completed < 127 ? 999 : (completed / 127) * 127 * 7));
        CHECK(inherited_instances == (completed < 127 ? 3 : 2));
        REQUIRE_FALSE(pending.empty());
        CHECK(pending.front().sequence == completed + 1);
    }
}

TEST_CASE("Native single indexed draw has exact code and preserves the draw-ID slot",
          "[video_core][native_qmd][native_indirect]") {
    const auto code = Tegra::NativeIndexedDrawInstructions;
    CHECK(Tegra::IsNativeIndexedDraw(code, 0));
    CHECK_FALSE(Tegra::IsNativeIndexedDraw(std::span{code}.first(code.size() - 1), 0));
    for (size_t word = 0; word < code.size(); ++word) {
        auto changed = code;
        changed[word] ^= 1;
        CHECK_FALSE(Tegra::IsNativeIndexedDraw(changed, 0));
    }
    for (Word instances = 0; instances <= 3; ++instances) {
        std::vector<Word> args{4, 17, instances, 101, 0xfffffff9U, 11};
        Tegra::TuringMacroInterpreter interpreter;
        std::unordered_map<Word, Word> registers{
            {0x5f8, 123}, {0x586, 456}, {0x585, 789}, {0x8e6, 0xface}};
        unsigned ends{}, draw_id_writes{};
        const auto result = interpreter.Execute(
            code, 0, args, [](Word) { return 0U; },
            [&](Word method, Word value) {
                registers[method] = value;
                if (method == 0x585)
                    ++ends;
                if (method == 0x8e6)
                    ++draw_id_writes;
                return true;
            });
        REQUIRE(result.success);
        REQUIRE(result.consumed == args.size());
        const auto summary = Tegra::SummarizeNativeMultiDraw(std::span{args}.subspan(1));
        CHECK(summary.first_index == registers[0x5f7]);
        CHECK(ends == instances);
        if (summary.last_draw) {
            const auto& draw = *summary.last_draw;
            CHECK(draw[3] == 0xfffffff9U);
            CHECK(registers[0x5f8] == draw[0]);
            CHECK(registers[0x586] == (4U | (draw[1] > 1 ? 1U << 26 : 0)));
            CHECK(registers[0x585] == 0);
        } else {
            CHECK(registers[0x5f8] == 123);
            CHECK(registers[0x586] == 456);
            CHECK(registers[0x585] == 789);
        }
        CHECK(registers.at(0x446) == 0);
        CHECK(registers.at(0x50d) == 0);
        CHECK(registers.at(0x50e) == 0);
        CHECK(registers.at(0x8e3) == 0x640);
        CHECK(registers.at(0x8e4) == 0);
        CHECK(registers.at(0x8e5) == 0);
        CHECK(registers.at(0x8e6) == 0xface);
        CHECK(draw_id_writes == 0);
    }
}

namespace {
constexpr Word ReleaseEnable = 1U << 23;
constexpr Word ReleaseOneWord = 1U << 30;
constexpr Word ReleaseReduction = 1U << 26;

struct ReleasedSlot {
    Address address;
    Word payload;
    Word flags;
    bool operator==(const ReleasedSlot&) const = default;
};

struct ReleaseLaunch {
    std::string_view error;
    std::vector<ReleasedSlot> released;
};

Descriptor MakeReleaseQmd() {
    Descriptor qmd{};
    qmd[18] = 0x30;
    return qmd;
}

void SetRelease(Descriptor& qmd, Word base, Word address, Word flags, Word payload) {
    qmd[base] = address;
    qmd[base + 1] = flags;
    qmd[base + 2] = payload;
}

ReleaseLaunch ScheduleReleases(Scheduler& scheduler, Address address,
                               const std::unordered_map<Address, Descriptor>& memory) {
    ReleaseLaunch launch;
    launch.error = scheduler.Signal(
        address, 3,
        [&](Address qmd_address, Descriptor& descriptor) {
            const auto it = memory.find(qmd_address);
            if (it == memory.end()) {
                return false;
            }
            descriptor = it->second;
            return true;
        },
        [&](Address destination, Word payload, Word flags) {
            launch.released.push_back({destination, payload, flags});
            return true;
        });
    return launch;
}
} // Anonymous namespace

TEST_CASE("An undecodable QMD release slot keeps the other releases and the dependent QMD",
          "[video_core][native_qmd]") {
    // Upstream #400: both channels wait on 0x1b18871010, released by slot 0 of this QMD.
    constexpr Address first = 0x1b19635400;
    constexpr Address second = 0x1b19635500;
    auto qmd = MakeReleaseQmd();
    SetRelease(qmd, 24, 0x18871010, 0x4088001b, 6);
    SetRelease(qmd, 52, 0x18871020, ReleaseEnable | ReleaseOneWord | (1U << 29) | 0x1b, 7);
    qmd[15] = Word(second >> 8);
    qmd[16] = 1 | (1U << 1);
    auto dependent = MakeReleaseQmd();
    SetRelease(dependent, 24, 0x18871030, ReleaseEnable | ReleaseOneWord | 0x1b, 8);

    Scheduler scheduler;
    const auto launch = ScheduleReleases(scheduler, first, {{first, qmd}, {second, dependent}});
    REQUIRE(launch.error == "unsupported QMD release format");
    REQUIRE(launch.released == std::vector<ReleasedSlot>{
                                   {0x1b18871010, 6, 0x4088001b},
                                   {0x1b18871030, 8, ReleaseEnable | ReleaseOneWord | 0x1b},
                               });
}

TEST_CASE("Timestamped, reduction, signed and interrupting QMD releases are performed",
          "[video_core][native_qmd]") {
    constexpr Address address = 0x20000;
    constexpr Word four_words = ReleaseEnable;
    constexpr Word increment = ReleaseEnable | ReleaseOneWord | ReleaseReduction | (3U << 20);
    constexpr Word signed_max_trap =
        ReleaseEnable | ReleaseOneWord | ReleaseReduction | (1U << 24) | (2U << 20) | (1U << 27);
    auto qmd = MakeReleaseQmd();
    SetRelease(qmd, 24, 0x1000, four_words, 1);
    SetRelease(qmd, 28, 0x1010, increment, 2);
    SetRelease(qmd, 52, 0x1020, signed_max_trap, 3);

    Scheduler scheduler;
    const auto launch = ScheduleReleases(scheduler, address, {{address, qmd}});
    REQUIRE(launch.error.empty());
    REQUIRE(launch.released == std::vector<ReleasedSlot>{
                                   {0x1000, 1, four_words},
                                   {0x1010, 2, increment},
                                   {0x1020, 3, signed_max_trap},
                               });
}

TEST_CASE("Skipped QMD release slots are reported with their raw words",
          "[video_core][native_qmd]") {
    constexpr Address address = 0x30000;
    constexpr Word two_words = ReleaseEnable | (2U << 30);
    constexpr Word reserved_size = ReleaseEnable | (3U << 30);
    constexpr Word timestamped_reduction = ReleaseEnable | ReleaseReduction;
    auto qmd = MakeReleaseQmd();
    SetRelease(qmd, 24, 0x2000, two_words, 1);
    SetRelease(qmd, 28, 0x2010, reserved_size, 2);
    SetRelease(qmd, 52, 0x2020, timestamped_reduction, 3);

    Scheduler scheduler;
    std::vector<std::array<Word, 6>> skipped;
    scheduler.skipped_release = [&](Address qmd_address, std::size_t slot,
                                    std::span<const Word, 4> words) {
        skipped.push_back({Word(qmd_address), Word(slot), words[0], words[1], words[2], words[3]});
    };
    const auto launch = ScheduleReleases(scheduler, address, {{address, qmd}});
    REQUIRE(launch.error == "unsupported QMD release format");
    REQUIRE(launch.released.empty());
    REQUIRE(skipped == std::vector<std::array<Word, 6>>{
                           {Word(address), 0, 0x2000, two_words, 1, 0},
                           {Word(address), 1, 0x2010, reserved_size, 2, 0},
                           {Word(address), 2, 0x2020, timestamped_reduction, 3, 0},
                       });
}
