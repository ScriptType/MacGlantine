// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <sys/mman.h>

#include <oaknut/oaknut.hpp>

#include "video_core/macro_turing.h"

namespace Tegra {

// AArch64 code for the TU104/GA10x MME, the port of the x86-64 TuringMacroJit
// (macro_turing_jit.h): every instruction of the uploaded macro memory compiled once (each a
// block that falls through to the next one, branches and loops through a jump table), with the
// semantics of TuringMacroInterpreter::Execute. Emits (method writes) and register reads call
// back into C++. On the GPU thread it replaces the macro memo and the interpreter: title 1
// calls macros ~1,000,000 times a second, and the memo's lookups, replays and stores and the
// interpreter for its misses were ~13% of the GPU thread.
class TuringMacroJit {
public:
    using Word = std::uint32_t;
    using Result = TuringMacroInterpreter::Result;

    /// Writes the compiled code drops itself instead of calling emit, as
    /// Maxwell3D::MacroStateWrite drops them: a state register (`state_methods`) that already
    /// holds the value, by shadow RAM mode (`*mode`, Maxwell3D::MacroSkip: 0 none, 1 plain,
    /// 2 track, 3 replay; read at every write). `skipped` (verification) is called for each one
    /// dropped; `dropped` counts them.
    struct SkipTables {
        const std::uint8_t* mode;
        const std::uint8_t* state_methods; ///< SkipRegisters entries
        const Word* registers;
        const Word* shadow;
        void* user;
        void (*skipped)(void* user, Word method, Word value);
        std::uint64_t dropped;
    };

    struct State {
        std::array<Word, 24> regs;
        Word carry;
        Word loop_count;
        Word loop_start;
        Word loop_end;
        Word next_pc;
        Word steps;
        Word start;
        Word consumed;
        Word params_size;
        Word scratch_x; ///< Lane 1's operands when read before lane 0 commits
        Word scratch_y;
        std::uint8_t end_next;
        std::uint8_t stopped;
        std::uint8_t cancel_end;
        std::uint8_t pad;
        const Word* params;
        Word* dram;
        const std::int32_t* table;
        void* user;
        Word (*emit)(State*, Word method, Word value);
        Word (*read)(State*, Word address);
        const std::vector<Word>* fifo;
        // Writes dropped without calling emit (SkipTables).
        const std::uint8_t* skip_mode;
        const std::uint8_t* state_methods;
        const Word* registers;
        const Word* shadow;
        Word (*skipped)(State*, Word method, Word value);
        SkipTables* skip;
        Word inline_skipped;
    };

    enum Error : Word {
        None = 0,
        FifoUnderflow,
        InvalidSource,
        InvalidDestination,
        UnsupportedExtended,
        InvalidMerge,
        InvalidLoop,
        DataRamReadOutOfBounds,
        DataRamWriteOutOfBounds,
        InvalidOutput,
        UnsupportedEmit,
        OutsideCode,
        StepLimit,
        NumErrors,
    };

    static std::string_view ErrorText(Word error) {
        constexpr std::array<std::string_view, NumErrors> texts{
            "",
            "parameter FIFO underflow",
            "invalid source register",
            "invalid destination register",
            "unsupported extended operation",
            "invalid merge destination",
            "invalid loop",
            "data RAM read out of bounds",
            "data RAM write out of bounds",
            "invalid output selector",
            "unsupported emitted method",
            "instruction outside uploaded RAM",
            "instruction limit exceeded",
        };
        return error < texts.size() ? texts[error] : "unknown";
    }

    TuringMacroJit() = default;
    TuringMacroJit(const TuringMacroJit&) = delete;
    TuringMacroJit& operator=(const TuringMacroJit&) = delete;
    ~TuringMacroJit() {
        if (memory != nullptr) {
            munmap(memory, CodeBytes);
        }
    }

    /// Compiles `code` (3 words per instruction) when it differs from what was compiled. False
    /// when there is no compiled code to run (no executable memory, or the code did not
    /// compile); a generation that failed is not tried again.
    bool Prepare(std::span<const Word> code, std::uint64_t generation) {
#ifndef NDEBUG
        // The thread that compiled is the one that runs the code (the write protection of
        // MAP_JIT memory is per thread).
        assert(entry == nullptr || owner == std::this_thread::get_id());
#endif
        if (generation == compiled_generation) {
            return entry != nullptr;
        }
        if (generation == failed_generation) {
            return false;
        }
        // Uploads often rewrite the words they hold (the generation counts words written).
        if (entry != nullptr && std::ranges::equal(code, compiled_code)) {
            compiled_generation = generation;
            return true;
        }
        entry = nullptr;
        compiled_generation = ~std::uint64_t{0};
        compiled_code.clear();
        if (memory == nullptr) {
            void* const mapped = mmap(nullptr, CodeBytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                                      MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
            if (mapped == MAP_FAILED) {
                failed_generation = generation;
                return false;
            }
            memory = static_cast<std::uint32_t*>(mapped);
        }
        const auto begin = std::chrono::steady_clock::now();
        bool compiled = false;
        try {
            const WritableScope writable;
            compiled = Generate(code);
        } catch (...) { // oaknut's range errors, bad_alloc
            compiled = false;
        }
        compile_us += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begin)
                .count());
        ++compiles;
        if (!compiled) {
            failed_generation = generation;
            return false;
        }
        // The jump table and the code, written from the start of the memory.
        sys_icache_invalidate(memory, compiled_bytes);
        compiled_code.assign(code.begin(), code.end());
        compiled_generation = generation;
        entry = reinterpret_cast<Word (*)(State*)>(memory + entry_word);
#ifndef NDEBUG
        owner = std::this_thread::get_id();
#endif
        return true;
    }

    /// Runs the call from `start`. The FIFO is `parameters` until an emit leaves words in `fifo`
    /// (MME_DMA_READ_FIFOED: `parameters` and what it appended), which `fifo` then is.
    template <typename Read, typename Emit>
    Result Execute(Word start, std::span<const Word> parameters, const std::vector<Word>& fifo,
                   std::span<Word> data_ram, Read read, Emit emit, SkipTables* skip = nullptr) {
        State state;
        state.regs.fill(0);
        state.carry = 0;
        state.loop_count = state.loop_start = state.loop_end = 0;
        state.next_pc = 0;
        state.consumed = 0;
        state.end_next = state.stopped = state.cancel_end = 0;
        state.start = start;
        state.steps = 1000000;
        state.params = parameters.data();
        state.params_size = static_cast<Word>(parameters.size());
        state.dram = data_ram.data();
        state.table = reinterpret_cast<const std::int32_t*>(memory);
        state.fifo = &fifo;
        Thunks<Read, Emit> thunks{read, emit};
        state.user = &thunks;
        state.emit = &Thunks<Read, Emit>::CallEmit;
        state.read = &Thunks<Read, Emit>::CallRead;
        static constexpr std::uint8_t NoSkip = 0;
        state.skip_mode = skip != nullptr ? skip->mode : &NoSkip;
        state.state_methods = skip != nullptr ? skip->state_methods : nullptr;
        state.registers = skip != nullptr ? skip->registers : nullptr;
        state.shadow = skip != nullptr ? skip->shadow : nullptr;
        state.skipped = skip != nullptr && skip->skipped != nullptr ? &CallSkipped : nullptr;
        state.skip = skip;
        state.inline_skipped = 0;
        const Word error = entry(&state);
        if (skip != nullptr) {
            skip->dropped += state.inline_skipped;
        }
        if (error == None) {
            return {true, 0, state.consumed, {}};
        }
        return {false, 0, state.consumed, ErrorText(error)};
    }

    /// Methods below this can be dropped (the 3D engine's registers).
    static constexpr Word SkipRegisters = 0xe00;

    std::uint64_t Compiles() const {
        return compiles;
    }
    std::uint64_t CompileMicroseconds() const {
        return compile_us;
    }
    std::size_t CompiledBytes() const {
        return compiled_bytes;
    }
    /// Whether the last failed compile failed because the code did not fit the buffer.
    bool LastCompileFull() const {
        return last_full;
    }

private:
    template <typename Read, typename Emit>
    struct Thunks {
        Read& read;
        Emit& emit;
        static Word CallEmit(State* state, Word method, Word value) {
            const bool ok = static_cast<Thunks*>(state->user)->emit(method, value);
            // MME_DMA_READ_FIFOED appends to the FIFO from inside the emit.
            if (const std::vector<Word>& fifo = *state->fifo; !fifo.empty()) {
                state->params = fifo.data();
                state->params_size = static_cast<Word>(fifo.size());
            }
            return ok ? 1 : 0;
        }
        static Word CallRead(State* state, Word address) {
            return static_cast<Thunks*>(state->user)->read(address);
        }
    };

    static Word CallSkipped(State* state, Word method, Word value) {
        state->skip->skipped(state->skip->user, method, value);
        return 1;
    }

    /// Makes this thread's MAP_JIT memory writable (not executable) while it lives.
    struct WritableScope {
        WritableScope() {
            pthread_jit_write_protect_np(0);
        }
        ~WritableScope() {
            pthread_jit_write_protect_np(1);
        }
        WritableScope(const WritableScope&) = delete;
        WritableScope& operator=(const WritableScope&) = delete;
    };

    /// Words of data RAM DREAD and DWRITE check their address against.
    static constexpr Word DataRamWords = 0xc00;
    static_assert(std::tuple_size_v<TuringMacroInterpreter::DataRam> == DataRamWords);

    using Decoded = TuringMacroInterpreter::Decoded;
    using WReg = oaknut::WReg;
    using Label = oaknut::Label;
    using Cond = oaknut::Cond;

    /// Executable memory, reused by every compile (the 10922 instructions of 0x8000 words take ~0.55 MiB).
    static constexpr std::size_t CodeBytes = std::size_t{4} << 20;
    /// Islands of dispatch, exit and error code are placed this often: conditional branches
    /// reach +-1 MiB.
    static constexpr std::ptrdiff_t IslandSpacing = 128 << 10;
    /// No instruction's code is near this long; past it the code does not fit.
    static constexpr std::ptrdiff_t MaxInstructionBytes = 16 << 10;

    /// Targets every instruction branches to, one copy per island within reach.
    struct Island {
        Label dispatch, success;
        std::array<Label, NumErrors> fail;
    };

    static constexpr std::size_t RegOffset(Word reg) {
        return offsetof(State, regs) + reg * sizeof(Word);
    }

    static bool IsFlow(Word op) {
        return op >= 23 && op <= 29;
    }

    // Registers: X19 State*, W20/W21 the instruction's FIFO loads, W22/W23 its ALU results,
    // W24 the FIFO words consumed, W25/W26 the method and its increment, X27/W28 the FIFO and
    // its size. W0-W7 and X8 scratch.
    class Generator {
    public:
        Generator(std::uint32_t* memory_, const std::vector<Decoded>& decoded_)
            : memory{memory_}, c{memory_}, decoded{decoded_},
              count{static_cast<Word>(decoded_.size())} {}

        bool Run(std::size_t& entry_word, std::size_t& bytes) {
            using namespace oaknut::util;
            labels.resize(count);
            Analyze();
            // The jump table: each instruction's code offset from the table (patched below).
            for (Word pc = 0; pc < count; ++pc) {
                c.dw(0);
            }
            c.align(16);
            entry_word = static_cast<std::size_t>(c.offset()) / 4;
            islands.emplace_back();
            c.STP(X29, X30, SP, PRE_INDEXED, -96);
            c.MOV(X29, SP);
            c.STP(X19, X20, SP, 16);
            c.STP(X21, X22, SP, 32);
            c.STP(X23, X24, SP, 48);
            c.STP(X25, X26, SP, 64);
            c.STP(X27, X28, SP, 80);
            c.MOV(X19, X0);
            c.MOV(W24, WZR);
            c.MOV(W25, WZR);
            c.MOV(W26, WZR);
            LoadFifo();
            c.LDR(W0, X19, offsetof(State, start));
            Dispatch(false);
            for (Word pc = 0; pc < count; ++pc) {
                if (c.offset() + MaxInstructionBytes >= static_cast<std::ptrdiff_t>(CodeBytes)) {
                    full = true;
                    return false;
                }
                const bool island = c.offset() - last_island >= IslandSpacing || pc + 1 == count;
                c.l(labels[pc]);
                Instruction(pc, decoded[pc], !island);
                if (island) {
                    EmitIsland();
                }
            }
            c.l(leave);
            c.STR(W24, X19, offsetof(State, consumed));
            c.LDP(X27, X28, SP, 80);
            c.LDP(X25, X26, SP, 64);
            c.LDP(X23, X24, SP, 48);
            c.LDP(X21, X22, SP, 32);
            c.LDP(X19, X20, SP, 16);
            c.LDP(X29, X30, SP, POST_INDEXED, 96);
            c.RET();
            EmitStub();
            if (c.offset() >= static_cast<std::ptrdiff_t>(CodeBytes)) {
                full = true;
                return false;
            }
            for (Word pc = 0; pc < count; ++pc) {
                memory[pc] = static_cast<std::uint32_t>(labels[pc].offset());
            }
            bytes = static_cast<std::size_t>(c.offset());
            return true;
        }

        /// Whether Run failed because the code did not fit CodeBytes.
        bool full{};

    private:
        Island& Next() {
            return islands.back();
        }

        void EmitIsland() {
            using namespace oaknut::util;
            Island& island = islands.back();
            c.l(island.dispatch);
            Dispatch(true);
            c.l(island.success);
            c.MOV(W0, WZR);
            c.B(leave);
            for (Word error = 1; error < NumErrors; ++error) {
                c.l(island.fail[error]);
                c.MOV(W0, error);
                c.B(leave);
            }
            last_island = c.offset();
            islands.emplace_back();
        }

        // Jumps to instruction W0. Every backward edge comes through here, so the instruction
        // limit is counted here.
        void Dispatch(bool count_step) {
            using namespace oaknut::util;
            Island& island = Next();
            if (count_step) {
                c.LDR(W1, X19, offsetof(State, steps));
                c.SUBS(W1, W1, 1);
                c.STR(W1, X19, offsetof(State, steps));
                c.B(EQ, island.fail[StepLimit]);
            }
            Cmp(W0, count, W1);
            c.B(HS, island.fail[OutsideCode]);
            c.LDR(X2, X19, offsetof(State, table));
            c.LDRSW(X1, X2, W0, UXTW, 2);
            c.ADD(X1, X2, X1);
            c.BR(X1);
        }

        // Every emit calls this with the method in W1 and the value in W2: it drops a write
        // SkipTables allow (W0 = 1), else tail-calls emit. Clobbers W0-W8.
        void EmitStub() {
            using namespace oaknut::util;
            Label shadowed, skipped, hook, replay, slow;
            c.l(emit_stub);
            c.LDR(X3, X19, offsetof(State, skip_mode));
            c.LDRB(W3, X3);
            c.CBZ(W3, slow);
            Cmp(W1, SkipRegisters, W4);
            c.B(HS, slow);
            c.LDR(X4, X19, offsetof(State, state_methods));
            c.LDRB(W5, X4, W1, UXTW);
            c.CBZ(W5, slow);
            c.LDR(X4, X19, offsetof(State, registers));
            c.LDR(W5, X4, W1, UXTW, 2);
            c.CMP(W3, 1);
            c.B(NE, shadowed);
            // Plain: the register holds the value.
            c.CMP(W5, W2);
            c.B(NE, slow);
            c.l(skipped);
            Load(W6, offsetof(State, inline_skipped));
            c.ADD(W6, W6, 1);
            Store(W6, offsetof(State, inline_skipped));
            c.LDR(X8, X19, offsetof(State, skipped));
            c.CBNZ(X8, hook);
            c.MOV(W0, 1);
            c.RET();
            c.l(hook);
            c.MOV(X0, X19);
            c.BR(X8);
            c.l(shadowed);
            c.LDR(X4, X19, offsetof(State, shadow));
            c.LDR(W6, X4, W1, UXTW, 2);
            c.CMP(W3, 3);
            c.B(EQ, replay);
            // Track: the register and the shadow RAM hold the value.
            c.CMP(W5, W2);
            c.B(NE, slow);
            c.CMP(W6, W2);
            c.B(EQ, skipped);
            c.B(slow);
            // Replay: the register holds the shadow value.
            c.l(replay);
            c.CMP(W5, W6);
            c.B(EQ, skipped);
            c.l(slow);
            c.MOV(X0, X19);
            c.LDR(X8, X19, offsetof(State, emit));
            c.BR(X8);
        }

        // The FIFO after an emit (MME_DMA_READ_FIFOED appends to it).
        void LoadFifo() {
            using namespace oaknut::util;
            c.LDR(X27, X19, offsetof(State, params));
            c.LDR(W28, X19, offsetof(State, params_size));
        }

        void Fail(Error error) {
            c.B(Next().fail[error]);
        }

        void FailIf(Cond cond, Error error) {
            c.B(cond, Next().fail[error]);
        }

        // CMP with any immediate (`scratch` holds it when it does not encode).
        void Cmp(WReg reg, Word imm, WReg scratch) {
            if (oaknut::AddSubImm::is_valid(imm)) {
                c.CMP(reg, imm);
            } else {
                c.MOV(scratch, imm);
                c.CMP(reg, scratch);
            }
        }

        void Load(WReg dst, std::size_t offset) {
            c.LDR(dst, oaknut::util::X19, offset);
        }
        void Store(WReg src, std::size_t offset) {
            c.STR(src, oaknut::util::X19, offset);
        }
        void StoreImm(Word value, std::size_t offset, WReg scratch) {
            using namespace oaknut::util;
            if (value == 0) {
                c.STR(WZR, X19, offset);
                return;
            }
            c.MOV(scratch, value);
            c.STR(scratch, X19, offset);
        }
        void StoreByte(Word value, std::size_t offset, WReg scratch) {
            using namespace oaknut::util;
            if (value == 0) {
                c.STRB(WZR, X19, offset);
                return;
            }
            c.MOV(scratch, value);
            c.STRB(scratch, X19, offset);
        }

        // Where a loop can end (its back edge is checked only there), which instructions can
        // run right after an END (only those check for the end of the macro), and whether any
        // instruction reads the carry.
        void Analyze() {
            loop_end.assign(count, false);
            after_end.assign(count, false);
            const auto mark = [&](std::vector<bool>& set, std::int64_t pc) {
                if (pc >= 0 && pc < count) set[static_cast<std::size_t>(pc)] = true;
            };
            for (Word pc = 0; pc < count; ++pc) {
                for (Word lane = 0; lane < 2; ++lane) {
                    const Decoded& d = decoded[pc];
                    const Word op = d.op[lane];
                    carry_read |= op == 1 || op == 3 || op == 5;
                    if (op == 23 && d.imm[lane] >= 2 && pc + d.imm[lane] - 1 < count) {
                        loop_end[pc + d.imm[lane] - 1] = true;
                    }
                }
            }
            for (Word pc = 0; pc < count; ++pc) {
                const Decoded& d = decoded[pc];
                if (!d.end) continue;
                mark(after_end, std::int64_t{pc} + 1);
                for (Word lane = 0; lane < 2; ++lane) {
                    const Word imm = d.imm[lane];
                    switch (d.op[lane]) {
                    case 23: mark(after_end, std::int64_t{pc} + imm); break;
                    case 24: mark(after_end, std::int64_t{pc} + (imm & 0x7fff)); break;
                    case 25: case 26: case 27: case 28: case 29:
                        mark(after_end, std::int64_t{pc} + (std::int32_t(imm << 19) >> 19));
                        break;
                    default: break;
                    }
                }
            }
            // An END at a loop's last instruction can be followed by the loop's second one.
            for (Word pc = 0; pc < count; ++pc) {
                for (Word lane = 0; lane < 2; ++lane) {
                    const Decoded& d = decoded[pc];
                    if (d.op[lane] == 23 && d.imm[lane] >= 2) {
                        const Word end = pc + d.imm[lane] - 1;
                        if (end < count && decoded[end].end) mark(after_end, std::int64_t{pc} + 1);
                    }
                }
            }
        }

        // MME register `reg` as an operand of `lane`: the register holding it, loaded into
        // `scratch` unless it already is in one.
        WReg Get(WReg scratch, const Decoded& d, Word reg, Word lane) {
            using namespace oaknut::util;
            if (reg < 24) {
                Load(scratch, RegOffset(reg));
                return scratch;
            }
            switch (reg) {
            case 24: return WZR;
            case 25: c.MOV(scratch, Word(std::int32_t(std::int16_t(d.imm[lane])))); return scratch;
            case 26: c.MOV(scratch, Word(std::int32_t(std::int16_t(d.imm[1 - lane])))); return scratch;
            case 27: c.MOV(scratch, (d.imm[0] << 16) | d.imm[1]); return scratch;
            case 28: return W20;
            case 29: return W21;
            default: Fail(InvalidSource); return scratch;
            }
        }

        // `fall_through`: the next instruction's code follows this one's.
        void Instruction(Word pc, const Decoded& d, bool fall_through) {
            using namespace oaknut::util;
            // FIFO loads, in lane order. A load nothing reads is not made (Decode marks every
            // reader).
            for (Word i = 0; i < 2; ++i) {
                if (!d.load[i]) continue;
                c.CMP(W24, W28);
                FailIf(HS, FifoUnderflow);
                c.LDR(i == 0 ? W20 : W21, X27, W24, UXTW, 2);
                c.ADD(W24, W24, 1);
            }
            if (!d.pred_mode) {
                Body(pc, d, 15, fall_through);
                return;
            }
            Label when_false;
            const WReg predicate = Get(W0, d, d.pred_reg, 0);
            c.CBZ(predicate, when_false);
            Body(pc, d, d.mask_true, false);
            c.l(when_false);
            Body(pc, d, d.mask_false, fall_through);
        }

        // Whether an output enabled in `mask` uses ALU result `lane`.
        static bool Selected(const Decoded& d, Word mask, Word lane) {
            for (Word out = 0; out < 2; ++out) {
                if (!(mask & (4U << out))) continue;
                if (d.out_method[out] == lane + 1 || d.out_emit[out] == lane + 1) return true;
            }
            return false;
        }

        // A lane whose work nothing sees: no destination, its result not output, no effect but
        // the carry no instruction reads, and no fault.
        bool Unseen(const Decoded& d, Word mask, Word lane) const {
            const Word op = d.op[lane];
            const bool pure = op <= 21 && op != 7 && op != 16;
            const bool sets_carry = op == 0 || op == 2 || op == 4 || op == 6;
            return pure && (!sets_carry || !carry_read) && d.dst[lane] == 24 &&
                   !Selected(d, mask, lane) && d.src_a[lane] < 30 && d.src_b[lane] < 30;
        }

        void Body(Word pc, const Decoded& d, Word mask, bool fall_through) {
            using namespace oaknut::util;
            // An inactive lane's result reads as 0 when an output selects it.
            for (Word lane = 0; lane < 2; ++lane) {
                if (!(mask & (1U << lane)) && Selected(d, mask, lane)) {
                    c.MOV(lane == 0 ? W22 : W23, WZR);
                }
            }
            const bool flow = ((mask & 1) && IsFlow(d.op[0])) || ((mask & 2) && IsFlow(d.op[1]));
            if (flow) {
                StoreImm(pc + 1, offsetof(State, next_pc), W0);
                StoreByte(0, offsetof(State, cancel_end), W0);
            }
            std::array<bool, 2> active{};
            for (Word lane = 0; lane < 2; ++lane) {
                active[lane] = (mask & (1U << lane)) && !Unseen(d, mask, lane);
            }
            // Lane 1's operands are read before lane 0 commits its destination (or calls out).
            const bool early_operands =
                active[1] && active[0] &&
                (d.op[0] == 22 || (d.dst[0] < 24 && (d.dst[0] == d.src_a[1] || d.dst[0] == d.src_b[1])));
            if (early_operands) {
                Store(Get(W1, d, d.src_a[1], 1), offsetof(State, scratch_x));
                Store(Get(W2, d, d.src_b[1], 1), offsetof(State, scratch_y));
            }
            for (Word lane = 0; lane < 2; ++lane) {
                if (!active[lane]) {
                    continue;
                }
                WReg x = W1, y = W2;
                if (lane == 1 && early_operands) {
                    Load(W1, offsetof(State, scratch_x));
                    Load(W2, offsetof(State, scratch_y));
                } else {
                    x = Get(W1, d, d.src_a[lane], lane);
                    y = Get(W2, d, d.src_b[lane], lane);
                }
                Lane(pc, d, lane, x, y);
                // W0 holds the lane's value.
                if (Selected(d, mask, lane)) {
                    c.MOV(lane == 0 ? W22 : W23, W0);
                }
                if (d.dst[lane] < 24) {
                    Store(W0, RegOffset(d.dst[lane]));
                } else if (d.dst[lane] != 24) {
                    Fail(InvalidDestination);
                }
            }
            for (Word lane = 0; lane < 2; ++lane) {
                if (!(mask & (4U << lane))) {
                    continue;
                }
                if (d.out_method[lane]) {
                    const WReg address = Output(W0, d, d.out_method[lane]);
                    c.AND(W25, address, 0xfff);
                    c.UBFX(W26, address, 12, 4);
                }
                if (d.out_emit[lane]) {
                    const WReg value = Output(W2, d, d.out_emit[lane]);
                    if (value.index() != 2) {
                        c.MOV(W2, value);
                    }
                    c.MOV(W1, W25);
                    c.BL(emit_stub);
                    c.CBZ(W0, Next().fail[UnsupportedEmit]);
                    LoadFifo();
                    c.ADD(W25, W25, W26);
                }
            }
            // An END in the previous instruction ends the macro after this one.
            if (after_end[pc]) {
                c.LDRB(W0, X19, offsetof(State, end_next));
                c.CBNZ(W0, Next().success);
            }
            if (flow) {
                c.LDRB(W0, X19, offsetof(State, stopped));
                c.CBNZ(W0, Next().success);
            }
            if (d.end) {
                if (flow) {
                    c.LDRB(W0, X19, offsetof(State, cancel_end));
                    c.EOR(W0, W0, 1);
                    c.STRB(W0, X19, offsetof(State, end_next));
                } else {
                    StoreByte(1, offsetof(State, end_next), W0);
                }
            }
            if (loop_end[pc]) {
                Label no_loop;
                Load(W0, offsetof(State, loop_count));
                c.CBZ(W0, no_loop);
                Load(W1, offsetof(State, loop_end));
                Cmp(W1, pc, W2);
                c.B(NE, no_loop);
                c.SUB(W0, W0, 1);
                Store(W0, offsetof(State, loop_count));
                Load(W0, offsetof(State, loop_start));
                c.ADD(W0, W0, 1);
                c.B(Next().dispatch);
                c.l(no_loop);
            }
            const bool has_next = pc + 1 < count;
            if (flow) {
                Load(W0, offsetof(State, next_pc));
                if (has_next) {
                    Cmp(W0, pc + 1, W1);
                    c.B(NE, Next().dispatch);
                    if (!fall_through) c.B(labels[pc + 1]);
                } else {
                    c.B(Next().dispatch);
                }
            } else if (has_next) {
                if (!fall_through) c.B(labels[pc + 1]);
            } else {
                Fail(OutsideCode);
            }
        }

        // An output's value: the register holding it, or `scratch` with an immediate.
        WReg Output(WReg scratch, const Decoded& d, Word selector) {
            using namespace oaknut::util;
            switch (selector) {
            case 1: return W22;
            case 2: return W23;
            case 3: return W20;
            case 4: return W21;
            case 5: c.MOV(scratch, d.imm[0]); return scratch;
            case 6: c.MOV(scratch, d.imm[1]); return scratch;
            case 8: c.MOV(scratch, d.imm[0] >> 12); return scratch;
            case 9: c.MOV(scratch, d.imm[1] >> 12); return scratch;
            case 10: c.MOV(scratch, (d.imm[0] << 16) | d.imm[1]); return scratch;
            default: Fail(InvalidOutput); return scratch;
            }
        }

        // Conditions of comparisons 17-21 and branches 25-29.
        static Cond Condition(Word op) {
            using namespace oaknut::util;
            switch (op) {
            case 17: case 25: return LT;
            case 18: case 26: return LO;
            case 19: case 27: return LE;
            case 20: case 28: return LS;
            default: return EQ;
            }
        }
        static Cond Invert(Cond cond) {
            using namespace oaknut::util;
            switch (cond) {
            case Cond::LT: return GE;
            case Cond::LO: return HS;
            case Cond::LE: return GT;
            case Cond::LS: return HI;
            default: return NE;
            }
        }

        // The lane's value of operands `x` and `y` into W0 (W1-W7 scratch; W1 is free when x
        // is WZR).
        void Lane(Word pc, const Decoded& d, Word lane, WReg x, WReg y) {
            using namespace oaknut::util;
            const Word imm = d.imm[lane];
            const Word op = d.op[lane];
            // Register 31 is WSP, not WZR, in the immediate forms of ADD, SUB and CMP.
            const auto x_reg = [&] {
                if (x.index() == 31) {
                    c.MOV(W1, WZR);
                    return W1;
                }
                return x;
            };
            switch (op) {
            case 0:
                if (carry_read) {
                    c.ADDS(W0, x, y);
                    c.CSET(W3, CS);
                    Store(W3, offsetof(State, carry));
                } else {
                    c.ADD(W0, x, y);
                }
                return;
            case 1:
                Load(W3, offsetof(State, carry));
                c.ADD(W0, x, y);
                c.ADD(W0, W0, W3);
                return;
            case 2:
                if (carry_read) {
                    c.SUBS(W0, x, y);
                    c.CSET(W3, LO);
                    Store(W3, offsetof(State, carry));
                } else {
                    c.SUB(W0, x, y);
                }
                return;
            case 3:
                Load(W3, offsetof(State, carry));
                c.SUB(W0, x, y);
                c.SUB(W0, W0, W3);
                return;
            case 4:
            case 6:
                if (op == 4) {
                    c.SMULL(X0, x, y);
                } else {
                    c.UMULL(X0, x, y);
                }
                if (carry_read) {
                    c.LSR(X3, X0, 32);
                    Store(W3, offsetof(State, carry));
                }
                return;
            case 5:
                Load(W0, offsetof(State, carry));
                return;
            case 7:
                // EXTENDED: x = 0x1000 is the load barrier, nothing to do here.
                c.CMP(x_reg(), 0x1000);
                FailIf(NE, UnsupportedExtended);
                c.MOV(W0, WZR);
                return;
            case 8: c.CLZ(W0, x); return;
            case 9: c.LSLV(W0, x, y); return; // shifts count modulo 32
            case 10: c.LSRV(W0, x, y); return;
            case 11: c.ASRV(W0, x, y); return;
            case 12: c.AND(W0, x, y); return;
            case 13: c.AND(W0, x, y); c.MVN(W0, W0); return;
            case 14: c.ORR(W0, x, y); return;
            case 15: c.EOR(W0, x, y); return;
            case 16: {
                const Word dest = (imm >> 10) & 63, bit_count = (imm >> 5) & 31;
                const Word source = imm & 31;
                if (dest >= 32) {
                    Fail(InvalidMerge);
                    return;
                }
                const Word bits_mask = (1U << bit_count) - 1;
                c.MOV(W3, ~(bits_mask << dest));
                c.AND(W0, x, W3);
                c.LSR(W4, y, source);
                c.MOV(W3, bits_mask);
                c.AND(W4, W4, W3);
                c.LSL(W4, W4, dest);
                c.ORR(W0, W0, W4);
                return;
            }
            case 17: case 18: case 19: case 20: case 21:
                c.CMP(x, y);
                c.CSETM(W0, Condition(op));
                return;
            case 22:
                c.ADD(W1, x, y);
                c.AND(W1, W1, 0xffff);
                c.MOV(X0, X19);
                c.LDR(X8, X19, offsetof(State, read));
                c.BLR(X8);
                return;
            case 23: {
                if (imm < 2) {
                    Fail(InvalidLoop);
                    return;
                }
                Label skip, done;
                Load(W3, offsetof(State, loop_count));
                c.CBNZ(W3, Next().fail[InvalidLoop]);
                c.CBZ(x, skip);
                c.SUB(W3, x_reg(), 1);
                Store(W3, offsetof(State, loop_count));
                StoreImm(pc, offsetof(State, loop_start), W3);
                StoreImm(pc + imm - 1, offsetof(State, loop_end), W3);
                c.B(done);
                c.l(skip);
                StoreImm(pc + imm, offsetof(State, next_pc), W3);
                c.l(done);
                c.MOV(W0, WZR);
                return;
            }
            case 24:
                StoreImm(pc + (imm & 0x7fff), offsetof(State, next_pc), W3);
                c.MOV(W0, WZR);
                return;
            case 25: case 26: case 27: case 28: case 29: {
                Label not_taken;
                const Cond cond = Condition(op);
                c.CMP(x, y);
                // Taken when the condition holds as bit 15 asks.
                c.B((imm & 0x8000) ? Invert(cond) : cond, not_taken);
                const auto offset = std::int32_t(imm << 19) >> 19;
                if (offset == -4096) {
                    StoreByte(1, offsetof(State, stopped), W3);
                } else {
                    StoreImm(Word(std::int32_t(pc) + offset), offsetof(State, next_pc), W3);
                    StoreByte((imm & 0x4000) ? 1 : 0, offsetof(State, cancel_end), W3);
                }
                c.l(not_taken);
                c.MOV(W0, WZR);
                return;
            }
            case 30:
                x = x_reg();
                Cmp(x, DataRamWords, W3);
                FailIf(HS, DataRamReadOutOfBounds);
                c.LDR(X3, X19, offsetof(State, dram));
                c.LDR(W0, X3, x, UXTW, 2);
                return;
            case 31:
                x = x_reg();
                Cmp(x, DataRamWords, W3);
                FailIf(HS, DataRamWriteOutOfBounds);
                c.LDR(X3, X19, offsetof(State, dram));
                c.STR(y, X3, x, UXTW, 2);
                c.MOV(W0, WZR);
                return;
            default:
                c.MOV(W0, WZR);
                return;
            }
        }

        std::uint32_t* memory;
        oaknut::CodeGenerator c;
        const std::vector<Decoded>& decoded;
        Word count;
        std::vector<Label> labels;
        std::vector<bool> loop_end, after_end;
        bool carry_read{};
        /// The island being filled is the last one; the earlier ones are placed.
        std::vector<Island> islands;
        std::ptrdiff_t last_island{};
        Label leave;
        Label emit_stub;
    };

    bool Generate(std::span<const Word> code) {
        const Word count = static_cast<Word>(code.size() / 3);
        std::vector<Decoded> decoded(count);
        for (Word pc = 0; pc < count; ++pc) {
            decoded[pc] = TuringMacroInterpreter::Decode({code[pc * 3 + 2], code[pc * 3 + 1], code[pc * 3]});
        }
        Generator generator{memory, decoded};
        const bool compiled = generator.Run(entry_word, compiled_bytes);
        last_full = generator.full;
        return compiled;
    }

    std::uint32_t* memory{};
    Word (*entry)(State*) = nullptr;
    std::size_t entry_word{};
    std::size_t compiled_bytes{};
    bool last_full{};
    std::vector<Word> compiled_code;
    std::uint64_t compiled_generation{~std::uint64_t{0}};
    std::uint64_t failed_generation{~std::uint64_t{0}};
#ifndef NDEBUG
    std::thread::id owner;
#endif
    std::uint64_t compiles{};
    std::uint64_t compile_us{};
};

} // namespace Tegra
