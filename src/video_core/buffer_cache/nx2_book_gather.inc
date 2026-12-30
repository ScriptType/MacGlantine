// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included by buffer_cache.h, diagnosis builds only: the buffer copies an operation uses, for the book (renderer_vulkan/vk_book_op.h).
// It reads the bindings and changes nothing.

template <class P>
void BufferCache<P>::GatherForBook(bool draw, bool indexed, CohBook::Feed::OpGather& out, bool dispatch_runs) {
    using Kind = CohBook::Feed::Demand;
    // Non-native indirect dispatch obtains its grid after Configure (vk_rasterizer.cpp). That Take can forget
    // a clean input or add a holder beside an output. Stay joined until acceptance; native grids were taken before.
    if (!out.list && !draw && !kepler_compute->IsNativeMode() && kepler_compute->GetIndirectComputeAddress()) {
        out.why = CohBook::Feed::LongWay::Other;
    }
    // Each bind has proved its range just now: the door asks whether anybody has lost a byte since, once per view. Only where that does not hold it walks over the bindings.
    bool walk = false;
    const bool stands = !out.list && out.why == CohBook::Feed::LongWay::None && CohBook::Feed::OpBoundStands(runtime.UseStamp(), draw, walk);
    CohBook::Feed::OpGather control;
    CohBook::Feed::OpGather& reads_to = stands ? control : out;
#ifdef NX2_COH_DIAG
    const auto where = [&](const Binding& binding, Kind kind) -> u16 {
        const auto in = [&](const auto& all, size_t stage, size_t row) -> u16 {
            const auto* const first = reinterpret_cast<const Binding*>(&all);
            if (&binding < first || &binding >= first + sizeof(all) / sizeof(Binding)) return 0xffff;
            const size_t i = static_cast<size_t>(&binding - first);
            return static_cast<u16>((stage + i / row) << 8 | i % row);
        };
        if (kind == Kind::Vertex) return static_cast<u16>(&binding - v_buffer.data());
        if (kind == Kind::Uniform) return draw ? in(channel_state->uniform_buffers, 0, channel_state->uniform_buffers[0].size())
                                               : in(channel_state->compute_uniform_buffers, 5, channel_state->compute_uniform_buffers.size());
        if (kind == Kind::Storage) return draw ? in(channel_state->storage_buffers, 0, channel_state->storage_buffers[0].size())
                                               : in(channel_state->compute_storage_buffers, 5, channel_state->compute_storage_buffers.size());
        return 0;
    };
#endif
    const auto read_to = [&](const Binding& binding, Kind kind, bool noted, u32 most, auto&& word_of) {
        if (!binding.buffer_id || binding.buffer_id == NULL_BUFFER_ID || binding.size == 0 || most == 0) return;
        Buffer& buffer = slot_buffers[binding.buffer_id];
        // `word`: the size the game itself names in the descriptor, where ours is a guess. Trusted as for writes (nx2_coh_book_reach.inc), no proof.
        bool guessed = kind != Kind::Uniform && binding.size_source >= static_cast<u8>(SizeSource::Guess8M);
        const u64 word = guessed && !binding.direct ? word_of() : 0; // (nothing is asked of a window: no word is read for it)
        const u32 size = (std::min)({binding.size, most, guessed && word ? static_cast<u32>((std::min<u64>)(word, ~0U)) : ~0U});
        if (!out.repeated) CohBook::Feed::OpNamed(guessed, word != 0, binding.size - size);
        guessed = guessed && word == 0;
        // Many bindings are no part of the buffer copy: a window of memory itself, or a snapshot of memory's bytes, taken where the copy is in
        // use (TryShadowBinding) or the binding is small. Then the copy may lack what it likes. A use noted now says that it is bound; a
        // vertex buffer stays bound without one, and is to be bound again where a snapshot stood in for it.
        const bool bound = !binding.direct && (kind == Kind::Vertex ? !maxwell3d->dirty.flags[Dirty::VertexBuffer0 + (&binding - v_buffer.data())]
                                                                    : buffer.UsedNow(buffer.Offset(binding.device_addr), size));
        if (!out.repeated) CohBook::Feed::OpDemand(kind, bound, size);
        if (!bound) return;
        // (a guessed size says nothing about what is read: only what memory has is brought. T, "only GUESSED to be read")
        reads_to.Add({.handle = reinterpret_cast<u64>(buffer.Handle()), .begin = binding.device_addr, .end = binding.device_addr + size, .noted = noted,
                 .guessed = guessed, .kind = kind
#ifdef NX2_COH_DIAG
                 , .at = where(binding, kind)
#endif
                }, &buffer.book_view);
    };
    const auto read = [&](const Binding& binding, Kind kind, bool noted = false, u32 most = ~0U) { read_to(binding, kind, noted, most, [] { return u64{}; }); };
    // A program reads no more of a uniform buffer than this (Shader::Info::constant_buffer_read_sizes); all of it stays bound.
    const auto reads = [&](size_t stage, u32 index) { return coh_uniform_reads[stage] ? (*coh_uniform_reads[stage])[index] : ~0U; };
    if (stands && !walk) {
    } else if (draw) {
        if (indexed) read(channel_state->index_buffer, Kind::Index);
        if (current_draw_indirect) {
            read(channel_state->indirect_buffer_binding, Kind::Indirect);
            if (current_draw_indirect->include_count) read(channel_state->count_buffer_binding, Kind::Indirect);
        }
        ForEachEnabledBit(enabled_vertex_buffers_mask, [&](u32 index) { read(v_buffer[index], Kind::Vertex); });
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
                read(channel_state->uniform_buffers[stage][index], Kind::Uniform, true, (std::min)(channel_state->uniform_buffer_sizes ? (*channel_state->uniform_buffer_sizes)[stage][index] : ~0U, reads(stage, index)));
            });
            ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) { read_to(channel_state->storage_buffers[stage][index], Kind::Storage, ((channel_state->written_storage_buffers[stage] >> index) & 1) == 0, ~0U, [&] { return DrawWordReach(static_cast<u32>(stage), index); }); });
            ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) { read(channel_state->texture_buffers[stage][index], Kind::Texel); });
        }
    } else {
        ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
            read(channel_state->compute_uniform_buffers[index], Kind::Uniform, true, (std::min)(channel_state->compute_uniform_buffer_sizes ? (*channel_state->compute_uniform_buffer_sizes)[index] : ~0U, reads(StorageBindingSite::Compute, index)));
        });
        ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
            if (((coh_never_loaded >> index) & 1) != 0) return; // (an output only: below)
            read_to(channel_state->compute_storage_buffers[index], Kind::Storage, false, ~0U, [&] { return ComputeWordReach(index); });
        });
        ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) { read(channel_state->compute_texture_buffers[index], Kind::Texel); });
    }
    if (walk && CohBook::Feed::OpBoundWalked(runtime.UseStamp(), draw, control.why)) out.why = control.why;
    // What it may write, as it was reserved: a guess counts with its whole reach, a proven one with what it reaches.
    u32 order = 1U << 10;
    for (const Coh::Reservation& bind : Coh::Reserved()) {
        ++order;
        if (bind.view != Coh::ViewBuffer || bind.book.buffer == 0) {
            if (out.list || !bind.mint) continue;
            // Rules 3.8c. The reach that was reserved is the one the lease asked the book for in this pass (DirectWrittenBytes, both times). A copy made inside the
            // bind only reads the game's bytes and adds holders: it takes no byte from memory.
            if (bind.view == Coh::ViewDirect) out.Window();
            else if (out.why == CohBook::Feed::LongWay::None) out.why = CohBook::Feed::LongWay::Other;
            continue;
        }
        const Buffer* const buffer = out.list ? nullptr : BookBuffer(bind.book.buffer, bind.addr);
        const auto* const view = buffer ? &buffer->book_view : nullptr;
        const auto& reached = bind.book.reached;
        if (dispatch_runs && bind.mint && reached.known) {
            // W2 skips only the output's own fetch. The independent inputs
            // above, including any read of this same binding, still take T.
            u64 previous_end{};
            reached.ForEach([&](u64 lo, u64 hi, bool may) {
                // Trial: only an omitted interval between two pieces is an extra input, never a write.
                if (previous_end && previous_end < lo) {
                    out.Add({.handle = bind.book.buffer, .begin = previous_end, .end = lo, .kind = Kind::Storage}, view);
                }
                previous_end = hi;
                out.Add({.handle = bind.book.buffer, .begin = lo, .end = hi, .writes = true, .covers = !may, .order = order}, view);
            });
            continue;
        }
        const DAddr begin = reached.known ? reached.lo : bind.addr, end = reached.known ? reached.hi : bind.book.guessed && bind.book.word_reach ? bind.addr + (std::min<u64>)(bind.size, bind.book.word_reach) : bind.addr + bind.size;
        if (begin < end) out.Add({.handle = bind.book.buffer, .begin = begin, .end = end, .writes = true, .order = order}, view);
    }
}

/// What today's program thinks of a buffer copy's bytes that the book says are older than memory
template <class P>
CohBook::Feed::Today BufferCache<P>::BookToday(DAddr device, u64 size) {
    using CohBook::Feed::Today;
    if (IsRegionGpuModified(device, size)) return Today::Chip;
    return Today::Older;
}

template <class P>
typename BufferCache<P>::Buffer* BufferCache<P>::BookBuffer(u64 handle, DAddr device) {
    const BufferId id = page_table[device / CACHING_PAGESIZE];
    if (!id || id == NULL_BUFFER_ID) return nullptr;
    Buffer& buffer = slot_buffers[id];
    return reinterpret_cast<u64>(buffer.Handle()) == handle ? &buffer : nullptr;
}
