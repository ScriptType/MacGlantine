// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// In WriteReachTable. No second memo: dimensions replace the synthetic words
// in the ordinary key. Only the exact base view is supported, never a slice.
template <class Read>
bool ImageFilled(const Program& program, u32 binding, std::array<u32, 3> grid,
                 std::array<u32, 3> size, s32 level, s32 layer, Read&& read) {
    if (!program || level || layer || !size[0] || !size[1] || !size[2] ||
        !grid[0] || !grid[1] || !grid[2] || !std::ranges::binary_search(program->bindings, binding))
        return false;
    const u64 plane = u64{size[0]} * size[1];
    if (plane > Shader::WriteReachLimits{}.bytes / size[2]) return false;
    if (program->image_loop) {
        const u32 step = program->workgroup_size[2];
        if (grid[2] != 1 || !step) return false;
        grid[2] = 1 + (size[2]-1)/step;
    }
    if (u64{grid[0]} * grid[1] > Shader::WriteReachLimits{}.work / grid[2]) return false;
    std::vector<u32> words;
    words.reserve(program->words.size());
    for (const auto& w : program->words) {
        if (w.index == Shader::WriteReachProgram::NoBinding) {
            if (w.offset >= size.size()) return false;
            words.push_back(size[w.offset]);
        }
        else if (const auto value = read(w.index, w.offset)) words.push_back(*value);
        else return false;
    }
    const auto* answer = Ask(program, words, grid);
    if (!answer) return false;
    const auto it = std::ranges::find(*answer, binding, &Shader::WriteReach::binding);
    return it != answer->end() && it->failure == Shader::WriteReachFailure::None && !it->gaps &&
           it->pieces.size() == 1 && it->pieces.front().begin == 0 && it->pieces.front().end == plane * size[2];
}
