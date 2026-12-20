// SPDX-License-Identifier: GPL-3.0-or-later

#version 450

// EDEN_NX2_COH_WITNESS, boot self-test (nx2_coh_witness_gfx.cpp): a fragment shader that reads a
// storage buffer of a pushed descriptor set 0 and reads and marks, with atomics, a storage
// buffer of an ordinary descriptor set 1, as a graphics stage built with the witness does.

layout(set = 0, binding = 0) buffer Pushed {
    uint words[];
} pushed;

layout(set = 1, binding = 0) buffer Row {
    uint words[];
} row;

layout(location = 0) out vec4 color;

void main() {
    atomicOr(row.words[2], row.words[0] ^ pushed.words[0]);
    atomicMax(row.words[3], uint(gl_FragCoord.x) + 1u);
    color = vec4(0.0);
}
