// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require

#include "x8d24_conversion.glsl"

layout(binding = 0) uniform sampler2D depth_tex;
layout(binding = 1) uniform usampler2D stencil_tex;

layout(location = 0) out vec4 color;

// D24_UNORM_S8_UINT: depth in bits 0-23, stencil in bits 24-31.
void main() {
    ivec2 coord = ivec2(gl_FragCoord.xy);
    float depth = textureLod(depth_tex, coord, 0).r;
    uint stencil = textureLod(stencil_tex, coord, 0).r;
    color = unpackUnorm4x8(EncodeX8D24(depth) | (stencil << 24));
}
