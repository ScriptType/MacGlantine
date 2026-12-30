// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_ARB_shader_stencil_export : require

#include "x8d24_conversion.glsl"

layout(binding = 0) uniform sampler2D color_texture;

// S8_UINT_D24_UNORM: stencil in bits 0-7, depth in bits 8-31.
void main() {
    vec4 color = texelFetch(color_texture, ivec2(gl_FragCoord.xy), 0);
    gl_FragDepth = DecodeX8D24(color.g, color.b, color.a);
    gl_FragStencilRefARB = int(round(color.r * 255.0f));
}
