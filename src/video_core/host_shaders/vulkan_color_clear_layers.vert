// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core
#extension GL_ARB_shader_viewport_layer_array : require

// vulkan_color_clear.vert, one instance for each layer
void main() {
    float x = float((gl_VertexIndex & 1) << 2);
    float y = float((gl_VertexIndex & 2) << 1);
    gl_Position = vec4(x - 1.0, y - 1.0, 0.0, 1.0);
    gl_Layer = gl_InstanceIndex;
}
