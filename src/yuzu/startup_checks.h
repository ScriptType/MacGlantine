// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/types.h>
#endif

constexpr char IS_CHILD_ENV_VAR[] = "YUZU_IS_CHILD";
constexpr char STARTUP_CHECK_ENV_VAR[] = "YUZU_DO_STARTUP_CHECKS";
constexpr char ENV_VAR_ENABLED_TEXT[] = "ON";

void CheckVulkan();
bool CheckEnvVars(bool* is_child);
/// vulkan_report: what the driver check's child process printed (driver and loader paths, the
/// driver it accepted or why it refused), for the log and, when it failed, the error dialog.
bool StartupChecks(const char* arg0, bool* has_broken_vulkan, std::string* vulkan_report,
                   bool perform_vulkan_check);

#ifdef _WIN32
bool SpawnChild(const char* arg0, PROCESS_INFORMATION* pi, int flags);
#else
pid_t SpawnChild(const char* arg0, int stderr_fd);
#endif
