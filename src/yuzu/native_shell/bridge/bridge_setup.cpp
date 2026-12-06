// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Setup status (eg_bridge.h, "Setup"): keys and firmware.

#include "core/core.h"
#include "frontend_common/content_manager.h"
#include "frontend_common/firmware_manager.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/native_shell.h"

extern "C" {

char* eg_setup_status_json(void) {
    Core::System& system = NativeShell::GetHost().System();
    const bool keys = ContentManager::AreKeysPresent();
    const bool firmware = FirmwareManager::CheckFirmwarePresence(system);
    std::string version;
    if (firmware) {
        const auto [data, result] = FirmwareManager::GetFirmwareVersion(system);
        if (result.IsSuccess()) {
            version = data.display_version.data();
        }
    }
    return NativeShell::Bridge::DupJson(
        {{"keys", keys}, {"firmware", firmware}, {"firmware_version", version}});
}

char* eg_setup_install_keys(const char* path) {
    return NativeShell::Bridge::Dup(NativeShell::GetHost().InstallKeys(NativeShell::Bridge::Str(path)));
}

void eg_setup_install_firmware(const char* path) {
    NativeShell::Bridge::Queue(
        [location = NativeShell::Bridge::Str(path)] { NativeShell::GetHost().InstallFirmware(location); });
}

void eg_task_cancel(void) {
    NativeShell::TaskCancel();
}

} // extern "C"
