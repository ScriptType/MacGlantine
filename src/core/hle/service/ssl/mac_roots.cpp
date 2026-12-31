// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <CoreFoundation/CoreFoundation.h>
#include <Security/Security.h>

#include "core/hle/service/ssl/mac_roots.h"

namespace Service::SSL {

std::vector<std::vector<u8>> MacRootCertificates() {
    std::vector<std::vector<u8>> roots;
    CFArrayRef anchors{};
    if (SecTrustCopyAnchorCertificates(&anchors) != errSecSuccess || anchors == nullptr) {
        return roots;
    }
    for (CFIndex i = 0; i < CFArrayGetCount(anchors); ++i) {
        const auto certificate =
            static_cast<SecCertificateRef>(const_cast<void*>(CFArrayGetValueAtIndex(anchors, i)));
        if (const CFDataRef der = SecCertificateCopyData(certificate)) {
            roots.emplace_back(CFDataGetBytePtr(der), CFDataGetBytePtr(der) + CFDataGetLength(der));
            CFRelease(der);
        }
    }
    CFRelease(anchors);
    return roots;
}

} // namespace Service::SSL
