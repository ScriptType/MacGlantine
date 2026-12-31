// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vector>

#include "common/common_types.h"

namespace Service::SSL {

/// The root certificates macOS trusts, as DER. (A file of its own: Apple's headers and OpenSSL's name things alike.)
std::vector<std::vector<u8>> MacRootCertificates();

} // namespace Service::SSL
