// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "core/nx2_kernel_stores.h"
#include "video_core/nx2_held_why.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_switches.h"
#include "core/core.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <time.h>

#include <boost/container/small_vector.hpp>

#include "common/nx2_guest_writable.h"
#include "common/cityhash.h"
#include "common/logging.h"
#include "common/nx2_early_done.h"
#include "common/nx2_page_gate.h"
#include "common/scope_exit.h"
#include "shader_recompiler/frontend/ir/opcodes.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_book_dropped.h"
#include "video_core/nx2_coh.h"
#include "common/nx2_mem_census.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_coh_book.h"
#include "video_core/texture_cache/nx2_move_check.h"
#include <memory_resource>
#include "core/memory.h"
#include "video_core/nx2_coh_book_landing.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/texture_cache/types.h"
#include "video_core/nx2_coh_op.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/texture_cache/nx2_move.h"
#include "video_core/nx2_save_reads.h"
#ifdef NX2_COH_DIAG
#include "video_core/nx2_save_reads.inc"
#endif
#include "video_core/nx2_coh_book_feed.inc"

#include "video_core/nx2_coh_book_landing.inc"
