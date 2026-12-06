// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <unistd.h>

#include <map>
#include <set>
#include <vector>

#include "native_host/path_watcher.h"

namespace NativeHost {
namespace {

class VnodeWatcher final : public FrontendCommon::PathWatcher {
public:
    explicit VnodeWatcher(std::function<void(const std::string&)> changed_)
        : changed{std::move(changed_)} {}

    ~VnodeWatcher() override {
        *alive = false;
        for (const auto& [path, source] : watches) {
            dispatch_source_cancel(source);
        }
    }

    void SetPaths(const std::vector<std::string>& paths) override {
        const std::set<std::string> wanted{paths.begin(), paths.end()};
        for (auto it = watches.begin(); it != watches.end();) {
            if (wanted.contains(it->first)) {
                ++it;
                continue;
            }
            dispatch_source_cancel(it->second);
            it = watches.erase(it);
        }
        for (const auto& path : wanted) {
            if (!watches.contains(path)) {
                Add(path);
            }
        }
    }

    std::vector<std::string> Paths() const override {
        std::vector<std::string> paths;
        for (const auto& [path, source] : watches) {
            paths.push_back(path);
        }
        return paths;
    }

private:
    void Add(const std::string& path) {
        // O_EVTONLY: the watch does not keep a volume from being unmounted.
        const int fd = open(path.c_str(), O_EVTONLY | O_CLOEXEC);
        if (fd < 0) {
            return;
        }
        const unsigned long mask = DISPATCH_VNODE_WRITE | DISPATCH_VNODE_EXTEND |
                                   DISPATCH_VNODE_DELETE | DISPATCH_VNODE_RENAME |
                                   DISPATCH_VNODE_REVOKE;
        dispatch_source_t source = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_VNODE, static_cast<uintptr_t>(fd), mask, dispatch_get_main_queue());
        if (source == nil) {
            close(fd);
            return;
        }
        const std::weak_ptr<bool> token{alive};
        __weak dispatch_source_t weak_source = source;
        dispatch_source_set_event_handler(source, ^{
          const auto here = token.lock();
          dispatch_source_t fired = weak_source;
          if (!here || !*here || fired == nil) {
              return;
          }
          const unsigned long flags = dispatch_source_get_data(fired);
          const std::string changed_path = path;
          if ((flags & (DISPATCH_VNODE_DELETE | DISPATCH_VNODE_RENAME | DISPATCH_VNODE_REVOKE)) != 0) {
              // The descriptor no longer names what is at the path: the next SetPaths watches
              // the path again if something is there.
              if (const auto it = watches.find(changed_path);
                  it != watches.end() && it->second == fired) {
                  dispatch_source_cancel(fired);
                  watches.erase(it);
              }
          }
          changed(changed_path);
        });
        dispatch_source_set_cancel_handler(source, ^{
          close(fd);
        });
        dispatch_resume(source);
        watches.emplace(path, source);
    }

    std::function<void(const std::string&)> changed;
    std::map<std::string, dispatch_source_t> watches;
    std::shared_ptr<bool> alive = std::make_shared<bool>(true);
};

} // namespace

std::unique_ptr<FrontendCommon::PathWatcher> MakePathWatcher(
    std::function<void(const std::string&)> changed) {
    return std::make_unique<VnodeWatcher>(std::move(changed));
}

} // namespace NativeHost
