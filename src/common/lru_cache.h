// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <deque>
#include <memory>
#include <type_traits>

#include "common/common_types.h"

namespace Common {

template <class Traits>
class LeastRecentlyUsedCache {
    using ObjectType = typename Traits::ObjectType;
    using TickType = typename Traits::TickType;

    struct Item {
        ObjectType obj;
        TickType tick;
        Item* next{};
        Item* prev{};
    };

public:
    LeastRecentlyUsedCache() : first_item{}, last_item{} {}
    ~LeastRecentlyUsedCache() = default;

    size_t Insert(ObjectType obj, TickType tick) {
        const auto new_id = Build();
        auto& item = item_pool[new_id];
        item.obj = obj;
        item.tick = tick;
        Attach(item);
        return new_id;
    }

    /// True when the item's tick moved (its first touch at `tick`).
    bool Touch(size_t id, TickType tick) {
        auto& item = item_pool[id];
        if (item.tick >= tick) {
            return false;
        }
        item.tick = tick;
        if (&item == last_item) {
            return true;
        }
        Detach(item);
        Attach(item);
        return true;
    }

    void Free(size_t id) {
        auto& item = item_pool[id];
        Detach(item);
        item.prev = nullptr;
        item.next = nullptr;
        free_items.push_back(id);
    }

    template <typename Func>
    void ForEachItemBelow(TickType tick, Func&& func) {
        static constexpr bool RETURNS_BOOL =
            std::is_same_v<std::invoke_result_t<Func, ObjectType>, bool>;
        Item* iterator = first_item;
        while (iterator) {
            if (static_cast<s64>(tick) - static_cast<s64>(iterator->tick) < 0) {
                return;
            }
            Item* next = iterator->next;
            if constexpr (RETURNS_BOOL) {
                if (func(iterator->obj)) {
                    return;
                }
            } else {
                func(iterator->obj);
            }
            iterator = next;
        }
    }

    /// ForEachItemBelow for users that touch lazily: instead of Touch they keep their own stamp
    /// of the last use (`stamp_of(obj)`, at most the current tick). The walk stops at the first
    /// item whose list tick is not below `tick`, as ForEachItemBelow, before looking at stamps.
    /// An item below it whose stamp is newer than its list tick takes the stamp; when that is not
    /// below `tick` it is relinked at the tail (met again, its tick stops the walk), else it is
    /// visited where it is. At most `budget` items are relinked or visited per walk; the next
    /// walk goes on from the head. A relinked item's list tick (its stamp) can be older than the
    /// tail's, so order is approximate: it delays evictions, an item whose stamp or tick is not
    /// below `tick` is never visited. Returns the relinks and why the walk ended.
    /// With `resume`, a walk that used up `budget` is continued by the next one where it stopped
    /// (items a user keeps at the head then cost each walk nothing); a walk that reached the end
    /// or a fresh item starts the next one at the head again.
    struct LazyWalk {
        size_t relinks{};
        bool stop_fresh{};  ///< Ended at an item whose list tick is not below `tick`.
        bool stop_budget{}; ///< Ended with `budget` used up and items left.
    };
    template <typename StampFunc, typename Func>
    LazyWalk ForEachItemBelowLazy(TickType tick, size_t budget, StampFunc&& stamp_of,
                                  Func&& func, bool resume = false) {
        static constexpr bool RETURNS_BOOL =
            std::is_same_v<std::invoke_result_t<Func, ObjectType>, bool>;
        LazyWalk result;
        size_t& relinks = result.relinks;
        Item* iterator = resume && resume_item != nullptr ? resume_item : first_item;
        resume_item = nullptr;
        for (; iterator != nullptr && budget != 0; --budget) {
            if (static_cast<s64>(tick) - static_cast<s64>(iterator->tick) < 0) {
                result.stop_fresh = true;
                resume_item = nullptr;
                return result;
            }
            Item* next = iterator->next;
            // `func` may free items, `next` among them (Detach moves the cursor on).
            resume_item = next;
            const TickType stamp = stamp_of(iterator->obj);
            if (static_cast<s64>(stamp) - static_cast<s64>(iterator->tick) > 0) {
                iterator->tick = stamp;
                if (static_cast<s64>(tick) - static_cast<s64>(stamp) < 0) {
                    if (iterator != last_item) {
                        Detach(*iterator);
                        Attach(*iterator);
                    }
                    ++relinks;
                    iterator = resume_item = next;
                    continue;
                }
            }
            if constexpr (RETURNS_BOOL) {
                if (func(iterator->obj)) {
                    resume_item = nullptr;
                    return result;
                }
            } else {
                func(iterator->obj);
            }
            iterator = resume_item;
        }
        result.stop_budget = iterator != nullptr;
        if (!resume) {
            resume_item = nullptr;
        }
        return result;
    }

private:
    size_t Build() {
        if (free_items.empty()) {
            const size_t item_id = item_pool.size();
            auto& item = item_pool.emplace_back();
            item.next = nullptr;
            item.prev = nullptr;
            return item_id;
        }
        const size_t item_id = free_items.front();
        free_items.pop_front();
        auto& item = item_pool[item_id];
        item.next = nullptr;
        item.prev = nullptr;
        return item_id;
    }

    void Attach(Item& item) {
        if (!first_item) {
            first_item = &item;
        }
        if (!last_item) {
            last_item = &item;
        } else {
            item.prev = last_item;
            last_item->next = &item;
            item.next = nullptr;
            last_item = &item;
        }
    }

    void Detach(Item& item) {
        if (&item == resume_item) {
            resume_item = item.next;
        }
        if (item.prev) {
            item.prev->next = item.next;
        }
        if (item.next) {
            item.next->prev = item.prev;
        }
        if (&item == first_item) {
            first_item = item.next;
            if (first_item) {
                first_item->prev = nullptr;
            }
        }
        if (&item == last_item) {
            last_item = item.prev;
            if (last_item) {
                last_item->next = nullptr;
            }
        }
    }

    std::deque<Item> item_pool;
    std::deque<size_t> free_items;
    Item* first_item{};
    Item* last_item{};
    /// ForEachItemBelowLazy: the next item of the walk under way or to resume; follows Detach.
    Item* resume_item{};
};

} // namespace Common
