// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <new>
#include <tuple>
#include <type_traits>
#include <utility>

#include "common/common_types.h"

/// The book's table of stretches: an ordered map made for few cache lines a question. It says nothing that a std::map would not say.
/// Everything here is under the lock of its one owner, the book.
namespace VideoCommon::CohBook {

/// Memory for nodes of one size, in blocks of 64 KB. A block that nothing lives in is given back, but for one: so the table
/// holds no more than the blocks its nodes lie in and one, whatever a session did before.
class NodePool {
public:
    static constexpr size_t BlockBytes = size_t{64} << 10;

    explicit NodePool(size_t size) : bytes{(size + Align - 1) & ~(Align - 1)} {}
    NodePool(const NodePool&) = delete;
    NodePool& operator=(const NodePool&) = delete;
    ~NodePool() { // (every node was given back)
        if (spare) ::operator delete(spare, std::align_val_t{BlockBytes});
    }

    [[nodiscard]] void* Take() {
        if (!open) {
            if (!spare) {
                spare = new (::operator new(BlockBytes, std::align_val_t{BlockBytes})) Block{};
                ++blocks;
            }
            Link(std::exchange(spare, nullptr));
        }
        Block& block = *open;
        void* node = block.free;
        if (node) {
            block.free = *static_cast<void**>(node);
        } else {
            node = reinterpret_cast<std::byte*>(&block) + block.used;
            block.used += bytes;
        }
        ++block.live;
        if (Full(block)) Unlink(block);
        return node;
    }
    void Give(void* node) noexcept {
        Block& block = *reinterpret_cast<Block*>(reinterpret_cast<uintptr_t>(node) & ~uintptr_t{BlockBytes - 1});
        if (Full(block)) Link(&block);
        *static_cast<void**>(node) = block.free;
        block.free = node;
        if (--block.live != 0) return;
        Unlink(block);
        if (spare) {
            ::operator delete(&block, std::align_val_t{BlockBytes});
            --blocks;
        } else {
            block = {};
            spare = &block;
        }
    }
    [[nodiscard]] size_t Blocks() const noexcept {
        return blocks;
    }

private:
    static constexpr size_t Align = 128; ///< A line
    struct alignas(Align) Block {
        Block* before{};
        Block* next{};
        void* free{};               ///< Nodes that were given back, one after the other
        size_t used{sizeof(Block)}; ///< Behind it nothing was ever taken
        size_t live{};
    };
    [[nodiscard]] bool Full(const Block& block) const noexcept {
        return !block.free && block.used + bytes > BlockBytes;
    }
    void Link(Block* block) noexcept {
        block->before = nullptr;
        block->next = open;
        if (open) open->before = block;
        open = block;
    }
    void Unlink(Block& block) noexcept {
        (block.before ? block.before->next : open) = block.next;
        if (block.next) block.next->before = block.before;
    }

    size_t bytes;
    Block* open{};  ///< Blocks with room and at least one node
    Block* spare{}; ///< One without a node
    size_t blocks{};
};

/// Values by key, in order. Each lies in a node of its own that never moves, so an iterator stands until its own node is erased; the nodes know their neighbours.
/// They are found by shelves (a B+ tree): Most keys in one line, their ways down in the next. A search reads one or two lines a level and no node.
template <class Value>
class Table {
    struct Links {
        Links* next{};
        Links* before{};
    };
    struct Node : Links {
        template <class... Args>
        explicit Node(u64 key, Args&&... args) : pair{std::piecewise_construct, std::forward_as_tuple(key), std::forward_as_tuple(std::forward<Args>(args)...)} {}
        std::pair<const u64, Value> pair;
    };
    /// key[i]: no key under to[i] is smaller, and none under to[i - 1] is as large. Behind `count` stands None.
    struct alignas(128) Shelf {
        static constexpr u32 Most = 15, Few = 4; ///< Fewer than Few: it joins its neighbour, if both fit well
        std::array<u64, Most> key;
        u32 count{};
        std::array<void*, Most> to; ///< Shelves, on the lowest level nodes
        u64 end{None};              ///< On the lowest level: what lies from key[0] up to here belongs to this one. It may say too little, never too much
        Shelf() noexcept { key.fill(None); }
        /// How many keys are not larger.
        [[nodiscard]] u32 Upto(u64 at) const noexcept {
            u32 n = 0;
            for (const u64 k : key) n += k <= at;
            return n;
        }
        void Put(u32 i, u64 k, void* way) noexcept {
            std::copy_backward(key.begin() + i, key.begin() + count, key.begin() + count + 1);
            std::copy_backward(to.begin() + i, to.begin() + count, to.begin() + count + 1);
            key[i] = k, to[i] = way, ++count;
        }
        void Drop(u32 i) noexcept {
            std::copy(key.begin() + i + 1, key.begin() + count, key.begin() + i);
            std::copy(to.begin() + i + 1, to.begin() + count, to.begin() + i);
            key[--count] = None;
        }
        /// All from i on goes to the end of the other.
        void Shift(u32 i, Shelf& other) noexcept {
            std::copy(key.begin() + i, key.begin() + count, other.key.begin() + other.count);
            std::copy(to.begin() + i, to.begin() + count, other.to.begin() + other.count);
            std::fill(key.begin() + i, key.begin() + count, None);
            other.count += count - i, count = i, other.end = end;
        }
    };
    static constexpr u64 None = ~u64{0}; ///< No key
    static constexpr u32 MostLevels = 24;
    struct Step {
        Shelf* shelf;
        u32 i;
    };
    using Path = std::array<Step, MostLevels>;

    template <bool Const>
    class Iterator {
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type = std::pair<const u64, Value>;
        using difference_type = std::ptrdiff_t;
        using reference = std::conditional_t<Const, const value_type&, value_type&>;
        using pointer = std::conditional_t<Const, const value_type*, value_type*>;
        Iterator() = default;
        operator Iterator<true>() const noexcept requires(!Const) { return Iterator<true>{at}; }
        [[nodiscard]] reference operator*() const noexcept { return static_cast<Node*>(at)->pair; }
        [[nodiscard]] pointer operator->() const noexcept { return &**this; }
        Iterator& operator++() noexcept { return at = at->next, *this; }
        Iterator& operator--() noexcept { return at = at->before, *this; }
        Iterator operator++(int) noexcept { return Iterator{std::exchange(at, at->next)}; }
        Iterator operator--(int) noexcept { return Iterator{std::exchange(at, at->before)}; }
        bool operator==(const Iterator&) const noexcept = default;

    private:
        friend class Table;
        friend class Iterator<false>;
        explicit Iterator(Links* at_) noexcept : at{at_} {}
        Links* at{};
    };

public:
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;

    Table() = default;
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;
    ~Table() {
        while (!empty()) erase(begin());
        if (root) shelves.Give(root);
    }

    [[nodiscard]] iterator begin() noexcept { return iterator{ends.next}; }
    [[nodiscard]] iterator end() noexcept { return iterator{&ends}; }
    [[nodiscard]] const_iterator begin() const noexcept { return const_iterator{ends.next}; }
    [[nodiscard]] const_iterator end() const noexcept { return const_iterator{&ends}; }
    [[nodiscard]] bool empty() const noexcept { return entries == 0; }
    [[nodiscard]] size_t size() const noexcept { return entries; }
    [[nodiscard]] size_t Bytes() const noexcept { return (nodes.Blocks() + shelves.Blocks()) * NodePool::BlockBytes; }

    [[nodiscard]] iterator lower_bound(u64 at) { return iterator{Lower(at)}; }
    [[nodiscard]] iterator upper_bound(u64 at) { return iterator{Lower(at + (at != None))}; }
    [[nodiscard]] iterator find(u64 at) { return iterator{Find(at)}; }
    [[nodiscard]] const_iterator lower_bound(u64 at) const { return const_iterator{Lower(at)}; }
    [[nodiscard]] const_iterator upper_bound(u64 at) const { return const_iterator{Lower(at + (at != None))}; }
    [[nodiscard]] const_iterator find(u64 at) const { return const_iterator{Find(at)}; }

    /// `hint`: what lies behind the new one. Checked, as a map does it; where the key is there already, that one stays.
    template <class... Args>
    iterator emplace_hint(const_iterator hint, u64 key, Args&&... args) {
        Links* next = hint.at;
        if ((next != &ends && KeyOf(next) <= key) || (next->before != &ends && KeyOf(next->before) >= key)) {
            next = Lower(key);
            if (next != &ends && KeyOf(next) == key) return iterator{next};
        }
        Node* const node = new (nodes.Take()) Node{key, std::forward<Args>(args)...};
        node->next = next, node->before = next->before;
        next->before->next = node, next->before = node;
        ++entries;
        Enter(key, node);
        return iterator{node};
    }
    /// A new isolated stretch at `at`.
    iterator Insert(const_iterator hint, u64 at) { return emplace_hint(hint, at); }
    iterator erase(iterator it) noexcept {
        Node* const node = static_cast<Node*>(it.at);
        Leave(node->pair.first);
        Links* const next = node->next;
        next->before = node->before, node->before->next = next;
        --entries;
        node->~Node();
        nodes.Give(node);
        return iterator{next};
    }
    iterator erase(iterator first, iterator last) noexcept {
        while (first != last) first = erase(first);
        return last;
    }
    /// For tests: the shelves say what the nodes say.
    [[nodiscard]] bool Sound() const {
        size_t seen = 0;
        const Links* at = ends.next;
        const auto look = [&](auto&& self, const Shelf& shelf, u32 level, u64 lo, u64 hi) -> bool {
            for (u32 i = 0; i < Shelf::Most; ++i) if (i >= shelf.count ? shelf.key[i] != None : i && shelf.key[i] <= shelf.key[i - 1]) return false;
            for (u32 i = 0; i < shelf.count; ++i) {
                const u64 from = i ? shelf.key[i] : lo, to = i + 1 < shelf.count ? shelf.key[i + 1] : hi;
                if (level + 1 != levels) {
                    if (!self(self, *static_cast<const Shelf*>(shelf.to[i]), level + 1, from, to)) return false;
                    continue;
                }
                if (at != shelf.to[i] || KeyOf(at) != shelf.key[i] || KeyOf(at) < lo || KeyOf(at) >= to || at->next->before != at) return false;
                at = at->next, ++seen;
            }
            return shelf.count != 0 && (level + 1 != levels || shelf.end <= hi);
        };
        return empty() ? ends.next == &ends && ends.before == &ends && levels < 2 && (!root || root->count == 0) : look(look, *root, 0, 0, None) && seen == entries && at == &ends;
    }

private:
    [[nodiscard]] static u64 KeyOf(const Links* node) noexcept { return static_cast<const Node*>(node)->pair.first; }
    [[nodiscard]] Links* Lower(u64 at) const noexcept {
        if (empty()) return &ends;
        at = (std::min)(at, None - 1); // (None stands behind the keys of a shelf; no entry begins at either)
        const Shelf* const shelf = Lowest(at);
        const u32 n = shelf->Upto(at);
        if (n != 0) __builtin_prefetch(shelf->to[n - 1]); // (who asks looks at the one before as well)
        if (n != 0 && shelf->key[n - 1] == at) return static_cast<Node*>(shelf->to[n - 1]);
        return n < shelf->count ? static_cast<Node*>(shelf->to[n]) : static_cast<Node*>(shelf->to[n - 1])->next;
    }
    /// Many come to the same places one after the other (the reports of a page): the lowest shelf of the last question there may be the right one again.
    [[nodiscard]] Shelf* Lowest(u64 at) const noexcept {
        Shelf*& last = lowest[at >> 12 & (lowest.size() - 1)];
        if (last && last->key[0] <= at && at < last->end) return last;
        Shelf* shelf = root;
        for (u32 level = 1; level < levels; ++level) {
            const u32 n = shelf->Upto(at);
            shelf = static_cast<Shelf*>(shelf->to[n - (n != 0)]);
            __builtin_prefetch(&shelf->to); // (its second line comes together with the first)
        }
        return last = shelf;
    }
    [[nodiscard]] Links* Find(u64 at) const noexcept {
        Links* const it = Lower(at);
        return it != &ends && KeyOf(it) == at ? it : &ends;
    }
    /// The way down to the last key that is not larger than `at` (none: to the first).
    void Way(u64 at, Path& path) const noexcept {
        Shelf* shelf = root;
        for (u32 level = 0; level < levels; ++level) {
            const u32 n = shelf->Upto(at);
            path[level] = {shelf, n};
            if (level + 1 != levels) shelf = static_cast<Shelf*>(shelf->to[path[level].i = n - (n != 0)]);
        }
    }
    void Enter(u64 key, void* way) {
        if (!root) root = new (shelves.Take()) Shelf, levels = 1;
        if (Shelf& shelf = *Lowest(key); shelf.count < Shelf::Most && shelf.key[0] <= key && key < shelf.end) return shelf.Put(shelf.Upto(key), key, way);
        Path path;
        Way(key, path);
        for (u32 level = 0; level + 1 < levels; ++level) if (Shelf& shelf = *path[level].shelf; key < shelf.key[0]) shelf.key[0] = key;
        for (u32 level = levels; level-- != 0;) {
            auto [shelf, i] = path[level];
            if (level + 1 != levels) ++i; // (behind the one that was divided)
            if (shelf->count < Shelf::Most) return shelf->Put(i, key, way);
            Shelf* const right = new (shelves.Take()) Shelf;
            if (i == Shelf::Most) { // (many come in order: the left one stays full)
                right->Put(0, key, way);
                right->end = shelf->end;
            } else {
                shelf->Shift(Shelf::Most / 2 + 1, *right);
                if (i <= shelf->count) shelf->Put(i, key, way);
                else right->Put(i - shelf->count, key, way);
            }
            key = right->key[0], way = right;
            shelf->end = key;
        }
        Shelf* const top = new (shelves.Take()) Shelf;
        top->Put(0, root->key[0], root);
        top->Put(1, key, way);
        root = top, ++levels;
    }
    void Leave(u64 key) noexcept {
        if (Shelf& shelf = *Lowest(key); shelf.count > Shelf::Few) return shelf.Drop(shelf.Upto(key) - 1);
        Path path;
        Way(key, path);
        path[levels - 1].i -= 1;
        for (u32 level = levels; level-- != 0;) {
            const auto [shelf, i] = path[level];
            shelf->Drop(i);
            if (level == 0) break;
            const auto [above, own] = path[level - 1];
            if (shelf->count >= Shelf::Few) return;
            if (shelf->count != 0) {
                if (above->count < 2) return;
                const u32 left = own != 0 ? own - 1 : own;
                Shelf &a = *static_cast<Shelf*>(above->to[left]), &b = *static_cast<Shelf*>(above->to[left + 1]);
                if (a.count + b.count > Shelf::Most - Shelf::Few) return;
                b.Shift(0, a);
                path[level - 1].i = left + 1;
                Return(&b);
                continue;
            }
            if (level + 1 == levels && own != 0) static_cast<Shelf*>(above->to[own - 1])->end = shelf->end; // (its left neighbour answers for its places now)
            Return(shelf);
        }
        while (levels > 1 && root->count == 1) {
            Shelf* const below = static_cast<Shelf*>(root->to[0]);
            Return(root);
            root = below, --levels;
        }
    }

    void Return(Shelf* shelf) noexcept {
        std::ranges::replace(lowest, shelf, nullptr);
        shelves.Give(shelf);
    }

    static_assert(sizeof(Node) <= 128); // one line
    NodePool nodes{sizeof(Node)}, shelves{sizeof(Shelf)};
    mutable std::array<Shelf*, 64> lowest{}; ///< By page. Checked by its own keys at each use; none points to a shelf that was given back
    Shelf* root{}; ///< None: nothing was ever entered
    u32 levels{};
    size_t entries{};
    mutable Links ends{&ends, &ends}; ///< In front of the first and behind the last
};

} // namespace VideoCommon::CohBook
