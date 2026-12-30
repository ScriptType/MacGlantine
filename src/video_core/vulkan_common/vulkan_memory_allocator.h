// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "common/common_types.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/vulkan_common/vma.h"

namespace Vulkan {

    class Device;

/// Images over both limits are never backed (title 1's sparse texture arrays reach 4.5G texels,
/// ~23 GB): VMA would quietly place them in system memory once VRAM is full. Texels alone also
/// caught Metroid Prime 4's 1408x256x1008 BC1 and BC6H light volumes (173 and 346 MiB), which
/// then sampled as zero and drew the world black.
constexpr bool IsTooLargeToBack(u64 texels, u64 bytes) {
    return texels > (u64{1} << 28) && bytes > (u64{1} << 30);
}

/// Hints and requirements for the backing memory type of a commit
    enum class MemoryUsage {
        DeviceLocal, ///< Requests device local host visible buffer, falling back to device local memory.
        Upload,      ///< Requires a host visible memory type optimized for CPU to GPU uploads
        Download,    ///< Requires a host visible memory type optimized for GPU to CPU readbacks
        Stream,      ///< Requests device local host visible buffer, falling back host memory.
    };

    template<typename F>
    void ForEachDeviceLocalHostVisibleHeap(const Device &device, F &&f) {
        auto memory_props = device.GetPhysical().GetMemoryProperties().memoryProperties;
        for (size_t i = 0; i < memory_props.memoryTypeCount; i++) {
            auto &memory_type = memory_props.memoryTypes[i];
            if ((memory_type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                (memory_type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                f(memory_type.heapIndex, memory_props.memoryHeaps[memory_type.heapIndex]);
            }
        }
    }

/// Ownership handle of a memory commitment (real VMA allocation).
    class MemoryCommit {
    public:
        MemoryCommit() noexcept = default;

        MemoryCommit(VmaAllocator allocator, VmaAllocation allocation,
                     const VmaAllocationInfo &info) noexcept;

        ~MemoryCommit();

        MemoryCommit(const MemoryCommit &) = delete;

        MemoryCommit &operator=(const MemoryCommit &) = delete;

        MemoryCommit(MemoryCommit &&) noexcept;

        MemoryCommit &operator=(MemoryCommit &&) noexcept;

        [[nodiscard]] std::span<u8> Map();

        [[nodiscard]] std::span<const u8> Map() const;

        void Unmap();

        explicit operator bool() const noexcept { return allocation != nullptr; }

        VkDeviceMemory Memory() const noexcept { return memory; }

        VkDeviceSize Offset() const noexcept { return offset; }

        VkDeviceSize Size() const noexcept { return size; }

        VmaAllocation Allocation() const noexcept { return allocation; }

    private:
        void Release();

        VmaAllocator allocator{};   ///< VMA allocator
        VmaAllocation allocation{};  ///< VMA allocation handle
        VkDeviceMemory memory{};      ///< Underlying VkDeviceMemory chosen by VMA
        VkDeviceSize offset{};      ///< Offset of this allocation inside VkDeviceMemory
        VkDeviceSize size{};        ///< Size of the allocation
        void *mapped_ptr{};  ///< Optional persistent mapped pointer
    };

/// Memory allocator container.
/// Allocates and releases memory allocations on demand.
    class MemoryAllocator {
    public:
        /**
         * Construct memory allocator
         *
         * @param device_  Device to allocate from
         *
         * @throw vk::Exception on failure
         */
        explicit MemoryAllocator(const Device &device_);

        ~MemoryAllocator();

        MemoryAllocator &operator=(const MemoryAllocator &) = delete;

        MemoryAllocator(const MemoryAllocator &) = delete;

        /// `dedicated`: own device memory, returned to the driver on destruction (short-lived
        /// images would otherwise leave holes in the shared blocks).
        vk::Image CreateImage(const VkImageCreateInfo &ci, bool dedicated = false) const;

        /// A sparse resident image with nothing bound (reads return zero, writes are dropped), or
        /// a null image when the device can't make one.
        vk::Image CreateUnbackedImage(const VkImageCreateInfo &ci) const;

        /// Device memory to bind to part of a sparse resource. Null when there is none left.
        VmaAllocation AllocateSparseMemory(const VkMemoryRequirements &requirements,
                                           VkDeviceMemory &memory, VkDeviceSize &offset) const;

        void FreeSparseMemory(VmaAllocation allocation) const;

        /// Sparse images are made with VK_IMAGE_CREATE_SPARSE_ALIASED_BIT, so one heap tile may
        /// back several of their tiles: the driver can do it (KosmicKrisp probes Metal for it)
        /// and EDEN_NX2_SPARSE_ALIAS is not 0.
        [[nodiscard]] bool SparseAliasing() const noexcept {
            return sparse_aliasing;
        }

        /// AllocateSparseMemory from a pool of its own whose blocks are `requirements.size`
        /// each (the first call's): a slab of sparse tiles is a block, so a freed slab's
        /// memory goes back to the system instead of staying in a shared block. Freed with
        /// FreeSparseMemory. Falls back to AllocateSparseMemory when the pool cannot be made.
        VmaAllocation AllocateSparseSlab(const VkMemoryRequirements &requirements,
                                         VkDeviceMemory &memory, VkDeviceSize &offset) const;

        vk::Buffer CreateBuffer(const VkBufferCreateInfo &ci, MemoryUsage usage) const;

        vk::Buffer CreateBuffer(const VkBufferCreateInfo &ci, MemoryUsage usage,
                                VkDeviceSize min_alignment) const;

        /**
         * Commits a memory with the specified requirements.
         *
         * @param requirements Requirements returned from a Vulkan call.
         * @param usage        Indicates how the memory will be used.
         *
         * @returns A memory commit.
         */
        MemoryCommit Commit(const VkMemoryRequirements &requirements, MemoryUsage usage);

        /// Commits memory required by the buffer and binds it (for buffers created outside VMA).
        MemoryCommit Commit(const vk::Buffer &buffer, MemoryUsage usage);

    private:
        static bool IsAutoUsage(VmaMemoryUsage u) noexcept {
            switch (u) {
                case VMA_MEMORY_USAGE_AUTO:
                case VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE:
                case VMA_MEMORY_USAGE_AUTO_PREFER_HOST:
                    return true;
                default:
                    return false;
            }
        }

        /// Whether the driver makes `ci` as a sparse resident image (its format, type, tiling,
        /// usage, flags, samples and size), so CreateUnbackedImage can't fail for it.
        bool SupportsUnbackedImage(const VkImageCreateInfo &ci) const;

        /// `ci` bound to its own device memory outside VMA, past its budget; null when the driver
        /// has none either.
        vk::Image CreateImageOutsideBudget(const VkImageCreateInfo &ci) const;

        const Device &device;                              ///< Device handle.
        VmaAllocator allocator;                           ///< VMA allocator.
        const VkPhysicalDeviceMemoryProperties properties; ///< Physical device memory properties.
        VkDeviceSize buffer_image_granularity;            ///< Adjacent buffer/image granularity
        u32 valid_memory_types{~0u};
        mutable VmaPool sparse_slab_pool{};      ///< AllocateSparseSlab's (made at first use)
        mutable VkDeviceSize sparse_slab_size{}; ///< Its block size
        mutable bool sparse_slab_pool_failed{};
        bool sparse_aliasing{};

        /// SupportsUnbackedImage per format, type, tiling, usage, flags, samples and view formats.
        struct SparseSupport {
            bool supported{};
            VkImageFormatProperties limits{};
        };
        using SparseSupportKey = std::tuple<VkFormat, VkImageType, VkImageTiling,
                                            VkImageUsageFlags, VkImageCreateFlags,
                                            VkSampleCountFlagBits, std::vector<VkFormat>>;
        mutable std::mutex sparse_support_mutex;
        mutable std::map<SparseSupportKey, SparseSupport> sparse_support;
    };

    /// Logs VMA's blocks and allocations per memory type, and each heap's budget.
    void LogMemoryStatistics(const Device& device);

    /// All heaps: the driver's usage (KosmicKrisp: Metal's currentAllocatedSize) and budget, VMA's
    /// block bytes and the bytes of its allocations in them, and the heaps' size (KosmicKrisp:
    /// recommendedMaxWorkingSetSize) (memory census).
    void ReadHeapBudgets(const Device& device, u64& usage, u64& budget, u64& blocks, u64& allocated,
                         u64& heap_size);

    /// Memory census (detail lines, the allocating thread only): per memory type with blocks,
    /// "[type,heap,flags,block MiB,allocation MiB,blocks,allocations]" as a JSON array.
    [[nodiscard]] std::string ReadVmaTypes(const Device& device);

} // namespace Vulkan
