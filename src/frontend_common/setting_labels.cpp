// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 Torzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <fmt/format.h>

#include "common/settings.h"
#include "common/settings_enums.h"
#include "common/time_zone.h"
#include "frontend_common/setting_labels.h"

namespace SettingLabels {

const EnumLabelMap& Enumerations() {
    static const EnumLabelMap labels = [] {
        EnumLabelMap table;

#define PAIR(ENUM, VALUE, LABEL)                                                                   \
    { static_cast<u32>(Settings::ENUM::VALUE), std::string{LABEL} }

    // Intentionally skipping VSyncMode to let the UI fill that one out
    table.insert({Settings::EnumMetadata<Settings::AppletMode>::Index(),
                          {
                              PAIR(AppletMode, HLE, "Built-in"),
                              PAIR(AppletMode, LLE, "Console firmware"),
                              PAIR(AppletMode, Disabled, "Disabled"),
                          }});

    table.insert({Settings::EnumMetadata<Settings::SpirvOptimizeMode>::Index(),
                          {
                              PAIR(SpirvOptimizeMode, Never, "Never"),
                              PAIR(SpirvOptimizeMode, OnLoad, "On Load"),
                              PAIR(SpirvOptimizeMode, Always, "Always"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::AstcDecodeMode>::Index(),
                          {
                              PAIR(AstcDecodeMode, Cpu, "CPU"),
                              PAIR(AstcDecodeMode, Gpu, "GPU"),
                              PAIR(AstcDecodeMode, CpuAsynchronous, "CPU Asynchronous"),
                          }});
    table.insert(
        {Settings::EnumMetadata<Settings::AstcRecompression>::Index(),
         {
             PAIR(AstcRecompression, Uncompressed, "Uncompressed (Best quality)"),
             PAIR(AstcRecompression, Bc1, "BC1 (Low quality)"),
             PAIR(AstcRecompression, Bc3, "BC3 (Medium quality)"),
         }});
    table.insert({Settings::EnumMetadata<Settings::FramePacingMode>::Index(),
                          {
                              PAIR(FramePacingMode, Target_Auto, "Auto"),
                              PAIR(FramePacingMode, Target_30, "30 FPS"),
                              PAIR(FramePacingMode, Target_60, "60 FPS"),
                              PAIR(FramePacingMode, Target_90, "90 FPS"),
                              PAIR(FramePacingMode, Target_120, "120 FPS"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::VramUsageMode>::Index(),
                          {
                              PAIR(VramUsageMode, Conservative, "Conservative"),
                              PAIR(VramUsageMode, Aggressive, "Aggressive"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::MemoryProfile>::Index(),
                          {
                              PAIR(MemoryProfile, Standard, "Standard"),
                              PAIR(MemoryProfile, Low, "Low memory"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::HintedTextureLayout>::Index(),
                  {
                      PAIR(HintedTextureLayout, Auto, "Auto"),
                      PAIR(HintedTextureLayout, Native, "Native"),
                  }});
    table.insert({Settings::EnumMetadata<Settings::OutputImageCompression>::Index(),
                  {
                      PAIR(OutputImageCompression, Auto, "Auto"),
                      PAIR(OutputImageCompression, On, "On"),
                      PAIR(OutputImageCompression, Off, "Off"),
                  }});
    table.insert({Settings::EnumMetadata<Settings::GpuAccuracy>::Index(),
                          {
                              PAIR(GpuAccuracy, Low, "Fast"),
                              PAIR(GpuAccuracy, High, "Accurate"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::DmaAccuracy>::Index(),
                          {
                              PAIR(DmaAccuracy, Default, "Default"),
                              PAIR(DmaAccuracy, Unsafe, "Fast (less safe)"),
                              PAIR(DmaAccuracy, Safe, "Safe (more stable)"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::GpuFenceBehavior>::Index(),
                          {
                              PAIR(GpuFenceBehavior, Default, "Default"),
                              PAIR(GpuFenceBehavior, Immediate, "Immediate"),
                              PAIR(GpuFenceBehavior, Balanced, "Balanced"),
                              PAIR(GpuFenceBehavior, Accurate, "Accurate"),
                          }});
    table.insert(
        {Settings::EnumMetadata<Settings::CpuAccuracy>::Index(),
         {
             PAIR(CpuAccuracy, Auto, "Auto"),
             PAIR(CpuAccuracy, Accurate, "Accurate"),
             PAIR(CpuAccuracy, Unsafe, "Fast (unsafe)"),
             PAIR(CpuAccuracy, Paranoid, "Paranoid (slowest)"),
             PAIR(CpuAccuracy, Debugging, "Debugging"),
         }});
    table.insert({Settings::EnumMetadata<Settings::CpuBackend>::Index(),
                          {
                              PAIR(CpuBackend, Dynarmic, "Dynarmic"),
                              PAIR(CpuBackend, Nce, "NCE"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::FullscreenMode>::Index(),
                          {
                              PAIR(FullscreenMode, Borderless, "Borderless Windowed"),
                              PAIR(FullscreenMode, Exclusive, "Exclusive Fullscreen"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::FeedbackBarriers>::Index(),
                  {
                      PAIR(FeedbackBarriers, Off, "Off"),
                      PAIR(FeedbackBarriers, Automatic, "Automatic (Default)"),
                      PAIR(FeedbackBarriers, Full, "Full"),
                  }});
    table.insert({Settings::EnumMetadata<Settings::NvdecEmulation>::Index(),
                          {
                              PAIR(NvdecEmulation, Off, "Off (no video)"),
                              PAIR(NvdecEmulation, Cpu, "CPU"),
                              PAIR(NvdecEmulation, Gpu, "GPU (Default)"),
                          }});
    table.insert(
        {Settings::EnumMetadata<Settings::ResolutionSetup>::Index(),
         {
             PAIR(ResolutionSetup, Res1_4X, "0.25X (180p/270p) [EXPERIMENTAL]"),
             PAIR(ResolutionSetup, Res1_2X, "0.5X (360p/540p) [EXPERIMENTAL]"),
             PAIR(ResolutionSetup, Res3_4X, "0.75X (540p/810p) [EXPERIMENTAL]"),
             PAIR(ResolutionSetup, Res1X, "1X (720p/1080p)"),
             PAIR(ResolutionSetup, Res5_4X, "1.25X (900p/1350p) [EXPERIMENTAL]"),
             PAIR(ResolutionSetup, Res3_2X, "1.5X (1080p/1620p) [EXPERIMENTAL]"),
             PAIR(ResolutionSetup, Res2X, "2X (1440p/2160p)"),
             PAIR(ResolutionSetup, Res3X, "3X (2160p/3240p)"),
             PAIR(ResolutionSetup, Res4X, "4X (2880p/4320p)"),
             PAIR(ResolutionSetup, Res5X, "5X (3600p/5400p)"),
             PAIR(ResolutionSetup, Res6X, "6X (4320p/6480p)"),
             PAIR(ResolutionSetup, Res7X, "7X (5040p/7560p)"),
             PAIR(ResolutionSetup, Res8X, "8X (5760p/8640p)"),
         }});
    table.insert({Settings::EnumMetadata<Settings::FrameGenType>::Index(),
                          {
                              PAIR(FrameGenType, Lsfg, "Lossless Scaling (LSFG)"),
                              PAIR(FrameGenType, Fsr3, "AMD FidelityFX Super Resolution 3 (FSR 3)"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::HdrMode>::Index(),
                          {
                              PAIR(HdrMode, Off, "Off"),
                              PAIR(HdrMode, On, "On"),
                              PAIR(HdrMode, Auto, "Auto"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::HdrSwapchain>::Index(),
                          {
                              PAIR(HdrSwapchain, Scrgb, "scRGB (16-bit float)"),
                              PAIR(HdrSwapchain, Hdr10, "HDR10 (10-bit PQ)"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::ScalingFilter>::Index(),
                          {
                              PAIR(ScalingFilter, NearestNeighbor, "Nearest Neighbor"),
                              PAIR(ScalingFilter, Bilinear, "Bilinear"),
                              PAIR(ScalingFilter, Bicubic, "Bicubic"),
                              PAIR(ScalingFilter, Gaussian, "Gaussian"),
                              PAIR(ScalingFilter, Lanczos, "Lanczos"),
                              PAIR(ScalingFilter, ScaleForce, "ScaleForce"),
                              PAIR(ScalingFilter, Fsr, "AMD FidelityFX Super Resolution"),
                              PAIR(ScalingFilter, Area, "Area"),
                              PAIR(ScalingFilter, Mmpx, "MMPX"),
                              PAIR(ScalingFilter, ZeroTangent, "Zero-Tangent"),
                              PAIR(ScalingFilter, BSpline, "B-Spline"),
                              PAIR(ScalingFilter, Mitchell, "Mitchell"),
                              PAIR(ScalingFilter, Spline1, "Spline-1"),
                              PAIR(ScalingFilter, Sgsr, "Snapdragon Game Super Resolution"),
                              PAIR(ScalingFilter, SgsrEdge, "Snapdragon Game Super Resolution EdgeDir"),
                              PAIR(ScalingFilter, Fsr3, "AMD FidelityFX Super Resolution 3"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::AntiAliasing>::Index(),
                          {
                              PAIR(AntiAliasing, None, "None"),
                              PAIR(AntiAliasing, Fxaa, "FXAA"),
                              PAIR(AntiAliasing, Smaa, "SMAA"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::AspectRatio>::Index(),
                          {
                              PAIR(AspectRatio, R16_9, "Default (16:9)"),
                              PAIR(AspectRatio, R4_3, "Force 4:3"),
                              PAIR(AspectRatio, R21_9, "Force 21:9"),
                              PAIR(AspectRatio, R16_10, "Force 16:10"),
                              PAIR(AspectRatio, Stretch, "Stretch to Window"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::AnisotropyMode>::Index(),
                          {
                              PAIR(AnisotropyMode, Automatic, "Automatic"),
                              PAIR(AnisotropyMode, Default, "Default"),
                              PAIR(AnisotropyMode, X2, "2x"),
                              PAIR(AnisotropyMode, X4, "4x"),
                              PAIR(AnisotropyMode, X8, "8x"),
                              PAIR(AnisotropyMode, X16, "16x"),
                          }});
    table.insert(
        {Settings::EnumMetadata<Settings::Language>::Index(),
         {
             PAIR(Language, Japanese, "Japanese (日本語)"),
             PAIR(Language, EnglishAmerican, "American English"),
             PAIR(Language, French, "French (français)"),
             PAIR(Language, German, "German (Deutsch)"),
             PAIR(Language, Italian, "Italian (italiano)"),
             PAIR(Language, Spanish, "Spanish (español)"),
             PAIR(Language, Chinese, "Chinese"),
             PAIR(Language, Korean, "Korean (한국어)"),
             PAIR(Language, Dutch, "Dutch (Nederlands)"),
             PAIR(Language, Portuguese, "Portuguese (português)"),
             PAIR(Language, Russian, "Russian (Русский)"),
             PAIR(Language, Taiwanese, "Taiwanese"),
             PAIR(Language, EnglishBritish, "British English"),
             PAIR(Language, FrenchCanadian, "Canadian French"),
             PAIR(Language, SpanishLatin, "Latin American Spanish"),
             PAIR(Language, ChineseSimplified, "Simplified Chinese"),
             PAIR(Language, ChineseTraditional, "Traditional Chinese (正體中文)"),
             PAIR(Language, PortugueseBrazilian, "Brazilian Portuguese (português do Brasil)"),
             PAIR(Language, Polish, "Polish (polska)"),
             PAIR(Language, Thai, "Thai (แบบไทย)"),
         }});
    table.insert({Settings::EnumMetadata<Settings::Region>::Index(),
                          {
                              PAIR(Region, Japan, "Japan"),
                              PAIR(Region, Usa, "USA"),
                              PAIR(Region, Europe, "Europe"),
                              PAIR(Region, Australia, "Australia"),
                              PAIR(Region, China, "China"),
                              PAIR(Region, Korea, "Korea"),
                              PAIR(Region, Taiwan, "Taiwan"),
                          }});
    table.insert(
        {Settings::EnumMetadata<Settings::TimeZone>::Index(),
         {
             {static_cast<u32>(Settings::TimeZone::Auto),
              fmt::format("Auto ({})", Settings::GetTimeZoneString(Settings::TimeZone::Auto))},
             {static_cast<u32>(Settings::TimeZone::Default),
              fmt::format("Default ({})", Common::TimeZone::GetDefaultTimeZone())},
             PAIR(TimeZone, Cet, "CET"),
             PAIR(TimeZone, Cst6Cdt, "CST6CDT"),
             PAIR(TimeZone, Cuba, "Cuba"),
             PAIR(TimeZone, Eet, "EET"),
             PAIR(TimeZone, Egypt, "Egypt"),
             PAIR(TimeZone, Eire, "Eire"),
             PAIR(TimeZone, Est, "EST"),
             PAIR(TimeZone, Est5Edt, "EST5EDT"),
             PAIR(TimeZone, Gb, "GB"),
             PAIR(TimeZone, GbEire, "GB-Eire"),
             PAIR(TimeZone, Gmt, "GMT"),
             PAIR(TimeZone, GmtPlusZero, "GMT+0"),
             PAIR(TimeZone, GmtMinusZero, "GMT-0"),
             PAIR(TimeZone, GmtZero, "GMT0"),
             PAIR(TimeZone, Greenwich, "Greenwich"),
             PAIR(TimeZone, Hongkong, "Hongkong"),
             PAIR(TimeZone, Hst, "HST"),
             PAIR(TimeZone, Iceland, "Iceland"),
             PAIR(TimeZone, Iran, "Iran"),
             PAIR(TimeZone, Israel, "Israel"),
             PAIR(TimeZone, Jamaica, "Jamaica"),
             PAIR(TimeZone, Japan, "Japan"),
             PAIR(TimeZone, Kwajalein, "Kwajalein"),
             PAIR(TimeZone, Libya, "Libya"),
             PAIR(TimeZone, Met, "MET"),
             PAIR(TimeZone, Mst, "MST"),
             PAIR(TimeZone, Mst7Mdt, "MST7MDT"),
             PAIR(TimeZone, Navajo, "Navajo"),
             PAIR(TimeZone, Nz, "NZ"),
             PAIR(TimeZone, NzChat, "NZ-CHAT"),
             PAIR(TimeZone, Poland, "Poland"),
             PAIR(TimeZone, Portugal, "Portugal"),
             PAIR(TimeZone, Prc, "PRC"),
             PAIR(TimeZone, Pst8Pdt, "PST8PDT"),
             PAIR(TimeZone, Roc, "ROC"),
             PAIR(TimeZone, Rok, "ROK"),
             PAIR(TimeZone, Singapore, "Singapore"),
             PAIR(TimeZone, Turkey, "Turkey"),
             PAIR(TimeZone, Uct, "UCT"),
             PAIR(TimeZone, Universal, "Universal"),
             PAIR(TimeZone, Utc, "UTC"),
             PAIR(TimeZone, WSu, "W-SU"),
             PAIR(TimeZone, Wet, "WET"),
             PAIR(TimeZone, Zulu, "Zulu"),
         }});
    table.insert({Settings::EnumMetadata<Settings::AudioMode>::Index(),
                          {
                              PAIR(AudioMode, Mono, "Mono"),
                              PAIR(AudioMode, Stereo, "Stereo"),
                              PAIR(AudioMode, Surround, "Surround"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::MemoryLayout>::Index(),
                          {
                              PAIR(MemoryLayout, Memory_4Gb, "4GB DRAM (Default)"),
                              PAIR(MemoryLayout, Memory_6Gb, "6GB DRAM (Unsafe)"),
                              PAIR(MemoryLayout, Memory_8Gb, "8GB DRAM"),
                              PAIR(MemoryLayout, Memory_10Gb, "10GB DRAM (Unsafe)"),
                              PAIR(MemoryLayout, Memory_12Gb, "12GB DRAM (Unsafe)"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::ConsoleMode>::Index(),
                          {
                              PAIR(ConsoleMode, Docked, "Docked"),
                              PAIR(ConsoleMode, Handheld, "Handheld"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::CpuClock>::Index(),
                          {
                              PAIR(CpuClock, Normal, "Normal"),
                              PAIR(CpuClock, Boost, "Boost"),
                              PAIR(CpuClock, Overclock, "Overclock"),
                          }});
    table.insert(
        {Settings::EnumMetadata<Settings::ConfirmStop>::Index(),
         {
             PAIR(ConfirmStop, Ask_Always, "Always ask (Default)"),
             PAIR(ConfirmStop, Ask_Based_On_Game, "Only when the game requests it"),
             PAIR(ConfirmStop, Ask_Never, "Never ask"),
         }});
    table.insert({Settings::EnumMetadata<Settings::GpuClock>::Index(),
                          {
                              PAIR(GpuClock, Normal, "Normal"),
                              PAIR(GpuClock, Boost, "Boost"),
                              PAIR(GpuClock, Overclock, "Overclock"),
                              PAIR(GpuClock, Auto, "Automatic"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::GpuUnswizzleSize>::Index(),
                          {
                              PAIR(GpuUnswizzleSize, VerySmall, "Very Small (16 MB)"),
                              PAIR(GpuUnswizzleSize, Small, "Small (32 MB)"),
                              PAIR(GpuUnswizzleSize, Normal, "Normal (128 MB)"),
                              PAIR(GpuUnswizzleSize, Large, "Large (256 MB)"),
                              PAIR(GpuUnswizzleSize, VeryLarge, "Very Large (512 MB)"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::GpuUnswizzle>::Index(),
                          {
                              PAIR(GpuUnswizzle, VeryLow, "Very Low (4 MB)"),
                              PAIR(GpuUnswizzle, Low, "Low (8 MB)"),
                              PAIR(GpuUnswizzle, Normal, "Normal (16 MB)"),
                              PAIR(GpuUnswizzle, Medium, "Medium (32 MB)"),
                              PAIR(GpuUnswizzle, High, "High (64 MB)"),
                          }});
    table.insert({Settings::EnumMetadata<Settings::GpuUnswizzleChunk>::Index(),
                          {
                              PAIR(GpuUnswizzleChunk, VeryLow, "Very Low (32)"),
                              PAIR(GpuUnswizzleChunk, Low, "Low (64)"),
                              PAIR(GpuUnswizzleChunk, Normal, "Normal (128)"),
                              PAIR(GpuUnswizzleChunk, Medium, "Medium (256)"),
                              PAIR(GpuUnswizzleChunk, High, "High (512)"),
                          }});

    table.insert({Settings::EnumMetadata<Settings::ExtendedDynamicState>::Index(),
                          {
                              PAIR(ExtendedDynamicState, Disabled, "Disabled"),
                              PAIR(ExtendedDynamicState, EDS1, "ExtendedDynamicState 1"),
                              PAIR(ExtendedDynamicState, EDS2, "ExtendedDynamicState 2"),
                              PAIR(ExtendedDynamicState, EDS3, "ExtendedDynamicState 3"),
                          }});

    table.insert({Settings::EnumMetadata<Settings::GameListMode>::Index(),
                          {
                              PAIR(GameListMode, TreeView, "Tree View"),
                              PAIR(GameListMode, GridView, "Grid View"),
                          }});

#undef PAIR

        return table;
    }();
    return labels;
}

} // namespace SettingLabels
