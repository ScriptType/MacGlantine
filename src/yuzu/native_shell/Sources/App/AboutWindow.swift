// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import AppKit
import SwiftUI

/// About MacGlantine: the build details that window titles no longer carry, with a Copy button,
/// the licence and, in a package, the licence texts of everything in it and the source address.
@MainActor
final class AboutWindowController {
    private let window: NSWindow

    init() {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 460, height: 360),
                          styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = "About MacGlantine"
        window.isReleasedWhenClosed = false
        window.center()
    }

    func show() {
        // Read on every open: the renderer line is only known while a game runs.
        let info = AppBridge.about()
        window.contentView = NSHostingView(rootView: AboutView(info: info))
        window.setContentSize(window.contentView?.fittingSize ?? NSSize(width: 460, height: 360))
        window.makeKeyAndOrderFront(nil)
    }
}

private struct AboutView: View {
    let info: AboutInfo?

    var body: some View {
        VStack(spacing: 14) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 96, height: 96)
            VStack(spacing: 2) {
                Wordmark(size: 34)
                if let variant = info?.variant, !variant.isEmpty {
                    Text(variant).font(.headline).foregroundStyle(.secondary)
                }
            }
            if let info {
                Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 5) {
                    row("Build", "\(info.build) (\(info.branch))")
                    row("Version", info.version)
                    row("Built", info.buildDate)
                    row("Compiler", info.compiler)
                    if !info.driver.isEmpty {
                        row("Driver", info.driver)
                        row("", info.driverDetail)
                    }
                    if !info.renderer.isEmpty {
                        row("Renderer", info.renderer)
                    }
                    row("System", info.os)
                    row("", info.machine)
                }
                .font(.callout)
                .textSelection(.enabled)
            }
            Text("Free software under the GNU General Public License, version 3 or later.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            HStack(spacing: 10) {
                if let licenses = info?.licenses, !licenses.isEmpty {
                    Button("Licenses & Acknowledgements") {
                        NSWorkspace.shared.open(URL(fileURLWithPath: licenses, isDirectory: true))
                    }
                }
                if let source = info?.sourceUrl, let url = URL(string: source), !source.isEmpty {
                    Button("Source Code") { NSWorkspace.shared.open(url) }
                }
                Button("Copy") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(info?.copyText ?? Brand.name, forType: .string)
                }
            }
        }
        .padding(24)
        .frame(width: 460)
        .surface()
    }

    @ViewBuilder
    private func row(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
            Text(value)
        }
    }
}
