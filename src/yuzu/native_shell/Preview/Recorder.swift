// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Preview tool: short films of motion. A parked window (under the desktop picture, never visible)
// is recorded as the window server composites it, while a script of timed steps changes the
// models the way a person would (select a game, press Play, pick a pane). Output: H.264 in .mp4.

import AppKit
import AVFoundation
import ScreenCaptureKit

/// Writes the frames of one window to a movie file.
final class Recorder: NSObject, SCStreamOutput, @unchecked Sendable {
    private let stream: SCStream
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let queue = DispatchQueue(label: "glantine.preview.recorder")
    private var started = false
    private var frames = 0

    init(window: SCWindow, pixels: CGSize, url: URL) throws {
        let configuration = SCStreamConfiguration()
        configuration.width = Int(pixels.width)
        configuration.height = Int(pixels.height)
        configuration.minimumFrameInterval = CMTime(value: 1, timescale: 60)
        configuration.showsCursor = false
        configuration.pixelFormat = kCVPixelFormatType_32BGRA
        configuration.queueDepth = 6
        stream = SCStream(filter: SCContentFilter(desktopIndependentWindow: window),
                          configuration: configuration, delegate: nil)
        try? FileManager.default.removeItem(at: url)
        writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: configuration.width,
            AVVideoHeightKey: configuration.height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 14_000_000],
        ])
        input.expectsMediaDataInRealTime = true
        writer.add(input)
        super.init()
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
    }

    func start() async throws {
        try await stream.startCapture()
    }

    /// Stops and closes the file; returns the number of frames written.
    func finish() async -> Int {
        try? await stream.stopCapture()
        let count = queue.sync { frames }
        guard queue.sync(execute: { started }) else { return 0 }
        input.markAsFinished()
        await writer.finishWriting()
        return count
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer buffer: CMSampleBuffer, of type: SCStreamOutputType) {
        // Only frames with new content (the stream also reports idle ones).
        guard type == .screen, buffer.isValid,
              let attachments = CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: false)
                  as? [[SCStreamFrameInfo: Any]],
              let status = attachments.first?[.status] as? Int, status == SCFrameStatus.complete.rawValue
        else { return }
        if !started {
            started = true
            writer.startWriting()
            writer.startSession(atSourceTime: buffer.presentationTimeStamp)
        }
        if input.isReadyForMoreMediaData, input.append(buffer) {
            frames += 1
        }
    }
}

@MainActor
enum Movie {
    /// Result of async work, handed from its task to the main thread under a lock.
    private final class Box<Value>: @unchecked Sendable {
        private let lock = NSLock()
        private var value: Value?
        private var done = false

        func finish(_ result: Value?) {
            lock.withLock { (value, done) = (result, true) }
        }

        var result: (done: Bool, value: Value?) {
            lock.withLock { (done, value) }
        }
    }

    /// Runs async work to its end while the main run loop keeps turning.
    private static func wait<Value>(_ work: @escaping @Sendable () async -> Value?) -> Value? {
        let box = Box<Value>()
        Task.detached {
            box.finish(await work())
        }
        while !box.result.done {
            RunLoop.main.run(until: Date().addingTimeInterval(0.01))
        }
        return box.result.value
    }

    /// Records `window` for `seconds`; each step runs once at its time (seconds from the start).
    /// `scale`: pixels per point of the film (the window's own when nil).
    static func record(_ window: NSWindow, _ name: String, seconds: TimeInterval, scale: CGFloat? = nil,
                       steps: [(TimeInterval, @MainActor () -> Void)]) {
        let url = Snapshot.outDir.appendingPathComponent("\(name).mp4")
        let id = CGWindowID(window.windowNumber)
        let scale = scale ?? window.backingScaleFactor
        let pixels = CGSize(width: window.frame.width * scale, height: window.frame.height * scale)
        let recorder: Recorder? = wait {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
                guard let target = content.windows.first(where: { $0.windowID == id }) else {
                    print("FAILED \(url.path): the window server does not list window \(id)")
                    return nil
                }
                let recorder = try Recorder(window: target, pixels: pixels, url: url)
                try await recorder.start()
                return recorder
            } catch {
                print("FAILED \(url.path): \(error.localizedDescription)")
                return nil
            }
        }
        guard let recorder else { return }
        var pending = steps.sorted { $0.0 < $1.0 }
        let start = Date()
        while Date().timeIntervalSince(start) < seconds {
            while let next = pending.first, next.0 <= Date().timeIntervalSince(start) {
                pending.removeFirst()
                next.1()
            }
            RunLoop.main.run(until: Date().addingTimeInterval(1.0 / 120))
        }
        let frames = wait { await recorder.finish() } ?? 0
        print("\(frames > 0 ? "wrote" : "FAILED") \(url.path) (\(frames) frames)")
    }
}
