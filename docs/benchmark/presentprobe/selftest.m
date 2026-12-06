// SPDX-License-Identifier: GPL-3.0-or-later
// presentprobe self-test: an offscreen CAMetalLayer (no window) gets drawables and presents them, so the probe's
// hook and handler path run. Offscreen drawables are never shown: presentedTime is 0 there.
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = device;
        layer.drawableSize = CGSizeMake(64, 64);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        int presented = 0;
        for (int i = 0; i < 5; ++i) {
            @autoreleasepool {
                id<CAMetalDrawable> drawable = [layer nextDrawable];
                if (drawable == nil) {
                    continue;
                }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                [cb presentDrawable:drawable];
                [cb commit];
                [cb waitUntilCompleted];
                ++presented;
            }
        }
        usleep(1500 * 1000); // let handlers and one memory sample run
        printf("selftest: %d drawables presented\n", presented);
    }
    return 0;
}
