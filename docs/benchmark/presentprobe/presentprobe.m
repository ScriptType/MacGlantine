// SPDX-FileCopyrightText: 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// presentprobe: an app-neutral frame-presentation probe for the MacGlantine vs Lichii comparison.
// Load it into any Metal app with
//   DYLD_INSERT_LIBRARIES=/path/presentprobe.dylib PRESENTPROBE_OUT=/path/present.jsonl <app>
// (only for binaries without hardened runtime, e.g. ad-hoc signed ones). Without PRESENTPROBE_OUT it does nothing.
//
// It wraps -[CAMetalLayer nextDrawable] and registers a presented handler on every drawable the app obtains.
// Each handler call writes one JSONL record:
//   {"k":"p","id":<drawableID>,"t":<presentedTime s, 0 = never shown>,"cb":<CACurrentMediaTime at callback>,
//    "w":<CLOCK_REALTIME at callback, s>}
// Every second (and at exit) a memory record: {"k":"m","w":...,"gpu":<MTLDevice.currentAllocatedSize bytes>}.
// The first line ("k":"h") maps the two clocks: media time and wall time read together.
// presentedTime and CACurrentMediaTime share one clock (mach host time), so intervals between consecutive
// presentedTime values are the on-glass frame intervals; "w" lets a driver cut windows by wall clock.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static FILE *g_out;
static os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLDevice> g_device; // first device seen on a layer (strong ref, set once under g_lock)
static id<CAMetalDrawable> (*g_orig_next)(id, SEL);
static _Atomic unsigned long long g_records;
static dispatch_source_t g_timer;

static double wall_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void write_line(const char *line) {
    os_unfair_lock_lock(&g_lock);
    fputs(line, g_out);
    os_unfair_lock_unlock(&g_lock);
    atomic_fetch_add_explicit(&g_records, 1, memory_order_relaxed);
}

static id<CAMetalDrawable> probe_next_drawable(id self, SEL cmd) {
    id<CAMetalDrawable> drawable = g_orig_next(self, cmd);
    if (drawable == nil) {
        return nil;
    }
    if (g_device == nil) {
        id<MTLDevice> device = ((CAMetalLayer *)self).device;
        os_unfair_lock_lock(&g_lock);
        if (g_device == nil && device != nil) {
            g_device = device;
        }
        os_unfair_lock_unlock(&g_lock);
    }
    [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
        char line[192];
        snprintf(line, sizeof line, "{\"k\":\"p\",\"id\":%lu,\"t\":%.6f,\"cb\":%.6f,\"w\":%.6f}\n",
                 (unsigned long)shown.drawableID, shown.presentedTime, CACurrentMediaTime(), wall_now());
        write_line(line);
    }];
    return drawable;
}

static void write_memory(void) {
    id<MTLDevice> device = g_device;
    if (device == nil) {
        return;
    }
    char line[128];
    snprintf(line, sizeof line, "{\"k\":\"m\",\"w\":%.6f,\"gpu\":%llu}\n", wall_now(),
             (unsigned long long)device.currentAllocatedSize);
    write_line(line);
}

static void probe_exit(void) {
    if (g_out == NULL) {
        return;
    }
    write_memory();
    os_unfair_lock_lock(&g_lock);
    fflush(g_out);
    os_unfair_lock_unlock(&g_lock);
}

__attribute__((constructor)) static void probe_init(void) {
    const char *path = getenv("PRESENTPROBE_OUT");
    if (path == NULL || *path == '\0') {
        return;
    }
    g_out = fopen(path, "a");
    if (g_out == NULL) {
        return;
    }
    setvbuf(g_out, NULL, _IOFBF, 1 << 16);
    Method m = class_getInstanceMethod([CAMetalLayer class], @selector(nextDrawable));
    if (m == NULL) {
        fprintf(g_out, "{\"k\":\"e\",\"msg\":\"CAMetalLayer nextDrawable not found\"}\n");
        fflush(g_out);
        return;
    }
    g_orig_next = (id<CAMetalDrawable>(*)(id, SEL))method_setImplementation(m, (IMP)probe_next_drawable);
    char line[160];
    snprintf(line, sizeof line, "{\"k\":\"h\",\"pid\":%d,\"media\":%.6f,\"w\":%.6f,\"v\":1}\n", getpid(),
             CACurrentMediaTime(), wall_now());
    write_line(line);
    atexit(probe_exit);
    // Flush and sample GPU memory once a second on a utility-QoS thread (no work on the app's threads).
    dispatch_queue_t q = dispatch_queue_create("presentprobe", DISPATCH_QUEUE_SERIAL);
    dispatch_set_target_queue(q, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
    dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), NSEC_PER_SEC,
                              NSEC_PER_SEC / 10);
    dispatch_source_set_event_handler(timer, ^{
        write_memory();
        os_unfair_lock_lock(&g_lock);
        fflush(g_out);
        os_unfair_lock_unlock(&g_lock);
    });
    dispatch_resume(timer);
    g_timer = timer; // the timer lives for the process
}
