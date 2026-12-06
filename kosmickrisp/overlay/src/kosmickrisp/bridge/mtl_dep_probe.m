/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 */

/* MESA_KK_DEP_FENCES self-test, the Metal side (kk_dep_probe.c says what it
 * is for). One command buffer per commit, as the driver submits. Every
 * iteration:
 *
 *    command buffer 1: one long producer encoder, no barrier at all (it
 *       updates a fence nobody waits on, as every encoder in dependency mode)
 *    command buffer 2, committed on its own: the consumer is its FIRST
 *       encoder and starts with the drain, a queue consumer barrier
 *       stages -> stages (kk_dep_open), and nothing else orders it
 *
 * The producer spins per thread / fragment so that a consumer nothing holds
 * back overtakes it: every case first runs a fixed number of times without
 * the drain (the control) and has to race in at least a sixteenth of them,
 * at 4 and then 16 times the spin if it does not at first (a busy machine
 * races less, compute after compute least of all); the drained iterations
 * follow the race rate (20 / rate, at least `iters`), so that a drain failing
 * as often as the control raced gets through with e^-20; a control that does
 * not race
 * proves nothing about the case and the result is inconclusive. Tokens are
 * 16 apart and the clear value follows the token, so what the last iteration
 * left behind never passes for this one's value. An iteration only counts
 * when both commits came back without a GPU error and the checker left its
 * mark (the token): a checker that did not run is not zero mismatches.
 *
 * Storage as the driver's: textures and buffers placed on a placement heap
 * (shared, untracked), every user of a texture through its own view, the
 * producer and the consumer of the buffer through two buffer objects over
 * the same heap range. */

#include "mtl_dep_probe.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#import <Metal/Metal.h>

static const char *const dp_src =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "struct P { uint token; uint spin; uint n; uint iter; uint w; uint zero; uint expect; uint pad; };\n"
   "static uint spin_work(uint x, uint spin) { for (uint k = 0; k < spin; k++) x = x * 1664525u + 1013904223u; return x; }\n"
   "kernel void prod_buf(device uint *B [[buffer(0)]], device const P *p [[buffer(1)]], device uint *sink [[buffer(2)]],\n"
   "                     uint i [[thread_position_in_grid]]) {\n"
   "  if (i >= p->n) return;\n"
   "  uint x = spin_work(i ^ p->token, p->spin); if (x == 0x9E3779B9u) sink[0] = x;\n"
   "  B[i] = p->token + (x & p->zero);\n"
   "}\n"
   "kernel void prod_tex(texture2d<uint, access::write> T [[texture(0)]], device const P *p [[buffer(1)]],\n"
   "                     device uint *sink [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
   "  uint i = g.y * p->w + g.x; if (i >= p->n) return;\n"
   "  uint x = spin_work(i ^ p->token, p->spin); if (x == 0x9E3779B9u) sink[0] = x;\n"
   "  T.write(uint4(p->token + (x & p->zero)), g);\n"
   "}\n"
   "kernel void cons_buf(device const uint *B [[buffer(0)]], device const P *p [[buffer(1)]],\n"
   "                     device atomic_uint *cnt [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
   "  if (i == 0u) atomic_store_explicit(&cnt[2u * p->iter + 1u], p->token, memory_order_relaxed);\n"
   "  if (i >= p->n) return; i = p->n - 1u - i;\n"
   "  if (B[i] != p->token) atomic_fetch_add_explicit(&cnt[2u * p->iter], 1u, memory_order_relaxed);\n"
   "}\n"
   "kernel void check_tex(texture2d<uint, access::read> T [[texture(0)]], device const P *p [[buffer(1)]],\n"
   "                      device atomic_uint *cnt [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {\n"
   "  if (g.x == 0u && g.y == 0u) atomic_store_explicit(&cnt[2u * p->iter + 1u], p->token, memory_order_relaxed);\n"
   "  uint2 r = uint2(p->w - 1u - g.x, p->w - 1u - g.y);\n"
   "  if (r.y * p->w + r.x >= p->n) return;\n"
   "  if (T.read(r).x != p->token + p->expect) atomic_fetch_add_explicit(&cnt[2u * p->iter], 1u, memory_order_relaxed);\n"
   "}\n"
   "struct VO { float4 pos [[position]]; };\n"
   "vertex VO fs_tri(uint vid [[vertex_id]]) {\n"
   "  float2 uv = float2((vid << 1) & 2, vid & 2); VO o; o.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0); return o;\n"
   "}\n"
   "fragment uint4 frag_add1(VO in [[stage_in]], uint4 c [[color(0)]]) { return c + uint4(1u); }\n"
   "fragment uint4 frag_store(VO in [[stage_in]], device const P *p [[buffer(1)]], device uint *sink [[buffer(2)]]) {\n"
   "  uint i = uint(in.pos.y) * p->w + uint(in.pos.x);\n"
   "  uint x = spin_work(i ^ p->token, p->spin); if (x == 0x9E3779B9u) sink[0] = x;\n"
   "  return uint4(p->token + (x & p->zero));\n"
   "}\n";

struct dp_params {
   uint32_t token, spin, n, iter, w, zero, expect, pad;
};

enum dp_prod { DP_PROD_COMPUTE_TEX, DP_PROD_RENDER, DP_PROD_COMPUTE_BUF };
enum dp_cons {
   DP_CONS_LOAD_DRAW,   /* load, a draw adding 1: token + 1 */
   DP_CONS_CLEAR_DRAW,  /* clear to token + 7, the draw adding 1: token + 8 */
   DP_CONS_CLEAR_ONLY,  /* clear to token + 5 and store, no draw: token + 5 */
   DP_CONS_COMPUTE_BUF, /* a dispatch reading the buffer */
   DP_CONS_COMPUTE_TEX, /* a dispatch reading the attachment */
};

static const struct {
   const char *name;
   enum dp_prod prod;
   enum dp_cons cons;
} dp_cases[] = {
   {"compute->load", DP_PROD_COMPUTE_TEX, DP_CONS_LOAD_DRAW},
   {"compute->clear", DP_PROD_COMPUTE_TEX, DP_CONS_CLEAR_DRAW},
   {"compute->clear only", DP_PROD_COMPUTE_TEX, DP_CONS_CLEAR_ONLY},
   {"render->load", DP_PROD_RENDER, DP_CONS_LOAD_DRAW},
   {"render->clear", DP_PROD_RENDER, DP_CONS_CLEAR_DRAW},
   {"render->clear only", DP_PROD_RENDER, DP_CONS_CLEAR_ONLY},
   {"compute->compute", DP_PROD_COMPUTE_BUF, DP_CONS_COMPUTE_BUF},
   {"render->compute", DP_PROD_RENDER, DP_CONS_COMPUTE_TEX},
};
#define DP_NUM_CASES (sizeof(dp_cases) / sizeof(dp_cases[0]))

struct dp_ctx {
   id<MTLDevice> dev;
   id<MTL4CommandQueue> q;
   id<MTL4CommandAllocator> alloc[2];
   id<MTLSharedEvent> ev;
   uint64_t ev_value;
   id<MTL4ArgumentTable> tab, tab_c;
   id<MTLHeap> heap;
   id<MTLTexture> t, t_prod, t_att, t_chk;     /* compute-written attachment */
   id<MTLTexture> t2, t2_prod, t2_att, t2_chk; /* render-written attachment */
   id<MTLBuffer> b_prod, b_cons;               /* one heap range, two objects */
   id<MTLBuffer> params, cnt, sink;
   id<MTLResidencySet> rset;
   id<MTLFence> fence;
   id<MTLComputePipelineState> c_prod_buf, c_prod_tex, c_cons_buf, c_check_tex;
   id<MTLRenderPipelineState> r_add1, r_store;
   MTLStages stages;
   uint32_t w, spin, token;
};

static id<MTLComputePipelineState>
dp_cpso(id<MTLDevice> dev, id<MTL4Compiler> comp, id<MTLLibrary> lib, NSString *name)
{
   MTL4LibraryFunctionDescriptor *fd = [[MTL4LibraryFunctionDescriptor new] autorelease];
   fd.library = lib;
   fd.name = name;
   MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor new] autorelease];
   pd.computeFunctionDescriptor = fd;
   return [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:nil];
}

static id<MTLRenderPipelineState>
dp_rpso(id<MTLDevice> dev, id<MTL4Compiler> comp, id<MTLLibrary> lib, NSString *frag)
{
   MTL4LibraryFunctionDescriptor *vd = [[MTL4LibraryFunctionDescriptor new] autorelease];
   vd.library = lib;
   vd.name = @"fs_tri";
   MTL4LibraryFunctionDescriptor *fd = [[MTL4LibraryFunctionDescriptor new] autorelease];
   fd.library = lib;
   fd.name = frag;
   MTL4RenderPipelineDescriptor *pd = [[MTL4RenderPipelineDescriptor new] autorelease];
   pd.vertexFunctionDescriptor = vd;
   pd.fragmentFunctionDescriptor = fd;
   pd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
   return [comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:nil];
}

static id<MTLTexture>
dp_view(id<MTLTexture> t)
{
   return [t newTextureViewWithPixelFormat:t.pixelFormat
                               textureType:MTLTextureType2D
                                    levels:NSMakeRange(0, 1)
                                    slices:NSMakeRange(0, 1)];
}

/* Everything is created with +1 and released by dp_release only: a run that
 * timed out leaves its objects alone (the GPU may still be at them) */
static bool
dp_setup(struct dp_ctx *c, uint32_t max_iters, char *why, size_t why_size)
{
   id<MTLDevice> dev = c->dev;
   NSError *e = nil;
   const NSUInteger n = (NSUInteger)c->w * c->w;

   id<MTLLibrary> lib = [[dev newLibraryWithSource:@(dp_src)
                                           options:[[MTLCompileOptions new] autorelease]
                                             error:&e] autorelease];
   id<MTL4Compiler> comp =
      [[dev newCompilerWithDescriptor:[[MTL4CompilerDescriptor new] autorelease] error:&e] autorelease];
   if (!lib || !comp) {
      snprintf(why, why_size, "shaders: %s", e ? e.localizedDescription.UTF8String : "no compiler");
      return false;
   }
   c->c_prod_buf = dp_cpso(dev, comp, lib, @"prod_buf");
   c->c_prod_tex = dp_cpso(dev, comp, lib, @"prod_tex");
   c->c_cons_buf = dp_cpso(dev, comp, lib, @"cons_buf");
   c->c_check_tex = dp_cpso(dev, comp, lib, @"check_tex");
   c->r_add1 = dp_rpso(dev, comp, lib, @"frag_add1");
   c->r_store = dp_rpso(dev, comp, lib, @"frag_store");
   if (!c->c_prod_buf || !c->c_prod_tex || !c->c_cons_buf || !c->c_check_tex || !c->r_add1 ||
       !c->r_store) {
      snprintf(why, why_size, "pipelines");
      return false;
   }

   c->q = [dev newMTL4CommandQueue];
   c->alloc[0] = [dev newCommandAllocator];
   c->alloc[1] = [dev newCommandAllocator];
   c->ev = [dev newSharedEvent];
   c->fence = [dev newFence];
   MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor new] autorelease];
   atd.maxBufferBindCount = 4;
   atd.maxTextureBindCount = 1;
   c->tab = [dev newArgumentTableWithDescriptor:atd error:&e];
   c->tab_c = [dev newArgumentTableWithDescriptor:atd error:&e];
   c->rset = [dev newResidencySetWithDescriptor:[[MTLResidencySetDescriptor new] autorelease] error:&e];
   if (!c->q || !c->alloc[0] || !c->alloc[1] || !c->ev || !c->fence || !c->tab || !c->tab_c ||
       !c->rset) {
      snprintf(why, why_size, "queue objects");
      return false;
   }

   const MTLResourceOptions opt = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
   MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                 width:c->w
                                                                                height:c->w
                                                                             mipmapped:NO];
   td.resourceOptions = opt;
   td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
   const MTLSizeAndAlign ta = [dev heapTextureSizeAndAlignWithDescriptor:td];
   const MTLSizeAndAlign ba = [dev heapBufferSizeAndAlignWithLength:n * 4 options:opt];
   const NSUInteger align = MAX(MAX(ta.align, ba.align), 65536);
   const NSUInteger t_size = (ta.size + align - 1) / align * align;
   const NSUInteger b_size = (ba.size + align - 1) / align * align;
   MTLHeapDescriptor *hd = [[MTLHeapDescriptor new] autorelease];
   hd.type = MTLHeapTypePlacement;
   hd.resourceOptions = opt;
   hd.size = 2 * t_size + b_size;
   c->heap = [dev newHeapWithDescriptor:hd];
   if (!c->heap) {
      snprintf(why, why_size, "heap");
      return false;
   }
   c->t = [c->heap newTextureWithDescriptor:td offset:0];
   td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
   c->t2 = [c->heap newTextureWithDescriptor:td offset:t_size];
   c->b_prod = [c->heap newBufferWithLength:n * 4 options:opt offset:2 * t_size];
   c->b_cons = [c->heap newBufferWithLength:n * 4 options:opt offset:2 * t_size];
   if (!c->t || !c->t2 || !c->b_prod || !c->b_cons) {
      snprintf(why, why_size, "heap resources");
      return false;
   }
   c->t_prod = dp_view(c->t);
   c->t_att = dp_view(c->t);
   c->t_chk = dp_view(c->t);
   c->t2_prod = dp_view(c->t2);
   c->t2_att = dp_view(c->t2);
   c->t2_chk = dp_view(c->t2);
   c->params = [dev newBufferWithLength:(NSUInteger)max_iters * sizeof(struct dp_params)
                                options:MTLResourceStorageModeShared];
   /* Per iteration: the mismatches, and the checker's mark */
   c->cnt = [dev newBufferWithLength:(NSUInteger)max_iters * 8 options:MTLResourceStorageModeShared];
   c->sink = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
   if (!c->t_prod || !c->t_att || !c->t_chk || !c->t2_prod || !c->t2_att || !c->t2_chk ||
       !c->params || !c->cnt || !c->sink) {
      snprintf(why, why_size, "views and buffers");
      return false;
   }
   [c->rset addAllocation:c->heap];
   [c->rset addAllocation:c->params];
   [c->rset addAllocation:c->cnt];
   [c->rset addAllocation:c->sink];
   [c->rset commit];
   [c->q addResidencySet:c->rset];
   return true;
}

static void
dp_release(struct dp_ctx *c)
{
   id objs[] = {c->c_prod_buf, c->c_prod_tex, c->c_cons_buf, c->c_check_tex, c->r_add1, c->r_store,
                c->t_prod,     c->t_att,      c->t_chk,      c->t2_prod,     c->t2_att, c->t2_chk,
                c->t,          c->t2,         c->b_prod,     c->b_cons,      c->params, c->cnt,
                c->sink,       c->heap,       c->rset,       c->tab,         c->tab_c,  c->fence,
                c->ev,         c->alloc[0],   c->alloc[1],   c->q};
   for (unsigned i = 0; i < sizeof(objs) / sizeof(objs[0]); i++)
      [objs[i] release];
}

/* Commits one command buffer; its feedback (another thread, after the work)
 * counts it in *errors when the GPU reported an error and signals `done` */
static void
dp_commit(struct dp_ctx *c, id<MTL4CommandBuffer> cb, dispatch_semaphore_t done, int32_t *errors)
{
   [cb endCommandBuffer];
   MTL4CommitOptions *co = [[MTL4CommitOptions new] autorelease];
   [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
      if (fb.error != nil)
         __sync_fetch_and_add(errors, 1);
      dispatch_semaphore_signal(done);
   }];
   [c->q commit:&cb count:1 options:co];
}

static id<MTL4RenderCommandEncoder>
dp_pass(struct dp_ctx *c, id<MTL4CommandBuffer> cb, id<MTLTexture> att, MTLLoadAction load,
        uint32_t clear, id<MTL4ArgumentTable> tab)
{
   MTL4RenderPassDescriptor *d = [[MTL4RenderPassDescriptor new] autorelease];
   d.colorAttachments[0].texture = att;
   d.colorAttachments[0].loadAction = load;
   d.colorAttachments[0].clearColor = MTLClearColorMake(clear, 0, 0, 0);
   d.colorAttachments[0].storeAction = MTLStoreActionStore;
   d.renderTargetWidth = att.width;
   d.renderTargetHeight = att.height;
   id<MTL4RenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:d];
   [e setArgumentTable:tab atStages:MTLRenderStageVertex | MTLRenderStageFragment];
   return e;
}

/* One iteration of case `k`; `drain`: the tested form, else the control.
 * Returns the mismatches the checker counted, DP_TIMEOUT when the GPU did
 * not finish, DP_ERROR when a commit reported an error or the checker did
 * not leave its mark. */
#define DP_TIMEOUT (-1)
#define DP_ERROR   (-2)
static int64_t
dp_iteration(struct dp_ctx *c, unsigned k, uint32_t iter, bool drain)
{
   const enum dp_prod prod = dp_cases[k].prod;
   const enum dp_cons cons = dp_cases[k].cons;
   const uint32_t n = c->w * c->w;
   const MTL4VisibilityOptions vis = MTL4VisibilityOptionResourceAlias;
   const MTLStages compute = MTLStageDispatch | MTLStageBlit;
   const MTLStages render = MTLStageVertex | MTLStageFragment;

   c->token += 16;
   struct dp_params *p = (struct dp_params *)c->params.contents + iter;
   *p = (struct dp_params){
      .token = c->token,
      .spin = c->spin,
      .n = n,
      .iter = iter,
      .w = c->w,
      .expect = cons == DP_CONS_LOAD_DRAW    ? 1u
                : cons == DP_CONS_CLEAR_DRAW ? 8u
                : cons == DP_CONS_CLEAR_ONLY ? 5u
                                             : 0u,
   };
   uint32_t *const cnt = (uint32_t *)c->cnt.contents + 2 * (size_t)iter;
   cnt[0] = cnt[1] = 0;
   /* Leaked on a timeout, with the feedback blocks that write them */
   dispatch_semaphore_t fb_done = dispatch_semaphore_create(0);
   int32_t *errors = calloc(1, sizeof(*errors));
   const bool t2 = prod == DP_PROD_RENDER;
   for (unsigned s = 0; s < 2; s++) {
      id<MTL4ArgumentTable> tab = s ? c->tab_c : c->tab;
      [tab setAddress:(s ? c->b_cons : c->b_prod).gpuAddress atIndex:0];
      [tab setAddress:c->params.gpuAddress + (uint64_t)iter * sizeof(struct dp_params) atIndex:1];
      [tab setAddress:c->sink.gpuAddress atIndex:2];
      [tab setAddress:c->cnt.gpuAddress atIndex:3];
      [tab setTexture:(s ? (t2 ? c->t2_chk : c->t_chk) : c->t_prod).gpuResourceID atIndex:0];
   }
   [c->alloc[0] reset];
   [c->alloc[1] reset];

   /* Command buffer 1: the producer, nothing after it */
   id<MTL4CommandBuffer> cb1 = [c->dev newCommandBuffer];
   [cb1 beginCommandBufferWithAllocator:c->alloc[0]];
   if (prod == DP_PROD_RENDER) {
      id<MTL4RenderCommandEncoder> x = dp_pass(c, cb1, c->t2_prod, MTLLoadActionDontCare, 0, c->tab);
      [x setRenderPipelineState:c->r_store];
      [x drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [x updateFence:c->fence afterEncoderStages:render];
      [x endEncoding];
   } else {
      id<MTL4ComputeCommandEncoder> x = [cb1 computeCommandEncoder];
      [x setArgumentTable:c->tab];
      if (prod == DP_PROD_COMPUTE_TEX) {
         [x setComputePipelineState:c->c_prod_tex];
         [x dispatchThreads:MTLSizeMake(c->w, c->w, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      } else {
         [x setComputePipelineState:c->c_prod_buf];
         [x dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [x updateFence:c->fence afterEncoderStages:compute];
      [x endEncoding];
   }
   dp_commit(c, cb1, fb_done, errors);

   /* Command buffer 2: its first encoder is the consumer and begins with
    * the drain */
   id<MTL4CommandBuffer> cb2 = [c->dev newCommandBuffer];
   [cb2 beginCommandBufferWithAllocator:c->alloc[1]];
   if (cons == DP_CONS_LOAD_DRAW || cons == DP_CONS_CLEAR_DRAW || cons == DP_CONS_CLEAR_ONLY) {
      id<MTL4RenderCommandEncoder> f =
         dp_pass(c, cb2, t2 ? c->t2_att : c->t_att,
                 cons == DP_CONS_LOAD_DRAW ? MTLLoadActionLoad : MTLLoadActionClear,
                 c->token + (cons == DP_CONS_CLEAR_DRAW ? 7u : 5u), c->tab_c);
      if (drain)
         [f barrierAfterQueueStages:c->stages beforeStages:c->stages visibilityOptions:vis];
      if (cons != DP_CONS_CLEAR_ONLY) {
         [f setRenderPipelineState:c->r_add1];
         [f drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      }
      [f endEncoding];
      /* The checker waits for the pass by a barrier of its own */
      id<MTL4ComputeCommandEncoder> chk = [cb2 computeCommandEncoder];
      [chk setArgumentTable:c->tab_c];
      [chk barrierAfterQueueStages:c->stages beforeStages:MTLStageDispatch visibilityOptions:vis];
      [chk setComputePipelineState:c->c_check_tex];
      [chk dispatchThreads:MTLSizeMake(c->w, c->w, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [chk endEncoding];
   } else {
      id<MTL4ComputeCommandEncoder> f = [cb2 computeCommandEncoder];
      [f setArgumentTable:c->tab_c];
      if (drain)
         [f barrierAfterQueueStages:c->stages beforeStages:c->stages visibilityOptions:vis];
      if (cons == DP_CONS_COMPUTE_BUF) {
         [f setComputePipelineState:c->c_cons_buf];
         [f dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
         [f setComputePipelineState:c->c_check_tex];
         [f dispatchThreads:MTLSizeMake(c->w, c->w, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      }
      [f endEncoding];
   }
   dp_commit(c, cb2, fb_done, errors);

   [c->q signalEvent:c->ev value:++c->ev_value];
   const dispatch_time_t limit = dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC);
   if (![c->ev waitUntilSignaledValue:c->ev_value timeoutMS:5000] ||
       dispatch_semaphore_wait(fb_done, limit) != 0 || dispatch_semaphore_wait(fb_done, limit) != 0)
      return DP_TIMEOUT; /* cb1, cb2 and the feedback state stay with the GPU */
   const bool failed = *errors != 0 || cnt[1] != c->token;
   free(errors);
   dispatch_release(fb_done);
   [cb1 release];
   [cb2 release];
   return failed ? DP_ERROR : cnt[0];
}

static uint64_t
dp_now_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

int
mtl_dep_probe_run(mtl_device *device, uint64_t stages, uint32_t width, uint32_t spin, uint32_t iters,
                  uint32_t ctrl_iters, char *why, size_t why_size)
{
   why[0] = 0;
   @autoreleasepool {
      struct dp_ctx c = {.dev = (id<MTLDevice>)device,
                         .stages = (MTLStages)stages,
                         .w = width,
                         .spin = spin,
                         .token = 0x1000};
      /* Up to 20 / (1 / 16) drained iterations per case */
      const uint32_t max_iters = iters > 320 ? iters : 320;
      if (!dp_setup(&c, max_iters, why, why_size)) {
         dp_release(&c);
         return MTL_DEP_PROBE_INCONCLUSIVE;
      }
      int result = MTL_DEP_PROBE_PASS;
      size_t len = 0;
      for (unsigned k = 0; k < DP_NUM_CASES && result == MTL_DEP_PROBE_PASS; k++) {
         const uint64_t t0 = dp_now_ns();
         /* The control: the consumer has to overtake the producer in at
          * least a sixteenth of the tries, else again with a 4 and a 16 times
          * longer producer */
         const uint32_t min_races = ctrl_iters / 16 ? ctrl_iters / 16 : 1;
         uint32_t races = 0;
         int64_t bad = 0;
         c.spin = spin;
         for (unsigned level = 0; level < 3 && bad >= 0 && races < min_races; level++) {
            c.spin = spin << (2 * level);
            races = 0;
            for (uint32_t i = 0; i < ctrl_iters && bad >= 0; i++) {
               @autoreleasepool {
                  bad = dp_iteration(&c, k, i, false);
                  races += bad > 0;
               }
            }
         }
         const bool raced = races >= min_races;
         /* As many drained iterations as the race rate asks for */
         uint32_t want = raced ? 20 * ctrl_iters / races : 0;
         want = want < iters ? iters : want > max_iters ? max_iters : want;
         uint32_t bad_iters = 0, done = 0;
         while (bad >= 0 && raced && done < want) {
            @autoreleasepool {
               bad = dp_iteration(&c, k, done++, true);
               bad_iters += bad > 0;
            }
         }
         const double ms = (dp_now_ns() - t0) / 1e6;
         if (len < why_size)
            len += snprintf(why + len, why_size - len, "%s%s ctrl %u/%u%s bad %u/%u %.0fms", k ? "; " : "",
                            dp_cases[k].name, races, ctrl_iters,
                            c.spin == spin ? "" : c.spin == spin << 2 ? " (4x spin)" : " (16x spin)",
                            bad_iters, done, ms);
         if (bad == DP_TIMEOUT) {
            if (len < why_size)
               snprintf(why + len, why_size - len, " TIMEOUT");
            return MTL_DEP_PROBE_TIMEOUT; /* nothing is released */
         }
         if (bad == DP_ERROR) {
            if (len < why_size)
               len += snprintf(why + len, why_size - len, " GPU ERROR");
            result = MTL_DEP_PROBE_INCONCLUSIVE;
         } else if (!raced) {
            if (len < why_size)
               len += snprintf(why + len, why_size - len, " NO RACE");
            result = MTL_DEP_PROBE_INCONCLUSIVE;
         } else if (bad_iters) {
            result = MTL_DEP_PROBE_FAIL;
         }
      }
      dp_release(&c);
      return result;
   }
}
