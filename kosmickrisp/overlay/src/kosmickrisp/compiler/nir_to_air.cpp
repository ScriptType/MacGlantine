/*
 * Copyright 2026 MacGlantine contributors
 * SPDX-License-Identifier: MIT
 *
 * NIR -> AIR (Apple's LLVM IR dialect) for compute shaders, written as LLVM
 * 15 bitcode with typed pointers and packed into a single-function metallib
 * that newLibraryWithData loads without the MSL frontend.
 *
 * The emitted IR mirrors what Apple's frontend makes of nir_to_msl's MSL for
 * the same shader (compiled with fast math, fast fp32 functions and
 * preserveInvariance): the same AIR intrinsics, the same fast-math flags per
 * "#pragma METAL fp math_mode" region, the same function attributes, so that
 * both paths compute bit-identical results. Anything not covered makes
 * nir_to_air return false with a reason; the caller then uses MSL.
 */

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/IR/CFG.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar.h>
#include <llvm/Transforms/Scalar/GVN.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/FunctionComparator.h>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "nir_to_air.h"

#include "nir.h"

/* nir_to_msl.h is C only: its values used here */
#define MSL_MAX_SAMPLERS 4096
enum { MSL_ACCESS_SAMPLE = 0, MSL_ACCESS_READ, MSL_ACCESS_WRITE, MSL_ACCESS_READ_WRITE };

#include "util/bitset.h"

#include <CommonCrypto/CommonDigest.h>


using namespace llvm;

/* Fast math shaders (options->fast_math): the function passes of
 * the -O2 Apple's frontend runs on MSL before the backend (metal-opt
 * -print-pipeline-passes), the subset that decides the result under
 * reassoc/contract. Without it the backend alone reaches a different shape:
 * on OoT heavy the AIR path lost R's GPU gain (10.99 vs 10.63 ms GPU busy
 * with graphics on MSL), and an ill-conditioned MKW shader differed from
 * its MSL; with this subset (Apple's passes on our IR) it is bit-exact.
 * The loop passes are the deciding part. Exact shaders keep their IR (they
 * are bit-exact with MSL without it). */
static void
preoptimize(Module &M)
{
   /* Each pass registers itself and the analyses it requires; no global
    * initialize*() calls, which would keep every pass of the libraries
    * alive past -dead_strip */
   /* MESA_KK_AIR_PREOPT_SKIP=<mask> (experiment: what each pass costs and
    * buys): bit n leaves out the n-th pass of the list below (bit 0 = SROA). */
   static const unsigned long skip = [] {
      const char *text = getenv("MESA_KK_AIR_PREOPT_SKIP");
      return text ? strtoul(text, nullptr, 0) : 0UL;
   }();
   legacy::FunctionPassManager fpm(&M);
   unsigned n = 0;
   const auto add = [&](Pass *pass) {
      if (skip >> n++ & 1)
         delete pass;
      else
         fpm.add(pass);
   };
   add(createSROAPass());                 /* 0 */
   add(createEarlyCSEPass(true));         /* 1 */
   add(createInstructionCombiningPass()); /* 2 */
   add(createCFGSimplificationPass());    /* 3 */
   add(createLICMPass());                 /* 4 */
   add(createLoopRotatePass());           /* 5 */
   add(createIndVarSimplifyPass());       /* 6 */
   add(createSimpleLoopUnrollPass(2));    /* 7 */
   add(createInstructionCombiningPass()); /* 8 */
   add(createReassociatePass());          /* 9 */
   add(createGVNPass());                  /* 10 */
   add(createSCCPPass());                 /* 11 */
   add(createInstructionCombiningPass()); /* 12 */
   add(createCFGSimplificationPass());    /* 13 */
   fpm.doInitialization();
   for (Function &F : M) {
      if (!F.isDeclaration())
         fpm.run(F);
   }
   fpm.doFinalization();
}

extern "C" {
struct hash_table *msl_infer_types(nir_shader *shader);
bool msl_types_src_is_float(struct hash_table *types, nir_src *src);
unsigned msl_mesh_prim_verts(const nir_shader *shader);
const char *msl_mesh_topology(const nir_shader *shader);
bool msl_mesh_default_point_size(const nir_shader *shader);
void _mesa_hash_table_destroy(struct hash_table *ht, void (*delete_function)(struct hash_entry *entry));
}

namespace {

enum fp_mode { FP_DEFAULT, FP_RELAXED, FP_SAFE };

/* Declaration attribute sets, as Apple's frontend gives the intrinsics */
enum decl_kind {
   D_PURE,         /* nounwind readnone willreturn */
   D_LOAD_COH,     /* argmemonly nofree nosync nounwind readonly willreturn */
   D_LOAD_COH_VOL, /* nofree nounwind willreturn */
   D_STORE_COH,    /* argmemonly nofree nosync nounwind willreturn */
   D_ATOMIC,       /* nounwind willreturn */
   D_CONVERGENT,   /* convergent nounwind willreturn */
   D_TEX_SAMPLE,   /* argmemonly convergent nounwind readonly willreturn */
   D_TEX_READ,     /* argmemonly nounwind readonly willreturn */
   D_TEX_WRITE,    /* argmemonly nounwind willreturn */
   D_READ_SAMPLER, /* inaccessiblememonly nounwind readonly willreturn */
};

struct tex_info {
   enum glsl_sampler_dim dim;
   bool array;
   bool depth;
   bool coherent;
   /* 0 sample, 1 read, 2 write, 3 read_write (the access argument) */
   unsigned access;
   nir_alu_type type; /* nir_type_float32, _uint32, _int32 */
};

struct loop_info {
   nir_loop *loop;
   unsigned first, last; /* block index range */
   BasicBlock *latch = nullptr;
   PHINode *counter = nullptr;
   /* (nir header phi, component) -> latch phi */
   std::map<std::pair<nir_phi_instr *, unsigned>, PHINode *> latch_phis;
};

struct bail {
   const char *reason;
   std::string detail;
};

class air_emitter {
public:
   air_emitter(nir_shader *s, const nir_to_air_options *o)
       : nir(s), opts(*o), B(C)
   {
      /* LLVM 15 defaults to opaque pointers; AIR textures and samplers are
       * identified by pointee type, so typed pointers are a must */
      C.setOpaquePointers(false);
   }

   bool run(nir_to_air_result *res);

private:
   void emit_stub(nir_to_air_result *res, bool v29, uint8_t type, uint8_t layer);
   nir_shader *nir;
   nir_to_air_options opts;
   LLVMContext C;
   std::unique_ptr<Module> M;
   IRBuilder<> B;
   Function *F = nullptr;
   nir_function_impl *impl = nullptr;

   Type *i1, *i8, *i16, *i32, *i64, *f16, *f32, *voidt;
   StructType *buffer_t, *stab_t, *msampler_t, *sampler_t;

   Value *buf0 = nullptr, *stab = nullptr;
   Value *root_int = nullptr;  /* (ulong)&buf0.contents[0] */
   Value *root_null = nullptr; /* !&buf0.contents[0] */
   Value *sysvals[SYSTEM_VALUE_MAX] = {};
   GlobalVariable *shared = nullptr, *cdata = nullptr;
   AllocaInst *scratch = nullptr;
   BasicBlock *entry = nullptr;
   /* KK_WORKAROUND_2's loop exit (ret void), shared */
   BasicBlock *wa2_exit = nullptr;

   std::vector<SmallVector<Value *, 4>> defs;
   std::vector<BasicBlock *> bb_start, bb_end;
   DenseMap<std::pair<Value *, Type *>, Value *> casts;
   std::map<nir_def *, tex_info> texinfo;
   std::vector<std::pair<nir_phi_instr *, SmallVector<PHINode *, 4>>> phis;
   std::vector<loop_info> loops;
   std::map<unsigned, unsigned> loop_of_header; /* header block index -> loops[] */
   bool any_safe = false, any_relaxed = false;
   /* nir_to_msl's type inference: decides which constant uses it writes as
    * float literals (NaN payloads become NAN) */
   struct hash_table *msl_types = nullptr;

   bool wa(unsigned n) const
   {
      return !(opts.disabled_workarounds & (1ull << n));
   }

   [[noreturn]] void fail(const char *reason, const std::string &detail = "")
   {
      throw bail{reason, detail};
   }

   Type *int_t(unsigned bits) { return IntegerType::get(C, bits); }
   Type *flt_t(unsigned bits)
   {
      if (bits == 16)
         return f16;
      if (bits == 32)
         return f32;
      fail("float bit size", std::to_string(bits));
   }

   FastMathFlags fmf(fp_mode m)
   {
      FastMathFlags f;
      if (m == FP_SAFE)
         return f;
      if (opts.fast_math) {
         /* MTLMathModeRelaxed without preserveInvariance: the same in
          * relaxed scopes and outside any */
         f.setAllowReassoc();
         f.setNoSignedZeros();
         f.setAllowReciprocal();
         f.setAllowContract(true);
         f.setApproxFunc();
         return f;
      }
      if (m == FP_DEFAULT) {
         f.setNoNaNs();
         f.setNoInfs();
      }
      f.setNoSignedZeros();
      f.setAllowReciprocal();
      f.setApproxFunc();
      return f;
   }
   /* Calls of AIR math functions carry these in every region (fast_math:
    * the relaxed set) */
   FastMathFlags call_fmf() { return fmf(FP_DEFAULT); }

   Value *with_fmf(Value *v, FastMathFlags f)
   {
      if (auto *I = dyn_cast<Instruction>(v)) {
         if (isa<FPMathOperator>(I) && f.any())
            I->setFastMathFlags(f);
      }
      return v;
   }

   Function *decl(const std::string &name, Type *ret, ArrayRef<Type *> args,
                  decl_kind kind);
   Value *call(const std::string &name, Type *ret, ArrayRef<Value *> args,
               decl_kind kind, FastMathFlags f = FastMathFlags());

   Value *as(Value *v, Type *t);
   Value *canon_const_float(Value *v, Type *t);

   Value *src(nir_src *s, unsigned comp, Type *t = nullptr);
   Value *alu_src(nir_alu_instr *alu, unsigned i, unsigned comp, Type *t);
   Value *vec(nir_src *s, unsigned n, Type *elem, unsigned first = 0);
   void set_def(nir_def *d, ArrayRef<Value *> comps);

   fp_mode alu_mode(nir_alu_instr *alu);

   void scan();
   void build_function();
   void emit_cf_list(struct exec_list *list);
   void emit_block(nir_block *block);
   void emit_terminator(nir_block *block);
   BasicBlock *edge_target(nir_block *from, nir_block *to);
   void fill_phis();

   void emit_alu(nir_alu_instr *alu);
   Value *emit_alu_comp(nir_alu_instr *alu, unsigned c, fp_mode m);
   void emit_intrinsic(nir_intrinsic_instr *in);
   void emit_tex(nir_tex_instr *tex);
   void emit_load_const(nir_load_const_instr *lc);

   Value *gptr(Value *addr, Type *elem, unsigned as);
   Value *global_load(Value *addr, Type *t, unsigned access);
   void global_store(Value *addr, Value *v, unsigned access);
   int qualifier(unsigned access); /* 0 device, 1 coherent, 2 volatile, 3 volatile coherent */
   void emit_atomic(nir_intrinsic_instr *in, bool shared);
   void emit_barrier(nir_intrinsic_instr *in);
   void emit_subgroup(nir_intrinsic_instr *in);
   void emit_image(nir_intrinsic_instr *in);
   Function *hmma_hw_fn(unsigned k);
   Function *hmma_fns[2] = {};
   Value *hmma_shuffle(Value *x, Value *lane, nir_intrinsic_op op);
   /* Per lane value (of F, the one function emitted from NIR): perm, inv,
    * b_src, b_shift, once per shader */
   std::map<Value *, std::array<Value *, 4>> hmma_lane_idx;
   Value *hmma_core(IRBuilder<> &H, ArrayRef<Value *> a, ArrayRef<Value *> b, Value *c);
   Function *hmma_core_fn(unsigned steps);
   Function *hmma_core_fns[2] = {};
   Function *hmma_core2_fn(unsigned steps);
   Function *hmma_core2_fns[2] = {};

   const tex_info &tinfo(nir_src *handle);
   StructType *tex_struct(const tex_info &ti);
   std::string tex_suffix(const tex_info &ti);
   Type *tex_elem(const tex_info &ti);
   unsigned tex_coord_comps(enum glsl_sampler_dim dim);
   Value *read_sampler();
   Value *mem_flags(nir_variable_mode modes);

   void finish_metadata();
   std::vector<std::pair<unsigned, const char *>> sysval_args;
   /* sysval_table entries the shader declares, in argument order: kernels
    * the table's (stage 1), mesh and object shaders gl_system_value order
    * like nir_to_msl */
   std::vector<unsigned> cs_sv;
   void order_cs_sysvals();

   /* --- vertex and fragment shaders --- */
   bool gfx = false;
   /* The system values nir_to_msl declares (its msl_gather_info view) */
   BITSET_DECLARE(gfx_sv, SYSTEM_VALUE_MAX) = {};
   struct nir_to_air_io_slot io_in[NUM_TOTAL_VARYING_SLOTS] = {};
   struct nir_to_air_io_slot io_out[NUM_TOTAL_VARYING_SLOTS] = {};
   /* A member of nir_to_msl's VertexOut / FragmentIn / FragmentOut: an
    * output (alloca'd, returned) or an input argument */
   struct io_member {
      std::string name, tyname;
      Type *ty = nullptr, *elem = nullptr;
      unsigned comps = 1;
      /* Metadata between the argument index and air.arg_type_name */
      SmallVector<Metadata *, 6> md;
      enum { PLAIN, INTERPOLANT, VERTEX_VALUE } form = PLAIN;
      AllocaInst *slot = nullptr;
      Value *arg = nullptr;
   };
   std::vector<io_member> outs, ins;
   /* location * 4 + component (0 unless scalarized) -> outs / ins index;
    * fbin: FRAG_RESULT_DATAn read by the shader (framebuffer fetch) */
   std::map<unsigned, unsigned> out_of, in_of, fbin_of;
   int clip_out = -1;
   bool uses_per_draw = false;
   Value *per_draw = nullptr;
   BasicBlock *ret_bb = nullptr, *zero_bb = nullptr;
   Type *ret_t = nullptr;
   StructType *interp_t = nullptr, *vvalue_t = nullptr;

   void scan_gfx();
   void gather_gfx_io();
   void build_gfx_function();
   void finish_gfx_metadata(SmallVectorImpl<Metadata *> &argmd, unsigned buf_first);
   BasicBlock *exit_block();
   Type *io_elem(uint32_t alu_type, std::string &tyname);
   void store_member(io_member &m, int comp, Value *v);
   Value *load_member(io_member &m);
   void emit_io(nir_intrinsic_instr *in);
   void emit_discard(nir_intrinsic_instr *in);

   /* --- mesh and object (task) shaders --- */
   bool mesh = false, task = false;
   struct nir_to_air_mesh_info minfo = {};
   std::map<const void *, nir_to_air_mesh_store> mstore;
   /* A member of nir_to_msl's mesh VertexOut / PrimitiveOut */
   struct mesh_member {
      std::string name, tyname;
      Type *ty = nullptr, *elem = nullptr;
      unsigned comps = 1, loc = 0;
      enum { POSITION, POINT_SIZE, VERTEX_DATA, PRIM_DATA, CULLED, PRIM_ID, VIEWPORT, LAYER } kind;
      unsigned data_index = 0;
      GlobalVariable *staged = nullptr; /* [max x ty] in threadgroup memory */
   };
   std::vector<mesh_member> vmem, pmem;
   std::map<unsigned, unsigned> vmem_of, pmem_of; /* location -> index */
   /* Fused groups: a local per member (vertex / primitive groups), the
    * indices of a primitive group (msl_mesh_prim_verts of the three) */
   std::vector<std::vector<AllocaInst *>> vlocal, plocal;
   std::vector<AllocaInst *> ilocal;
   GlobalVariable *mesh_idx = nullptr, *mesh_count = nullptr;
   Value *mesh_out = nullptr, *payload = nullptr, *mesh_grid = nullptr;
   nir_src *mesh_clip_z = nullptr;
   StructType *mesh_t = nullptr, *grid_t = nullptr;

   void scan_mesh();
   void build_mesh_storage();
   void mesh_set_vertex(Value *idx, const std::vector<Value *> &vals);
   void mesh_set_primitive(Value *idx, const std::vector<Value *> &vals);
   void mesh_group_end(const nir_to_air_mesh_store &st, nir_intrinsic_instr *in);
   void emit_mesh(nir_intrinsic_instr *in);
   void emit_mesh_epilogue(nir_intrinsic_instr *in);

   /* --- outlining (nir_to_air_options::outline) --- */
   /* Consecutive control flow nodes of one list (ifs and loops with the
    * blocks between them) */
   struct ol_span {
      nir_cf_node *first, *last;
   };
   /* Identical spans (same canonical form), two or more each */
   std::vector<std::vector<ol_span>> ol_groups;
   void outline_scan();
   void outline_apply();
   Function *outline_extract(const ol_span &r, CallInst **call);
};

static const struct {
   gl_system_value sv;
   const char *attr, *type, *name;
   bool vec3;
} sysval_table[] = {
   {SYSTEM_VALUE_SUBGROUP_SIZE, "air.threads_per_simdgroup", "uint", "gl_SubGroupSize", false},
   {SYSTEM_VALUE_SUBGROUP_INVOCATION, "air.thread_index_in_simdgroup", "uint", "gl_SubGroupInvocation", false},
   {SYSTEM_VALUE_NUM_SUBGROUPS, "air.simdgroups_per_threadgroup", "uint", "gl_NumSubGroups", false},
   {SYSTEM_VALUE_SUBGROUP_ID, "air.simdgroup_index_in_threadgroup", "uint", "gl_SubGroupID", false},
   {SYSTEM_VALUE_WORKGROUP_ID, "air.threadgroup_position_in_grid", "uint3", "gl_WorkGroupID", true},
   {SYSTEM_VALUE_LOCAL_INVOCATION_ID, "air.thread_position_in_threadgroup", "uint3", "gl_LocalInvocationID", true},
   {SYSTEM_VALUE_GLOBAL_INVOCATION_ID, "air.thread_position_in_grid", "uint3", "gl_GlobalInvocationID", true},
   {SYSTEM_VALUE_NUM_WORKGROUPS, "air.threadgroups_per_grid", "uint3", "gl_NumWorkGroups", true},
   {SYSTEM_VALUE_LOCAL_INVOCATION_INDEX, "air.thread_index_in_threadgroup", "uint", "gl_LocalInvocationIndex", false},
};

void
air_emitter::order_cs_sysvals()
{
   cs_sv.clear();
   if (mesh || task) {
      for (unsigned v = 0; v < SYSTEM_VALUE_MAX; v++)
         for (unsigned e = 0; e < ARRAY_SIZE(sysval_table); e++)
            if (sysval_table[e].sv == (gl_system_value)v &&
                BITSET_TEST(nir->info.system_values_read, v))
               cs_sv.push_back(e);
   } else {
      for (unsigned e = 0; e < ARRAY_SIZE(sysval_table); e++)
         if (BITSET_TEST(nir->info.system_values_read, sysval_table[e].sv))
            cs_sv.push_back(e);
   }
}

/* nir_to_msl's system value arguments of vertex and fragment shaders
 * (sysval_table there), in its declaration order: gl_system_value order */
static const struct {
   gl_system_value sv;
   const char *attr, *type, *name;
   const char *q0, *q1; /* qualifiers after the attribute */
} gfx_sysval_table[] = {
   {SYSTEM_VALUE_SUBGROUP_SIZE, "air.threads_per_simdgroup", "uint", "gl_SubGroupSize", nullptr, nullptr},
   {SYSTEM_VALUE_SUBGROUP_INVOCATION, "air.thread_index_in_simdgroup", "uint", "gl_SubGroupInvocation", nullptr, nullptr},
   {SYSTEM_VALUE_VERTEX_ID, "air.vertex_id", "uint", "gl_VertexID", nullptr, nullptr},
   {SYSTEM_VALUE_INSTANCE_ID, "air.instance_id", "uint", "gl_InstanceID", nullptr, nullptr},
   {SYSTEM_VALUE_BASE_INSTANCE, "air.base_instance", "uint", "gl_BaseInstance", nullptr, nullptr},
   {SYSTEM_VALUE_FRAG_COORD, "air.position", "float4", "gl_FragCoord", "air.center", "air.no_perspective"},
   {SYSTEM_VALUE_POINT_COORD, "air.point_coord", "float2", "gl_PointCoord", nullptr, nullptr},
   {SYSTEM_VALUE_FRONT_FACE, "air.front_facing", "bool", "gl_FrontFacing", nullptr, nullptr},
   {SYSTEM_VALUE_LAYER_ID, "air.render_target_array_index", "uint", "gl_Layer", nullptr, nullptr},
   {SYSTEM_VALUE_SAMPLE_ID, "air.sample_id", "uint", "gl_SampleID", nullptr, nullptr},
   {SYSTEM_VALUE_SAMPLE_MASK_IN, "air.sample_mask_in", "uint", "gl_SampleMask", nullptr, nullptr},
   {SYSTEM_VALUE_PRIMITIVE_ID, "air.primitive_id", "uint", "gl_PrimitiveID", nullptr, nullptr},
   {SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD, "air.barycentric_coord", "float3", "gl_BaryCoord", "air.center", "air.perspective"},
   {SYSTEM_VALUE_AMPLIFICATION_ID_KK, "air.amplification_id", "uint", "mtl_AmplificationID", nullptr, nullptr},
   {SYSTEM_VALUE_FIRST_VERTEX, "air.base_vertex", "uint", "gl_FirstVertex", nullptr, nullptr},
};

/* nir_to_msl's member names of varying slots (VARYING_SLOT_INFO), empty
 * for a slot it has no name for */
static std::string
slot_name(unsigned loc, bool *user, bool *scalarized)
{
   *user = false;
   *scalarized = false;
   switch (loc) {
   case VARYING_SLOT_POS: return "position";
   case VARYING_SLOT_PSIZ: return "point_size";
   case VARYING_SLOT_PRIMITIVE_ID: return "primitive_id";
   case VARYING_SLOT_LAYER: return "render_target_array_index";
   case VARYING_SLOT_VIEWPORT: return "viewport_array_index";
   default: break;
   }
   *user = true;
   *scalarized = true;
   switch (loc) {
   case VARYING_SLOT_CLIP_DIST0: return "clip_0";
   case VARYING_SLOT_CLIP_DIST1: return "clip_1";
   case VARYING_SLOT_CULL_DIST0: return "cull_0";
   case VARYING_SLOT_CULL_DIST1: return "cull_1";
   case VARYING_SLOT_CULL_PRIMITIVE: return "cull_primitive_0";
   case VARYING_SLOT_CULL_PRIMITIVE + 1: return "cull_primitive_1";
   default: break;
   }
   *scalarized = false;
   if (loc >= VARYING_SLOT_VAR0 && loc <= VARYING_SLOT_VAR31) {
      char n[16];
      snprintf(n, sizeof(n), "vary_%02u", loc - VARYING_SLOT_VAR0);
      return n;
   }
   *user = false;
   return "";
}

Function *
air_emitter::decl(const std::string &name, Type *ret, ArrayRef<Type *> args,
                  decl_kind kind)
{
   FunctionType *ft = FunctionType::get(ret, args, false);
   if (Function *f = M->getFunction(name)) {
      if (f->getFunctionType() != ft)
         fail("intrinsic signature clash", name);
      return f;
   }
   Function *f = Function::Create(ft, GlobalValue::ExternalLinkage, name, M.get());
   f->addFnAttr(Attribute::NoUnwind);
   switch (kind) {
   case D_PURE:
      f->addFnAttr(Attribute::ReadNone);
      f->addFnAttr(Attribute::WillReturn);
      break;
   case D_LOAD_COH:
      f->addFnAttr(Attribute::ArgMemOnly);
      f->addFnAttr(Attribute::NoFree);
      f->addFnAttr(Attribute::NoSync);
      f->addFnAttr(Attribute::ReadOnly);
      f->addFnAttr(Attribute::WillReturn);
      f->addParamAttr(0, Attribute::NoCapture);
      f->addParamAttr(0, Attribute::NoUndef);
      f->addParamAttr(0, Attribute::ReadOnly);
      break;
   case D_LOAD_COH_VOL:
      f->addFnAttr(Attribute::NoFree);
      f->addFnAttr(Attribute::WillReturn);
      f->addParamAttr(0, Attribute::NoUndef);
      break;
   case D_STORE_COH:
      f->addFnAttr(Attribute::ArgMemOnly);
      f->addFnAttr(Attribute::NoFree);
      f->addFnAttr(Attribute::NoSync);
      f->addFnAttr(Attribute::WillReturn);
      f->addParamAttr(1, Attribute::NoCapture);
      f->addParamAttr(1, Attribute::NoUndef);
      f->addParamAttr(1, Attribute::WriteOnly);
      break;
   case D_ATOMIC:
      f->addFnAttr(Attribute::WillReturn);
      for (unsigned i = 0; i < args.size(); i++) {
         if (args[i]->isPointerTy())
            f->addParamAttr(i, Attribute::NoCapture);
      }
      break;
   case D_CONVERGENT:
      f->addFnAttr(Attribute::Convergent);
      f->addFnAttr(Attribute::WillReturn);
      break;
   case D_TEX_SAMPLE:
   case D_TEX_READ:
      f->addFnAttr(Attribute::ArgMemOnly);
      if (kind == D_TEX_SAMPLE)
         f->addFnAttr(Attribute::Convergent);
      f->addFnAttr(Attribute::ReadOnly);
      f->addFnAttr(Attribute::WillReturn);
      f->addParamAttr(0, Attribute::NoCapture);
      f->addParamAttr(0, Attribute::ReadOnly);
      if (kind == D_TEX_SAMPLE && args.size() > 1 && args[1]->isPointerTy()) {
         f->addParamAttr(1, Attribute::NoCapture);
         f->addParamAttr(1, Attribute::ReadOnly);
      }
      break;
   case D_TEX_WRITE:
      f->addFnAttr(Attribute::ArgMemOnly);
      f->addFnAttr(Attribute::WillReturn);
      f->addParamAttr(0, Attribute::NoCapture);
      break;
   case D_READ_SAMPLER:
      f->addFnAttr(Attribute::InaccessibleMemOnly);
      f->addFnAttr(Attribute::ReadOnly);
      f->addFnAttr(Attribute::WillReturn);
      break;
   }
   return f;
}

Value *
air_emitter::call(const std::string &name, Type *ret, ArrayRef<Value *> args,
                  decl_kind kind, FastMathFlags f)
{
   SmallVector<Type *, 12> types;
   for (Value *a : args)
      types.push_back(a->getType());
   Function *fn = decl(name, ret, types, kind);
   CallInst *ci = B.CreateCall(fn, args);
   if (f.any() && isa<FPMathOperator>(ci))
      ci->setFastMathFlags(f);
   return ci;
}

/* MSL prints float constants: NaNs become NAN (the canonical quiet NaN) */
Value *
air_emitter::canon_const_float(Value *v, Type *t)
{
   auto *ci = dyn_cast<ConstantInt>(v);
   if (!ci)
      return nullptr;
   uint64_t bits = ci->getZExtValue();
   if (t == f32) {
      if ((bits & 0x7fffffffu) > 0x7f800000u)
         bits = 0x7fc00000u;
      return ConstantExpr::getBitCast(ConstantInt::get(i32, bits), f32);
   }
   if (t == f16) {
      if ((bits & 0x7fffu) > 0x7c00u)
         bits = 0x7e00u;
      return ConstantExpr::getBitCast(ConstantInt::get(i16, bits), f16);
   }
   return nullptr;
}

/* Bit-reinterprets v as t. The cast is placed right after v's definition
 * (which dominates every use) and shared by all uses. */
Value *
air_emitter::as(Value *v, Type *t)
{
   if (!t || v->getType() == t)
      return v;
   if (v->getType()->getPrimitiveSizeInBits() != t->getPrimitiveSizeInBits() ||
       v->getType()->isPointerTy() || t->isPointerTy())
      fail("type mismatch");
   if (t->isFloatingPointTy()) {
      if (Value *c = canon_const_float(v, t))
         return c;
   }
   if (auto *c = dyn_cast<Constant>(v))
      return ConstantExpr::getBitCast(c, t);

   auto key = std::make_pair(v, t);
   auto it = casts.find(key);
   if (it != casts.end())
      return it->second;

   IRBuilder<> CB(C);
   if (auto *I = dyn_cast<Instruction>(v)) {
      if (isa<PHINode>(I))
         CB.SetInsertPoint(I->getParent(), I->getParent()->getFirstInsertionPt());
      else
         CB.SetInsertPoint(I->getParent(), std::next(I->getIterator()));
   } else {
      CB.SetInsertPoint(entry, entry->getFirstInsertionPt());
   }
   Value *r = CB.CreateBitCast(v, t);
   casts[key] = r;
   return r;
}

Value *
air_emitter::src(nir_src *s, unsigned comp, Type *t)
{
   nir_def *d = s->ssa;
   if (d->index >= defs.size() || comp >= defs[d->index].size() ||
       !defs[d->index][comp])
      fail("use before def");
   Value *v = defs[d->index][comp];
   /* A constant nir_to_msl writes as a float literal: NaNs become NAN */
   if (isa<ConstantInt>(v) && (d->bit_size == 16 || d->bit_size == 32) && msl_types &&
       msl_types_src_is_float(msl_types, s)) {
      Value *f = canon_const_float(v, d->bit_size == 16 ? f16 : f32);
      v = ConstantExpr::getBitCast(cast<Constant>(f), v->getType());
   }
   return as(v, t);
}

Value *
air_emitter::alu_src(nir_alu_instr *alu, unsigned i, unsigned comp, Type *t)
{
   return src(&alu->src[i].src, alu->src[i].swizzle[comp], t);
}

Value *
air_emitter::vec(nir_src *s, unsigned n, Type *elem, unsigned first)
{
   if (n == 1)
      return src(s, first, elem);
   Value *v = UndefValue::get(FixedVectorType::get(elem, n));
   for (unsigned i = 0; i < n; i++)
      v = B.CreateInsertElement(v, src(s, first + i, elem), (uint64_t)i);
   return v;
}

void
air_emitter::set_def(nir_def *d, ArrayRef<Value *> comps)
{
   if (comps.size() != d->num_components)
      fail("component count");
   defs[d->index].assign(comps.begin(), comps.end());
}

/* nir_to_msl's alu_fp_math_mode_pragma */
fp_mode
air_emitter::alu_mode(nir_alu_instr *alu)
{
   unsigned ctrl = alu->fp_math_ctrl;
   if (alu->op == nir_op_bcsel) {
      for (unsigned i = 0; i < 3; i++) {
         nir_instr *p = nir_def_instr(alu->src[i].src.ssa);
         if (p->type == nir_instr_type_alu)
            ctrl |= nir_instr_as_alu(p)->fp_math_ctrl;
      }
   }
   if (wa(14)) {
      bool min_max_sz = (alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
                        (ctrl & nir_fp_preserve_signed_zero);
      if (min_max_sz || nir_alu_instr_is_comparison(alu))
         return FP_SAFE;
   }
   if (ctrl & (nir_fp_no_contract | nir_fp_no_reassoc))
      return FP_SAFE;
   if (ctrl & (nir_fp_preserve_inf | nir_fp_preserve_nan |
               nir_fp_preserve_signed_zero))
      return FP_RELAXED;
   return FP_DEFAULT;
}

/* nir_to_msl's alu_src_is_nonzero_const: a constant operand with no +0 or
 * -0 in the components the op reads */
static bool
src_is_nonzero_const(const nir_alu_instr *alu, unsigned srcn)
{
   if (!nir_src_is_const(alu->src[srcn].src))
      return false;
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      if (nir_src_comp_as_float(alu->src[srcn].src, alu->src[srcn].swizzle[c]) == 0.0)
         return false;
   }
   return true;
}

/* Whether the statement nir_to_msl prints for alu, inside a "#pragma METAL
 * fp math_mode" block, changes the function's fp attributes in Apple's
 * frontend: floating-point binary operators and comparisons, conversions
 * to or from floats, ?:, logical ! (not integer operators, calls, unary
 * minus, as_type or vector constructors; checked with the frontend) */
static bool
msl_region_sets_fn_attrs(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_bcsel:
   case nir_op_isign:
   case nir_op_b2f32:
   case nir_op_b2f16:
   case nir_op_i2f16:
   case nir_op_u2f16:
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f32:
      return true;
   case nir_op_fneu:
      /* x != x: isnan(x) */
      return !nir_alu_srcs_equal(alu, alu, 0, 1);
   case nir_op_inot:
      return alu->src[0].src.ssa->bit_size == 1;
   case nir_op_fmin:
   case nir_op_fmax:
      /* the signed-zero select's compare; a call alone does not */
      return nir_alu_instr_is_signed_zero_preserve(alu) && !src_is_nonzero_const(alu, 0) &&
             !src_is_nonzero_const(alu, 1);
   case nir_op_flrp:
      return nir_alu_instr_is_signed_zero_preserve(alu) ||
             nir_alu_instr_is_inf_preserve(alu) || nir_alu_instr_is_nan_preserve(alu);
   case nir_op_ffract:
      return nir_alu_instr_is_inf_preserve(alu) || nir_alu_instr_is_nan_preserve(alu);
   default:
      return false;
   }
}

/* Allow-list pass: fails before any IR is built, and gathers what the
 * function attributes depend on */
void
air_emitter::scan()
{
   gfx = nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT;
   mesh = nir->info.stage == MESA_SHADER_MESH;
   task = nir->info.stage == MESA_SHADER_TASK;
   if (nir->info.stage != MESA_SHADER_COMPUTE && !gfx && !mesh && !task)
      fail("stage", mesa_shader_stage_name(nir->info.stage));
   if (!gfx && nir->info.workgroup_size_variable)
      fail("variable workgroup size");
   /* KK_WORKAROUND_19 adds a threadgroup argument nir_to_msl declares */
   if (wa(19))
      fail("workaround 19");

   if (gfx) {
      scan_gfx();
   } else {
      if (mesh || task)
         scan_mesh();
      unsigned i;
      BITSET_FOREACH_SET(i, nir->info.system_values_read, SYSTEM_VALUE_MAX) {
         bool ok = false;
         for (auto &e : sysval_table)
            ok |= e.sv == (gl_system_value)i;
         if (!ok)
            fail("system value", gl_system_value_name((gl_system_value)i));
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            fp_mode m = alu_mode(alu);
            if (msl_region_sets_fn_attrs(alu)) {
               any_safe |= m == FP_SAFE;
               any_relaxed |= m == FP_RELAXED;
            }
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_hmma_f16_kk &&
                !nir_intrinsic_flags(in))
               fail("hmma software form");
            if (opts.no_hmma &&
                (in->intrinsic == nir_intrinsic_hmma_f16_kk ||
                 in->intrinsic == nir_intrinsic_zz_hmma_a_kk ||
                 in->intrinsic == nir_intrinsic_zz_hmma_b_kk ||
                 in->intrinsic == nir_intrinsic_zz_hmma_d_kk ||
                 in->intrinsic == nir_intrinsic_zz_hmma_core_kk ||
                 in->intrinsic == nir_intrinsic_zz_hmma_core2_kk))
               fail("hmma off by self-test");
            if (in->intrinsic == nir_intrinsic_load_per_draw_ptr_kk)
               uses_per_draw = true;
            break;
         }
         case nir_instr_type_jump: {
            nir_jump_instr *j = nir_instr_as_jump(instr);
            if (j->type == nir_jump_break && nir->info.maximally_reconverges &&
                wa(9))
               fail("maximally reconvergent break");
            if (j->type != nir_jump_break && j->type != nir_jump_continue)
               fail("jump");
            break;
         }
         case nir_instr_type_deref:
         case nir_instr_type_call:
         case nir_instr_type_cmat_call:
            fail("instruction type");
         default:
            break;
         }
      }
   }
}


Type *
air_emitter::io_elem(uint32_t type, std::string &tyname)
{
   switch (type) {
   case nir_type_float32: tyname = "float"; return f32;
   case nir_type_float16: tyname = "half"; return f16;
   case nir_type_uint32: tyname = "uint"; return i32;
   case nir_type_int32: tyname = "int"; return i32;
   case nir_type_uint16: tyname = "ushort"; return i16;
   case nir_type_int16: tyname = "short"; return i16;
   case nir_type_uint8: tyname = "uchar"; return i8;
   case nir_type_int8: tyname = "char"; return i8;
   default: fail("io type", std::to_string(type));
   }
}

/* The stage interface nir_to_msl declares (msl_iomap.c, msl_gather_info),
 * and the system values: msl_gather_info's and modify_nir_info's view */
void
air_emitter::scan_gfx()
{
   const bool fs = nir->info.stage == MESA_SHADER_FRAGMENT;
   BITSET_COPY(gfx_sv, nir->info.system_values_read);
   if (fs) {
      BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
      if (BITSET_TEST(gfx_sv, SYSTEM_VALUE_SAMPLE_POS)) {
         BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_SAMPLE_POS);
         BITSET_SET(gfx_sv, SYSTEM_VALUE_SAMPLE_ID);
      }
      BITSET_CLEAR(gfx_sv, SYSTEM_VALUE_HELPER_INVOCATION);
      if (BITSET_TEST(gfx_sv, SYSTEM_VALUE_SAMPLE_MASK_IN))
         BITSET_SET(gfx_sv, SYSTEM_VALUE_SAMPLE_ID);
   }
   unsigned i;
   BITSET_FOREACH_SET(i, gfx_sv, SYSTEM_VALUE_MAX) {
      bool ok = false;
      for (auto &e : gfx_sysval_table)
         ok |= e.sv == (gl_system_value)i;
      if (!ok)
         fail("system value", gl_system_value_name((gl_system_value)i));
   }

   interp_t = StructType::create(C, "struct._interpolant_t");
   vvalue_t = StructType::create(C, "struct._vertex_value_t");

   msl_gather_io_slots(nir, io_in, io_out);
   auto S = [&](const std::string &x) -> Metadata * { return MDString::get(C, x); };
   auto N = [&](int v) -> Metadata * { return ConstantAsMetadata::get(ConstantInt::get(i32, v)); };
   auto make = [&](io_member &m, const std::string &name, uint32_t type, unsigned comps) {
      if (comps == 0 || comps > 4)
         fail("io components", name);
      m.name = name;
      m.elem = io_elem(type, m.tyname);
      m.comps = comps;
      m.ty = comps == 1 ? m.elem : (Type *)FixedVectorType::get(m.elem, comps);
      if (comps > 1)
         m.tyname += std::to_string(comps);
   };

   if (!fs) {
      /* Vertex fetch is in the shader: inputs_read is ignored, as by
       * modify_nir_info */
      nir_variable *pos = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
      const bool invariant = pos && pos->data.invariant;
      u_foreach_bit64(loc, nir->info.outputs_written) {
         bool user, sc;
         std::string nm = slot_name(loc, &user, &sc);
         if (nm.empty() || loc == VARYING_SLOT_PRIMITIVE_ID)
            fail("vertex output slot", std::to_string(loc));
         const nir_to_air_io_slot &io = io_out[loc];
         const unsigned n = sc ? io.num_components : 1;
         for (unsigned c = 0; c < n; c++) {
            io_member m;
            make(m, sc ? nm + "_" + "xyzw"[c] : nm, io.type, sc ? 1 : io.num_components);
            switch (loc) {
            case VARYING_SLOT_POS:
               m.md.push_back(S("air.position"));
               if (invariant)
                  m.md.push_back(S("air.invariant"));
               break;
            case VARYING_SLOT_PSIZ:
               m.md.push_back(S("air.point_size"));
               break;
            /* No air.shared: Apple's frontend adds it where it proves the
             * value the same for every vertex amplification (not for values
             * that depend on the amplification ID, as multiview's viewport
             * does); without it the output is per amplification, always
             * correct */
            case VARYING_SLOT_LAYER:
               m.md.push_back(S("air.render_target_array_index"));
               break;
            case VARYING_SLOT_VIEWPORT:
               m.md.push_back(S("air.viewport_array_index"));
               break;
            default:
               m.md.push_back(S("air.vertex_output"));
               m.md.push_back(S("user(" + m.name + ")"));
               break;
            }
            out_of[loc * 4 + c] = outs.size();
            outs.push_back(m);
         }
      }
      if (nir->info.clip_distance_array_size) {
         io_member m;
         m.name = "gl_ClipDistance";
         m.tyname = "float";
         m.elem = f32;
         m.comps = 0;
         m.ty = ArrayType::get(f32, nir->info.clip_distance_array_size);
         m.md.push_back(S("air.clip_distance"));
         m.md.push_back(S("air.clip_distance_array_size"));
         m.md.push_back(N(nir->info.clip_distance_array_size));
         clip_out = outs.size();
         outs.push_back(m);
      }
      return;
   }

   for (unsigned r = 0; r < 8; r++)
      io_out[FRAG_RESULT_DATA0 + r].num_components = opts.rts_component_count[r];

   u_foreach_bit64(loc, nir->info.inputs_read) {
      bool user, sc;
      std::string nm = slot_name(loc, &user, &sc);
      if (!user)
         fail("fragment input slot", std::to_string(loc));
      const nir_to_air_io_slot &io = io_in[loc];
      const unsigned n = sc ? io.num_components : 1;
      for (unsigned c = 0; c < n; c++) {
         io_member m;
         make(m, sc ? nm + "_" + "xyzw"[c] : nm, io.type, sc ? 1 : io.num_components);
         m.md.push_back(S("air.fragment_input"));
         m.md.push_back(S("user(" + m.name + ")"));
         const char *where = io.centroid ? "air.centroid" : io.sample ? "air.sample" : "air.center";
         if (io.uses_interpolant) {
            m.form = io_member::INTERPOLANT;
            m.md.push_back(S("air.interpolation_function"));
            if (io.interpolation == INTERP_MODE_NOPERSPECTIVE)
               m.md.push_back(S("air.no_perspective"));
            else if (io.interpolation == INTERP_MODE_SMOOTH)
               m.md.push_back(S("air.perspective"));
            else
               fail("interpolant mode");
         } else if (opts.flat_vertex != 0 && io.interpolation == INTERP_MODE_FLAT &&
                    !io.per_primitive) {
            m.form = io_member::VERTEX_VALUE;
            m.md.push_back(S("air.vertex_value"));
         } else if (io.interpolation == INTERP_MODE_FLAT) {
            m.md.push_back(S("air.flat"));
         } else if (io.interpolation == INTERP_MODE_NOPERSPECTIVE) {
            m.md.push_back(S(where));
            m.md.push_back(S("air.no_perspective"));
         } else {
            m.md.push_back(S(where));
            m.md.push_back(S("air.perspective"));
         }
         in_of[loc * 4 + c] = ins.size();
         ins.push_back(m);
      }
   }
   u_foreach_bit64(loc, nir->info.outputs_read) {
      if (loc < FRAG_RESULT_DATA0 || loc > FRAG_RESULT_DATA7)
         fail("framebuffer fetch slot", std::to_string(loc));
      io_member m;
      make(m, "color_" + std::to_string(loc - FRAG_RESULT_DATA0), io_out[loc].type,
           io_out[loc].num_components);
      m.md.push_back(S("air.render_target"));
      m.md.push_back(N(loc - FRAG_RESULT_DATA0));
      fbin_of[loc] = ins.size();
      ins.push_back(m);
   }
   u_foreach_bit64(loc, nir->info.outputs_written) {
      io_member m;
      const nir_to_air_io_slot &io = io_out[loc];
      if (loc >= FRAG_RESULT_DATA0 && loc <= FRAG_RESULT_DATA7) {
         make(m, "color_" + std::to_string(loc - FRAG_RESULT_DATA0), io.type, io.num_components);
         m.md.push_back(S("air.render_target"));
         m.md.push_back(N(loc - FRAG_RESULT_DATA0));
         m.md.push_back(N(0));
      } else if (loc == FRAG_RESULT_DEPTH) {
         make(m, "depth_out", io.type, io.num_components);
         m.md.push_back(S("air.depth"));
         m.md.push_back(S("air.depth_qualifier"));
         switch (nir->info.fs.depth_layout) {
         case FRAG_DEPTH_LAYOUT_GREATER: m.md.push_back(S("air.greater")); break;
         case FRAG_DEPTH_LAYOUT_LESS: m.md.push_back(S("air.less")); break;
         default: m.md.push_back(S("air.any")); break;
         }
      } else if (loc == FRAG_RESULT_STENCIL) {
         make(m, "stencil_out", io.type, io.num_components);
         m.md.push_back(S("air.stencil"));
      } else if (loc == FRAG_RESULT_SAMPLE_MASK) {
         make(m, "sample_mask_out", io.type, io.num_components);
         m.md.push_back(S("air.sample_mask"));
      } else {
         fail("fragment output slot", std::to_string(loc));
      }
      out_of[loc * 4] = outs.size();
      outs.push_back(m);
   }
}

/* Where a vertex or fragment shader returns its outputs (nir_to_msl:
 * "return out;") */
BasicBlock *
air_emitter::exit_block()
{
   if (!ret_bb) {
      ret_bb = BasicBlock::Create(C, "ret", F);
      IRBuilder<> RB(ret_bb);
      if (outs.empty()) {
         RB.CreateRetVoid();
      } else {
         Value *r = UndefValue::get(ret_t);
         for (unsigned i = 0; i < outs.size(); i++) {
            LoadInst *l = RB.CreateLoad(outs[i].ty, outs[i].slot);
            r = RB.CreateInsertValue(r, l, {i});
         }
         RB.CreateRet(r);
      }
   }
   return ret_bb;
}

void
air_emitter::build_gfx_function()
{
   SmallVector<Type *, 24> args;
   SmallVector<unsigned, 8> sv_order;
   auto sv_type = [&](const char *t) -> Type * {
      if (!strcmp(t, "uint"))
         return i32;
      if (!strcmp(t, "bool"))
         return i1;
      if (!strncmp(t, "float", 5))
         return FixedVectorType::get(f32, t[5] - '0');
      fail("system value type", t);
   };
   unsigned i;
   BITSET_FOREACH_SET(i, gfx_sv, SYSTEM_VALUE_MAX) {
      for (unsigned e = 0; e < ARRAY_SIZE(gfx_sysval_table); e++) {
         if (gfx_sysval_table[e].sv == (gl_system_value)i) {
            sysval_args.push_back({(unsigned)args.size(), gfx_sysval_table[e].attr});
            sv_order.push_back(e);
            args.push_back(sv_type(gfx_sysval_table[e].type));
         }
      }
   }
   const unsigned in_first = args.size();
   for (auto &m : ins) {
      if (m.form == io_member::INTERPOLANT)
         args.push_back(PointerType::get(interp_t, 1));
      else if (m.form == io_member::VERTEX_VALUE)
         args.push_back(PointerType::get(vvalue_t, 1));
      else
         args.push_back(m.ty);
   }
   const unsigned buf0_idx = args.size();
   args.push_back(PointerType::get(buffer_t, 2));
   args.push_back(PointerType::get(stab_t, 2));
   if (uses_per_draw)
      args.push_back(PointerType::get(buffer_t, 2));

   if (outs.empty()) {
      ret_t = voidt;
   } else {
      SmallVector<Type *, 12> mt;
      for (auto &m : outs)
         mt.push_back(m.ty);
      ret_t = StructType::get(C, mt, true);
   }

   F = Function::Create(FunctionType::get(ret_t, args, false), GlobalValue::ExternalLinkage,
                        "main_entrypoint", M.get());
   F->addFnAttr(Attribute::Convergent);
   F->addFnAttr(Attribute::NoUnwind);
   F->addFnAttr("approx-func-fp-math", "true");
   F->addFnAttr("frame-pointer", "all");
   /* fast_math (no preserveInvariance, library relaxed): no invariance-late
    * or no-infs/no-nans attributes, unsafe-fp-math instead */
   if (!any_safe && !opts.fast_math) {
      F->addFnAttr("invariance-late-contract");
      F->addFnAttr("invariance-late-reassoc");
      F->addFnAttr("invariance-late-unsafe-fp-math");
   }
   F->addFnAttr("no-builtins");
   if (!opts.fast_math) {
      const char *no_inf_nan = (any_safe || any_relaxed) ? "false" : "true";
      F->addFnAttr("no-infs-fp-math", no_inf_nan);
      F->addFnAttr("no-nans-fp-math", no_inf_nan);
   } else {
      F->addFnAttr("unsafe-fp-math", any_safe ? "false" : "true");
   }
   F->addFnAttr("no-signed-zeros-fp-math", any_safe ? "false" : "true");
   F->addFnAttr("no-trapping-math", "true");
   F->addFnAttr("stack-protector-buffer-size", "8");
   for (unsigned a = 0; a < in_first; a++)
      F->addParamAttr(a, Attribute::NoUndef);
   for (unsigned a = buf0_idx; a < args.size(); a++) {
      F->addParamAttr(a, Attribute::NoUndef);
      F->addParamAttr(a, Attribute::getWithAlignment(C, Align(8)));
      F->addParamAttr(a, Attribute::getWithDereferenceableBytes(C, a == buf0_idx + 1 ? 32768 : 8));
      F->addParamAttr(a, Attribute::get(C, "air-buffer-no-alias"));
   }

   entry = BasicBlock::Create(C, "entry", F);
   B.SetInsertPoint(entry);
   for (unsigned a = 0; a < sv_order.size(); a++)
      sysvals[gfx_sysval_table[sv_order[a]].sv] = F->getArg(a);
   for (unsigned a = 0; a < ins.size(); a++)
      ins[a].arg = F->getArg(in_first + a);
   buf0 = F->getArg(buf0_idx);
   stab = F->getArg(buf0_idx + 1);

   Value *contents = B.CreateConstInBoundsGEP2_32(buffer_t, buf0, 0, 0);
   contents = B.CreateConstInBoundsGEP2_64(ArrayType::get(i64, 1), contents, 0, 0);
   root_int = B.CreatePtrToInt(contents, i64);
   root_null = B.CreateICmpEQ(root_int, ConstantInt::get(i64, 0));
   if (uses_per_draw) {
      Value *pd = B.CreateConstInBoundsGEP2_32(buffer_t, F->getArg(buf0_idx + 2), 0, 0);
      pd = B.CreateConstInBoundsGEP2_64(ArrayType::get(i64, 1), pd, 0, 0);
      per_draw = B.CreatePtrToInt(pd, i64);
   }

   /* VertexOut / FragmentOut out = {}; framebuffer fetch outputs start
    * with the attachment's value */
   for (auto &m : outs) {
      m.slot = B.CreateAlloca(m.ty);
      B.CreateStore(Constant::getNullValue(m.ty), m.slot);
   }
   for (auto &e : fbin_of) {
      auto o = out_of.find(e.first * 4);
      if (o != out_of.end())
         B.CreateStore(ins[e.second].arg, outs[o->second].slot);
   }

   if (nir->scratch_size) {
      Type *t = ArrayType::get(i8, nir->scratch_size);
      scratch = B.CreateAlloca(t, nullptr, "scratch");
      scratch->setAlignment(Align(16));
      if (wa(1))
         B.CreateMemSet(scratch, ConstantInt::get(i8, 0), nir->scratch_size, MaybeAlign(16));
   }
   if (nir->info.shared_size)
      fail("shared memory in a graphics stage");
   if (nir->constant_data_size) {
      const uint8_t *cd = (const uint8_t *)nir->constant_data;
      unsigned words = (nir->constant_data_size + 3) / 4;
      std::vector<uint32_t> w(words, 0);
      for (unsigned b = 0; b < nir->constant_data_size; b++)
         w[b / 4] |= (uint32_t)cd[b] << ((b % 4) * 8);
      Constant *init = ConstantDataArray::get(C, ArrayRef<uint32_t>(w));
      cdata = new GlobalVariable(*M, init->getType(), true, GlobalValue::InternalLinkage, init,
                                 "constant_data", nullptr, GlobalValue::NotThreadLocal, 2);
      cdata->setAlignment(Align(4));
   }
}

void
air_emitter::build_function()
{
   if (gfx) {
      build_gfx_function();
      return;
   }
   SmallVector<Type *, 12> args;
   order_cs_sysvals();
   for (unsigned i : cs_sv) {
      auto &e = sysval_table[i];
      sysval_args.push_back({(unsigned)args.size(), e.attr});
      args.push_back(e.vec3 ? (Type *)FixedVectorType::get(i32, 3) : i32);
   }
   /* nir_to_msl's emit_inputs: [[payload]], then the mesh or the mesh grid */
   int payload_idx = -1, mesh_idx_arg = -1;
   if (task || (mesh && minfo.uses_task_payload)) {
      payload_idx = args.size();
      args.push_back(PointerType::get(i8, 6));
   }
   if (mesh || task) {
      mesh_idx_arg = args.size();
      args.push_back(mesh ? PointerType::get(mesh_t, 7) : PointerType::get(grid_t, 3));
   }
   unsigned buf0_idx = args.size();
   args.push_back(PointerType::get(buffer_t, 2));
   args.push_back(PointerType::get(stab_t, 2));
   if (uses_per_draw && (mesh || task))
      args.push_back(PointerType::get(buffer_t, 2));

   F = Function::Create(FunctionType::get(voidt, args, false),
                        GlobalValue::ExternalLinkage, "main_entrypoint", M.get());
   F->addFnAttr(Attribute::Convergent);
   F->addFnAttr(Attribute::NoUnwind);
   F->addFnAttr("approx-func-fp-math", "true");
   F->addFnAttr("frame-pointer", "all");
   /* fast_math (no preserveInvariance, library relaxed): no invariance-late
    * or no-infs/no-nans attributes, unsafe-fp-math instead */
   if (!any_safe && !opts.fast_math) {
      F->addFnAttr("invariance-late-contract");
      F->addFnAttr("invariance-late-reassoc");
      F->addFnAttr("invariance-late-unsafe-fp-math");
   }
   F->addFnAttr("no-builtins");
   if (!opts.fast_math) {
      const char *no_inf_nan = (any_safe || any_relaxed) ? "false" : "true";
      F->addFnAttr("no-infs-fp-math", no_inf_nan);
      F->addFnAttr("no-nans-fp-math", no_inf_nan);
   } else {
      F->addFnAttr("unsafe-fp-math", any_safe ? "false" : "true");
   }
   F->addFnAttr("no-signed-zeros-fp-math", any_safe ? "false" : "true");
   F->addFnAttr("no-trapping-math", "true");
   F->addFnAttr("stack-protector-buffer-size", "8");

   for (unsigned a = 0; a < args.size(); a++) {
      if ((int)a != mesh_idx_arg)
         F->addParamAttr(a, Attribute::NoUndef);
   }
   for (unsigned a = buf0_idx; a < args.size(); a++) {
      F->addParamAttr(a, Attribute::getWithAlignment(C, Align(8)));
      F->addParamAttr(a, Attribute::getWithDereferenceableBytes(
                            C, a == buf0_idx + 1 ? 32768 : 8));
      F->addParamAttr(a, Attribute::get(C, "air-buffer-no-alias"));
   }

   entry = BasicBlock::Create(C, "entry", F);
   B.SetInsertPoint(entry);

   unsigned a = 0;
   for (unsigned i : cs_sv)
      sysvals[sysval_table[i].sv] = F->getArg(a++);
   buf0 = F->getArg(buf0_idx);
   stab = F->getArg(buf0_idx + 1);
   if (payload_idx >= 0)
      payload = F->getArg(payload_idx);
   if (mesh)
      mesh_out = F->getArg(mesh_idx_arg);
   if (task)
      mesh_grid = F->getArg(mesh_idx_arg);

   Value *contents = B.CreateConstInBoundsGEP2_32(buffer_t, buf0, 0, 0);
   contents = B.CreateConstInBoundsGEP2_64(ArrayType::get(i64, 1), contents, 0, 0);
   root_int = B.CreatePtrToInt(contents, i64);
   root_null = B.CreateICmpEQ(root_int, ConstantInt::get(i64, 0));
   if (uses_per_draw && (mesh || task)) {
      Value *pd = B.CreateConstInBoundsGEP2_32(buffer_t, F->getArg(buf0_idx + 2), 0, 0);
      pd = B.CreateConstInBoundsGEP2_64(ArrayType::get(i64, 1), pd, 0, 0);
      per_draw = B.CreatePtrToInt(pd, i64);
   }
   if (mesh)
      build_mesh_storage();

   if (nir->info.shared_size) {
      Type *t = ArrayType::get(i8, nir->info.shared_size);
      shared = new GlobalVariable(*M, t, false, GlobalValue::InternalLinkage,
                                  UndefValue::get(t), "shared_data", nullptr,
                                  GlobalValue::NotThreadLocal, 3);
      shared->setAlignment(Align(16));
   }
   if (nir->scratch_size) {
      Type *t = ArrayType::get(i8, nir->scratch_size);
      scratch = B.CreateAlloca(t, nullptr, "scratch");
      scratch->setAlignment(Align(16));
      /* KK_WORKAROUND_1 */
      if (wa(1))
         B.CreateMemSet(scratch, ConstantInt::get(i8, 0), nir->scratch_size,
                        MaybeAlign(16));
   }
   if (nir->constant_data_size) {
      const uint8_t *cd = (const uint8_t *)nir->constant_data;
      unsigned words = (nir->constant_data_size + 3) / 4;
      std::vector<uint32_t> w(words, 0);
      for (unsigned i = 0; i < nir->constant_data_size; i++)
         w[i / 4] |= (uint32_t)cd[i] << ((i % 4) * 8);
      Constant *init = ConstantDataArray::get(C, ArrayRef<uint32_t>(w));
      cdata = new GlobalVariable(*M, init->getType(), true,
                                 GlobalValue::InternalLinkage, init,
                                 "constant_data", nullptr,
                                 GlobalValue::NotThreadLocal, 2);
      cdata->setAlignment(Align(4));
   }
}

Value *
air_emitter::gptr(Value *addr, Type *elem, unsigned addrspace)
{
   if (addr->getType() != i64)
      addr = B.CreateZExt(addr, i64);
   return B.CreateIntToPtr(addr, PointerType::get(elem, addrspace));
}

/* nir_to_msl's global_access_qualifier */
int
air_emitter::qualifier(unsigned access)
{
   if (wa(6))
      return 1;
   if (access & ACCESS_VOLATILE) {
      const bool drop_coherent = wa(15);
      if ((access & ACCESS_COHERENT) && !drop_coherent)
         return 3;
      return 2;
   }
   return (access & ACCESS_COHERENT) ? 1 : 0;
}

static std::string
itype_name(Type *t)
{
   return "i" + std::to_string(t->getPrimitiveSizeInBits());
}

Value *
air_emitter::global_load(Value *addr, Type *t, unsigned access)
{
   Value *p = gptr(addr, t, 1);
   unsigned bytes = t->getPrimitiveSizeInBits() / 8;
   switch (qualifier(access)) {
   case 0: {
      LoadInst *l = B.CreateLoad(t, p);
      l->setAlignment(Align(bytes));
      return l;
   }
   case 2: {
      LoadInst *l = B.CreateLoad(t, p, true);
      l->setAlignment(Align(bytes));
      return l;
   }
   case 1: {
      std::string n = itype_name(t);
      return call("air.load.device_coherent." + n + ".p1" + n, t, {p}, D_LOAD_COH);
   }
   default: {
      std::string n = itype_name(t);
      return call("air.load.device_coherent.volatile." + n + ".p1" + n, t, {p},
                  D_LOAD_COH_VOL);
   }
   }
}

void
air_emitter::global_store(Value *addr, Value *v, unsigned access)
{
   Type *t = v->getType();
   Value *p = gptr(addr, t, 1);
   unsigned bytes = t->getPrimitiveSizeInBits() / 8;
   switch (qualifier(access)) {
   case 0:
   case 2: {
      StoreInst *s = B.CreateStore(v, p, qualifier(access) == 2);
      s->setAlignment(Align(bytes));
      break;
   }
   case 1: {
      std::string n = itype_name(t);
      call("air.store.device_coherent." + n + ".p1" + n, voidt, {v, p}, D_STORE_COH);
      break;
   }
   default:
      fail("volatile coherent store");
   }
}

Value *
air_emitter::mem_flags(nir_variable_mode modes)
{
   unsigned f = 0;
   u_foreach_bit(i, modes) {
      switch ((nir_variable_mode)(1u << i)) {
      case nir_var_image:
         f |= 4;
         break;
      case nir_var_mem_ssbo:
      case nir_var_mem_global:
         f |= 1;
         break;
      case nir_var_function_temp:
         break;
      case nir_var_shader_out:
         /* Mesh shaders stage their outputs in threadgroup memory */
         if (mesh)
            f |= 2;
         break;
      case nir_var_mem_shared:
         /* The task payload lives beside the threadgroup memory */
         f |= task ? 2 | 16 : 2;
         break;
      case nir_var_mem_task_payload:
         f |= 16;
         break;
      default:
         fail("barrier memory mode");
      }
   }
   return ConstantInt::get(i32, f);
}

void
air_emitter::emit_barrier(nir_intrinsic_instr *in)
{
   mesa_scope exec = nir_intrinsic_execution_scope(in);
   nir_variable_mode modes = nir_intrinsic_memory_modes(in);
   Value *seq = ConstantInt::get(i32, 5);
   if (exec == SCOPE_SUBGROUP || exec == SCOPE_WORKGROUP) {
      nir_variable_mode dev =
         (nir_variable_mode)(modes & (nir_var_mem_global | nir_var_mem_ssbo |
                                      nir_var_image));
      nir_memory_semantics sem = nir_intrinsic_memory_semantics(in);
      bool device_fence =
         dev != 0 && nir_intrinsic_memory_scope(in) >= SCOPE_QUEUE_FAMILY;
      if (device_fence && (sem & NIR_MEMORY_RELEASE))
         call("air.atomic.fence", voidt, {mem_flags(dev), seq, ConstantInt::get(i32, 2)},
              D_ATOMIC);
      if (exec == SCOPE_SUBGROUP)
         call("air.simdgroup.barrier", voidt,
              {mem_flags(modes), seq, ConstantInt::get(i32, 4)}, D_CONVERGENT);
      else
         call("air.wg.barrier", voidt, {mem_flags(modes), seq, ConstantInt::get(i32, 1)},
              D_CONVERGENT);
      if (device_fence && (sem & NIR_MEMORY_ACQUIRE))
         call("air.atomic.fence", voidt, {mem_flags(dev), seq, ConstantInt::get(i32, 2)},
              D_ATOMIC);
      return;
   }
   if (exec != SCOPE_NONE)
      fail("barrier scope");
   if (modes == 0)
      return;
   unsigned scope;
   switch (nir_intrinsic_memory_scope(in)) {
   case SCOPE_SUBGROUP:
      scope = 4;
      break;
   case SCOPE_WORKGROUP:
      scope = (modes & (nir_var_mem_global | nir_var_mem_ssbo | nir_var_image)) ? 2 : 1;
      break;
   case SCOPE_QUEUE_FAMILY:
   case SCOPE_DEVICE:
      scope = 2;
      break;
   default:
      fail("fence scope");
   }
   call("air.atomic.fence", voidt, {mem_flags(modes), seq, ConstantInt::get(i32, scope)},
        D_ATOMIC);
}

void
air_emitter::emit_atomic(nir_intrinsic_instr *in, bool is_shared)
{
   nir_atomic_op op = nir_intrinsic_atomic_op(in);
   bool swap = in->intrinsic == nir_intrinsic_global_atomic_swap ||
               in->intrinsic == nir_intrinsic_shared_atomic_swap;
   unsigned bits = in->def.bit_size;
   if (bits != 32)
      fail("atomic bit size", std::to_string(bits));
   bool flt = op == nir_atomic_op_fadd || op == nir_atomic_op_fmin ||
              op == nir_atomic_op_fmax || op == nir_atomic_op_fcmpxchg;
   Type *t = flt ? f32 : i32;

   Value *p;
   if (is_shared) {
      Value *off = B.CreateAdd(ConstantInt::get(i32, nir_intrinsic_base(in)),
                               src(&in->src[0], 0, i32));
      Value *bp = B.CreateInBoundsGEP(shared->getValueType(), shared,
                                      {ConstantInt::get(i64, 0), B.CreateZExt(off, i64)});
      p = B.CreateBitCast(bp, PointerType::get(t, 3));
   } else {
      p = gptr(src(&in->src[0], 0, i64), t, 1);
   }
   const char *space = is_shared ? "local" : "global";
   Value *scope = ConstantInt::get(i32, is_shared ? 1 : 2);
   Value *relaxed = ConstantInt::get(i32, 0);
   Value *zero = ConstantInt::get(i32, 0);
   Value *nvol = ConstantInt::getFalse(C);

   if (swap) {
      if (flt)
         fail("float compare exchange");
      AllocaInst *tmp;
      {
         IRBuilder<> EB(entry, entry->getFirstInsertionPt());
         tmp = EB.CreateAlloca(i32);
      }
      B.CreateStore(src(&in->src[1], 0, i32), tmp);
      std::string n = std::string("air.atomic.") + space + ".cmpxchg.weak.i32";
      call(n, i32, {p, tmp, src(&in->src[2], 0, i32), relaxed, relaxed, scope, zero, nvol},
           D_ATOMIC);
      Value *r = B.CreateLoad(i32, tmp);
      set_def(&in->def, {r});
      return;
   }

   const char *name;
   const char *sign = ".u";
   switch (op) {
   case nir_atomic_op_iadd: name = "add"; break;
   case nir_atomic_op_fadd: name = "add"; sign = ""; break;
   case nir_atomic_op_imin: name = "min"; sign = ".s"; break;
   case nir_atomic_op_umin: name = "min"; break;
   case nir_atomic_op_imax: name = "max"; sign = ".s"; break;
   case nir_atomic_op_umax: name = "max"; break;
   case nir_atomic_op_iand: name = "and"; break;
   case nir_atomic_op_ior: name = "or"; break;
   case nir_atomic_op_ixor: name = "xor"; break;
   case nir_atomic_op_xchg: name = "xchg"; sign = ""; break;
   default:
      fail("atomic op");
   }
   std::string n = std::string("air.atomic.") + space + "." + name + sign + "." +
                   (flt ? "f32" : "i32");
   Value *v = call(n, t, {p, src(&in->src[1], 0, t), relaxed, scope, zero, nvol}, D_ATOMIC,
                   flt ? call_fmf() : FastMathFlags());
   set_def(&in->def, {v});
}

void
air_emitter::emit_subgroup(nir_intrinsic_instr *in)
{
   auto idx16 = [&](nir_src *s) {
      return B.CreateTrunc(src(s, 0, int_t(s->ssa->bit_size)), i16);
   };
   auto vtype = [&](unsigned bits) -> Type * {
      if (bits != 32 && bits != 16)
         fail("subgroup bit size", std::to_string(bits));
      return int_t(bits);
   };
   SmallVector<Value *, 4> out;
   switch (in->intrinsic) {
   case nir_intrinsic_ballot: {
      Value *b = call("air.simd_ballot.i64", i64, {src(&in->src[0], 0, i1)}, D_CONVERGENT);
      if (in->def.num_components != 1)
         fail("ballot components");
      out.push_back(B.CreateZExtOrTrunc(b, int_t(in->def.bit_size)));
      break;
   }
   case nir_intrinsic_elect:
      out.push_back(call("air.simd_is_first", i1, {}, D_CONVERGENT));
      break;
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_quad_vote_all:
   case nir_intrinsic_quad_vote_any: {
      const char *n = in->intrinsic == nir_intrinsic_vote_all       ? "air.simd_all"
                      : in->intrinsic == nir_intrinsic_vote_any     ? "air.simd_any"
                      : in->intrinsic == nir_intrinsic_quad_vote_all ? "air.quad_all"
                                                                      : "air.quad_any";
      out.push_back(call(n, i1, {src(&in->src[0], 0, i1)}, D_CONVERGENT));
      break;
   }
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal: {
      unsigned bits = in->def.bit_size;
      Type *t = vtype(bits);
      std::string sfx = ".u." + itype_name(t);
      const char *n;
      Value *idx = nullptr;
      switch (in->intrinsic) {
      case nir_intrinsic_read_first_invocation: n = "air.simd_broadcast_first"; break;
      case nir_intrinsic_read_invocation: n = "air.simd_broadcast"; idx = idx16(&in->src[1]); break;
      case nir_intrinsic_shuffle: n = "air.simd_shuffle"; idx = idx16(&in->src[1]); break;
      case nir_intrinsic_shuffle_xor: n = "air.simd_shuffle_xor"; idx = idx16(&in->src[1]); break;
      case nir_intrinsic_shuffle_up: n = "air.simd_shuffle_up"; idx = idx16(&in->src[1]); break;
      case nir_intrinsic_shuffle_down: n = "air.simd_shuffle_down"; idx = idx16(&in->src[1]); break;
      case nir_intrinsic_rotate: n = "air.simd_shuffle_rotate_down"; idx = idx16(&in->src[1]); break;
      case nir_intrinsic_quad_broadcast: n = "air.quad_broadcast"; idx = idx16(&in->src[1]); break;
      case nir_intrinsic_quad_swap_horizontal: n = "air.quad_shuffle_xor"; idx = ConstantInt::get(i16, 1); break;
      case nir_intrinsic_quad_swap_vertical: n = "air.quad_shuffle_xor"; idx = ConstantInt::get(i16, 2); break;
      default: n = "air.quad_shuffle_xor"; idx = ConstantInt::get(i16, 3); break;
      }
      for (unsigned c = 0; c < in->def.num_components; c++) {
         Value *v = src(&in->src[0], c, t);
         if (idx)
            out.push_back(call(std::string(n) + sfx, t, {v, idx}, D_CONVERGENT));
         else
            out.push_back(call(std::string(n) + sfx, t, {v}, D_CONVERGENT));
      }
      break;
   }
   case nir_intrinsic_reduce: {
      unsigned cs = nir_intrinsic_cluster_size(in);
      if (cs != 0 && cs < 32)
         fail("clustered reduce");
      unsigned bits = in->def.bit_size;
      nir_op rop = (nir_op)nir_intrinsic_reduction_op(in);
      bool flt = rop == nir_op_fadd || rop == nir_op_fmul || rop == nir_op_fmin ||
                 rop == nir_op_fmax;
      Type *t = flt ? flt_t(bits) : vtype(bits);
      const char *n, *sign = ".u";
      switch (rop) {
      case nir_op_iadd: case nir_op_fadd: n = "air.simd_sum"; break;
      case nir_op_imul: case nir_op_fmul: n = "air.simd_product"; break;
      case nir_op_imin: n = "air.simd_min"; sign = ".s"; break;
      case nir_op_umin: case nir_op_fmin: n = "air.simd_min"; break;
      case nir_op_imax: n = "air.simd_max"; sign = ".s"; break;
      case nir_op_umax: case nir_op_fmax: n = "air.simd_max"; break;
      case nir_op_iand: n = "air.simd_and"; break;
      case nir_op_ior: n = "air.simd_or"; break;
      case nir_op_ixor: n = "air.simd_xor"; break;
      default: fail("reduction op");
      }
      std::string name = std::string(n) + (flt ? "" : sign) + "." +
                         (flt ? (bits == 16 ? "f16" : "f32") : itype_name(t));
      for (unsigned c = 0; c < in->def.num_components; c++)
         out.push_back(call(name, t, {src(&in->src[0], c, t)}, D_CONVERGENT,
                            flt ? call_fmf() : FastMathFlags()));
      break;
   }
   default:
      fail("subgroup intrinsic");
   }
   set_def(&in->def, out);
}

/* --- textures --- */

const tex_info &
air_emitter::tinfo(nir_src *handle)
{
   nir_def *d = handle->ssa;
   for (unsigned depth = 0; depth < 8; depth++) {
      auto it = texinfo.find(d);
      if (it != texinfo.end())
         return it->second;
      nir_instr *p = nir_def_instr(d);
      if (p->type == nir_instr_type_alu &&
          (nir_instr_as_alu(p)->op == nir_op_bcsel ||
           nir_instr_as_alu(p)->op == nir_op_mov)) {
         nir_alu_instr *a = nir_instr_as_alu(p);
         d = a->src[a->op == nir_op_bcsel ? 1 : 0].src.ssa;
         continue;
      }
      break;
   }
   fail("texture handle source");
}

StructType *
air_emitter::tex_struct(const tex_info &ti)
{
   std::string n = std::string("struct._") + (ti.depth ? "depth" : "texture") + "_" +
                   tex_suffix(ti) + "_t";
   if (StructType *t = StructType::getTypeByName(C, n))
      return t;
   return StructType::create(C, n);
}

std::string
air_emitter::tex_suffix(const tex_info &ti)
{
   std::string s;
   switch (ti.dim) {
   case GLSL_SAMPLER_DIM_1D: s = "1d"; break;
   case GLSL_SAMPLER_DIM_2D: s = "2d"; break;
   case GLSL_SAMPLER_DIM_3D: s = "3d"; break;
   case GLSL_SAMPLER_DIM_CUBE: s = "cube"; break;
   case GLSL_SAMPLER_DIM_MS: s = "2d_ms"; break;
   case GLSL_SAMPLER_DIM_BUF: s = "buffer_1d"; break;
   default: fail("texture dim");
   }
   if (ti.array) {
      if (ti.dim == GLSL_SAMPLER_DIM_3D || ti.dim == GLSL_SAMPLER_DIM_BUF)
         fail("texture array dim");
      s += "_array";
   }
   return s;
}

Type *
air_emitter::tex_elem(const tex_info &ti)
{
   switch (ti.type) {
   case nir_type_float32: return f32;
   case nir_type_uint32:
   case nir_type_int32: return i32;
   default: fail("texture type");
   }
}

/* The type part of an AIR texture function name: ".v4f32", ".u.v4i32" */
static std::string
tex_type_sfx(const tex_info &ti)
{
   switch (ti.type) {
   case nir_type_uint32: return ".u.v4i32";
   case nir_type_int32: return ".s.v4i32";
   default: return ".v4f32";
   }
}

unsigned
air_emitter::tex_coord_comps(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF: return 1;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS: return 2;
   default: return 3;
   }
}

Value *
air_emitter::read_sampler()
{
   return call("air.get_read_sampler", PointerType::get(sampler_t, 2), {}, D_READ_SAMPLER);
}


void
air_emitter::emit_tex(nir_tex_instr *tex)
{
   int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   int sh = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (th < 0)
      fail("texture without handle");
   const tex_info ti = tinfo(&tex->src[th].src);
   Value *t = src(&tex->src[th].src, 0);
   Value *s = sh >= 0 ? src(&tex->src[sh].src, 0) : nullptr;
   std::string dimsfx = tex_suffix(ti);
   auto get = [&](nir_tex_src_type type) -> nir_src * {
      int i = nir_tex_instr_src_index(tex, type);
      return i < 0 ? nullptr : &tex->src[i].src;
   };
   if (get(nir_tex_src_projector))
      fail("projector");

   nir_src *coord = get(nir_tex_src_coord);
   unsigned ncoord = tex->coord_components - (tex->is_array ? 1 : 0);
   /* Coordinates and the array layer, per tex_coord_swizzle */
   auto coords = [&](bool flt, Value **layer) -> Value * {
      Type *et = flt ? f32 : i32;
      Value *c = vec(coord, ncoord, et);
      *layer = nullptr;
      if (tex->is_array) {
         unsigned lc = ncoord;
         if (coord->ssa->bit_size != 32)
            fail("coord bit size");
         if (flt) {
            Value *x = src(coord, lc, f32);
            Value *r = call("air.fast_rint.f32", f32, {x}, D_PURE, call_fmf());
            Value *iv = call("air.convert.s.i32.f.f32", i32, {r}, D_PURE);
            *layer = call("air.max.s.i32", i32, {iv, ConstantInt::get(i32, 0)}, D_PURE);
         } else {
            *layer = src(coord, lc, i32);
         }
      }
      return c;
   };
   auto offset = [&](unsigned n) -> Value * {
      nir_src *o = get(nir_tex_src_offset);
      Type *vt = FixedVectorType::get(i32, n);
      if (!o)
         return ConstantAggregateZero::get(vt);
      if (o->ssa->num_components != n || o->ssa->bit_size != 32)
         fail("texture offset");
      return vec(o, n, i32);
   };
   auto comps_out = [&](Value *res, unsigned n) {
      Value *v = B.CreateExtractValue(res, {0});
      SmallVector<Value *, 4> out;
      if (n == 1 && !v->getType()->isVectorTy()) {
         out.push_back(v);
      } else {
         for (unsigned c = 0; c < n; c++)
            out.push_back(B.CreateExtractElement(v, (uint64_t)c));
      }
      set_def(&tex->def, out);
   };

   bool cube = ti.dim == GLSL_SAMPLER_DIM_CUBE;
   Type *res4 = StructType::get(C, {FixedVectorType::get(tex_elem(ti), 4), i8});

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl: {
      if (!s)
         fail("sample without sampler");
      if (get(nir_tex_src_ddx) || get(nir_tex_src_ms_index))
         fail("sample source");
      nir_src *bias = get(nir_tex_src_bias), *lod = get(nir_tex_src_lod);
      nir_src *minlod = get(nir_tex_src_min_lod);
      nir_src *cmp = get(nir_tex_src_comparator);
      if (cmp && !ti.depth)
         fail("compare on color texture");
      if (ti.depth && !cmp)
         fail("depth sample without compare");
      if (ti.dim == GLSL_SAMPLER_DIM_1D || ti.dim == GLSL_SAMPLER_DIM_MS ||
          ti.dim == GLSL_SAMPLER_DIM_BUF)
         fail("sample dim", dimsfx);
      Value *layer;
      Value *c = coords(true, &layer);
      SmallVector<Value *, 12> a = {t, s};
      if (cmp)
         a.push_back(ConstantInt::get(i32, 1));
      a.push_back(c);
      if (layer)
         a.push_back(layer);
      if (cmp)
         a.push_back(src(cmp, 0, f32));
      bool is_level = lod != nullptr;
      if (!cube) {
         a.push_back(ConstantInt::getTrue(C));
         a.push_back(offset(ncoord));
      }
      a.push_back(ConstantInt::getBool(C, is_level));
      a.push_back(lod ? src(lod, 0, f32) : bias ? src(bias, 0, f32) : ConstantFP::get(f32, 0.0));
      a.push_back(minlod ? src(minlod, 0, f32) : ConstantFP::get(f32, 0.0));
      a.push_back(ConstantInt::get(i32, 0));
      if (cmp) {
         if (tex->def.num_components != 1)
            fail("compare components");
         Value *r = call("air.sample_compare_depth_" + dimsfx + ".f32",
                         StructType::get(C, {f32, i8}), a, D_TEX_SAMPLE);
         comps_out(r, 1);
      } else {
         if (tex->def.num_components != 4 || tex->def.bit_size != 32)
            fail("sample components");
         Value *r = call("air.sample_texture_" + dimsfx + tex_type_sfx(ti), res4, a,
                         D_TEX_SAMPLE);
         comps_out(r, 4);
      }
      break;
   }
   case nir_texop_txd: {
      /* sample(s, coord, gradientNd(ddx, ddy), min_lod_clamp, offset) */
      if (!s)
         fail("sample without sampler");
      if (ti.depth || get(nir_tex_src_comparator))
         fail("gradient compare");
      if (ti.dim != GLSL_SAMPLER_DIM_2D && ti.dim != GLSL_SAMPLER_DIM_3D && !cube)
         fail("gradient dim", dimsfx);
      if (tex->def.num_components != 4 || tex->def.bit_size != 32)
         fail("sample components");
      nir_src *ddx = get(nir_tex_src_ddx), *ddy = get(nir_tex_src_ddy);
      nir_src *minlod = get(nir_tex_src_min_lod);
      if (!ddx || !ddy || ddx->ssa->num_components != ncoord || ddy->ssa->num_components != ncoord)
         fail("gradient sources");
      Value *layer;
      Value *c = coords(true, &layer);
      SmallVector<Value *, 12> a = {t, s, c};
      if (layer)
         a.push_back(layer);
      a.push_back(vec(ddx, ncoord, f32));
      a.push_back(vec(ddy, ncoord, f32));
      a.push_back(minlod ? src(minlod, 0, f32) : ConstantFP::get(f32, 0.0));
      if (!cube) {
         a.push_back(ConstantInt::getTrue(C));
         a.push_back(offset(ncoord));
      }
      a.push_back(ConstantInt::get(i32, 0));
      Value *r = call("air.sample_texture_" + dimsfx + "_grad" + tex_type_sfx(ti), res4, a,
                      D_TEX_READ);
      comps_out(r, 4);
      break;
   }
   case nir_texop_lod: {
      /* float2(clamp(calculate_clamped_lod(s, coord) + bias, min, max),
       *        calculate_unclamped_lod(s, coord)) */
      if (!s)
         fail("lod without sampler");
      if (ti.depth || tex->is_array != ti.array)
         fail("lod texture");
      nir_src *bias = get(nir_tex_src_bias), *mn = get(nir_tex_src_min_lod);
      nir_src *mx = get(nir_tex_src_max_lod_kk);
      if (!mn || !mx || tex->def.num_components != 2 || tex->def.bit_size != 32)
         fail("lod sources");
      unsigned nc = coord->ssa->num_components;
      Value *c = vec(coord, nc, f32);
      std::string sfx = "_texture_" + dimsfx;
      Value *cl = call("air.calculate_clamped_lod" + sfx, f32, {t, s, c, ConstantInt::get(i32, 0)},
                       D_TEX_SAMPLE, call_fmf());
      if (bias)
         cl = with_fmf(B.CreateFAdd(cl, src(bias, 0, f32)), fmf(FP_DEFAULT));
      cl = call("air.fast_clamp.f32", f32, {cl, src(mn, 0, f32), src(mx, 0, f32)}, D_PURE,
                call_fmf());
      Value *ul = call("air.calculate_unclamped_lod" + sfx, f32, {t, s, c, ConstantInt::get(i32, 0)},
                       D_TEX_SAMPLE, call_fmf());
      set_def(&tex->def, {cl, ul});
      break;
   }
   case nir_texop_tg4: {
      if (!s)
         fail("gather without sampler");
      nir_src *cmp = get(nir_tex_src_comparator);
      if (ti.dim != GLSL_SAMPLER_DIM_2D && ti.dim != GLSL_SAMPLER_DIM_CUBE)
         fail("gather dim", dimsfx);
      if (cube && get(nir_tex_src_offset))
         fail("cube gather offset");
      if (cube && (cmp || ti.array))
         fail("cube gather form");
      Value *layer;
      Value *c = coords(true, &layer);
      SmallVector<Value *, 12> a = {t, s};
      if (cmp) {
         if (!ti.depth)
            fail("compare on color texture");
         a.push_back(ConstantInt::get(i32, 1));
      }
      a.push_back(c);
      if (layer)
         a.push_back(layer);
      if (cmp)
         a.push_back(src(cmp, 0, f32));
      if (!cube) {
         a.push_back(ConstantInt::getTrue(C));
         a.push_back(offset(2));
      }
      if (!cmp)
         a.push_back(ConstantInt::get(i32, tex->component));
      a.push_back(ConstantInt::get(i32, 0));
      if (tex->def.num_components != 4 || tex->def.bit_size != 32)
         fail("gather components");
      std::string n = cmp ? "air.gather_compare_depth_" + dimsfx + ".f32"
                          : "air.gather_texture_" + dimsfx + tex_type_sfx(ti);
      Value *r = call(n, cmp ? StructType::get(C, {FixedVectorType::get(f32, 4), i8}) : res4,
                      a, D_TEX_READ);
      comps_out(r, 4);
      break;
   }
   case nir_texop_txf:
   case nir_texop_txf_ms: {
      if (ti.depth)
         fail("read of depth texture");
      if (tex->def.num_components != 4 || tex->def.bit_size != 32)
         fail("read components");
      Value *layer;
      if (coord->ssa->bit_size != 32)
         fail("coord bit size");
      Value *c = coords(false, &layer);
      nir_src *lod = get(nir_tex_src_lod);
      SmallVector<Value *, 12> a = {t, read_sampler(), c};
      if (layer)
         a.push_back(layer);
      if (tex->op == nir_texop_txf_ms) {
         if (ti.dim != GLSL_SAMPLER_DIM_MS)
            fail("txf_ms dim");
         a.push_back(src(get(nir_tex_src_ms_index), 0, i32));
      } else if (ti.dim == GLSL_SAMPLER_DIM_BUF) {
         /* no lod */
      } else if (ti.dim == GLSL_SAMPLER_DIM_1D) {
         a.push_back(lod ? src(lod, 0, i32) : ConstantInt::get(i32, 0));
      } else if (ti.dim == GLSL_SAMPLER_DIM_MS) {
         fail("txf on ms");
      } else {
         if (cube)
            fail("read cube");
         a.push_back(ConstantAggregateZero::get(FixedVectorType::get(i32, ncoord)));
         a.push_back(lod ? src(lod, 0, i32) : ConstantInt::get(i32, 0));
      }
      a.push_back(ConstantInt::get(i32, ti.access));
      std::string coh = ti.coherent ? ".device_coherent" : "";
      Value *r = call("air.read_texture_" + dimsfx + coh + tex_type_sfx(ti), res4, a,
                      D_TEX_READ);
      comps_out(r, 4);
      break;
   }
   case nir_texop_txs: {
      nir_src *lod = get(nir_tex_src_lod);
      std::string kind = ti.depth ? "depth_" : "texture_";
      bool has_lod = ti.dim != GLSL_SAMPLER_DIM_MS && ti.dim != GLSL_SAMPLER_DIM_BUF;
      Value *l = lod ? src(lod, 0, i32) : ConstantInt::get(i32, 0);
      if (ti.dim == GLSL_SAMPLER_DIM_1D && lod && !isa<ConstantInt>(l))
         fail("1d size lod");
      auto q = [&](const char *what, bool lodarg) {
         std::string n = std::string("air.get_") + what + "_" + kind + dimsfx;
         return lodarg ? call(n, i32, {t, l}, D_TEX_READ) : call(n, i32, {t}, D_TEX_READ);
      };
      SmallVector<Value *, 4> out;
      out.push_back(q("width", has_lod));
      if (ti.dim != GLSL_SAMPLER_DIM_1D && ti.dim != GLSL_SAMPLER_DIM_BUF)
         out.push_back(q("height", has_lod));
      if (ti.dim == GLSL_SAMPLER_DIM_3D)
         out.push_back(q("depth", true));
      if (ti.array)
         out.push_back(q("array_size", false));
      if (out.size() != tex->def.num_components || tex->def.bit_size != 32)
         fail("size components");
      set_def(&tex->def, out);
      break;
   }
   case nir_texop_query_levels:
      set_def(&tex->def, {call("air.get_num_mip_levels_" + std::string(ti.depth ? "depth_" : "texture_") +
                                  dimsfx, i32, {t}, D_TEX_READ)});
      break;
   case nir_texop_texture_samples:
      set_def(&tex->def, {call("air.get_num_samples_" + std::string(ti.depth ? "depth_" : "texture_") +
                                  dimsfx, i32, {t}, D_TEX_READ)});
      break;
   default:
      fail("texture op", std::to_string((int)tex->op));
   }
}

void
air_emitter::emit_image(nir_intrinsic_instr *in)
{
   const tex_info ti = tinfo(&in->src[0]);
   if (ti.depth)
      fail("depth image");
   Value *t = src(&in->src[0], 0);
   std::string dimsfx = tex_suffix(ti);
   /* nir_to_msl takes the texture type from the handle; the fence and the
    * level query use nothing else (the fence has no dim of its own) */
   if (in->intrinsic == nir_intrinsic_bindless_image_fence_kk) {
      call("air.fence_texture_" + dimsfx, voidt, {t}, D_ATOMIC);
      return;
   }
   if (in->intrinsic == nir_intrinsic_bindless_image_levels) {
      set_def(&in->def, {call("air.get_num_mip_levels_texture_" + dimsfx, i32, {t}, D_TEX_READ)});
      return;
   }
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   bool arr = nir_intrinsic_image_array(in);
   if (dim != ti.dim || arr != ti.array)
      fail("image dim mismatch", std::to_string(dim) + "/" + std::to_string(arr) + " vs " +
                                    std::to_string(ti.dim) + "/" + std::to_string(ti.array));
   if (dim == GLSL_SAMPLER_DIM_MS || dim == GLSL_SAMPLER_DIM_CUBE)
      fail("image dim", dimsfx);
   unsigned nc = tex_coord_comps(dim);
   nir_src *coord = &in->src[1];
   auto coords = [&](Value **layer) {
      Type *ct = coord->ssa->bit_size == 32 ? i32 : nullptr;
      if (!ct)
         fail("image coord bit size");
      Value *c = vec(coord, nc, i32);
      *layer = arr ? src(coord, nc, i32) : nullptr;
      return c;
   };
   std::string coh = ti.coherent ? ".device_coherent" : "";
   Type *et = tex_elem(ti);
   Type *v4 = FixedVectorType::get(et, 4);

   switch (in->intrinsic) {
   case nir_intrinsic_bindless_image_load: {
      Value *layer;
      Value *c = coords(&layer);
      SmallVector<Value *, 10> a = {t, read_sampler(), c};
      if (layer)
         a.push_back(layer);
      if (dim == GLSL_SAMPLER_DIM_BUF) {
      } else if (dim == GLSL_SAMPLER_DIM_1D) {
         a.push_back(src(&in->src[3], 0, i32));
      } else {
         a.push_back(ConstantAggregateZero::get(FixedVectorType::get(i32, nc)));
         a.push_back(src(&in->src[3], 0, i32));
      }
      a.push_back(ConstantInt::get(i32, ti.access));
      if (in->def.bit_size != 32)
         fail("image load bit size");
      Value *r = call("air.read_texture_" + dimsfx + coh + tex_type_sfx(ti),
                      StructType::get(C, {v4, i8}), a, D_TEX_READ);
      Value *v = B.CreateExtractValue(r, {0});
      SmallVector<Value *, 4> out;
      for (unsigned c2 = 0; c2 < in->def.num_components; c2++)
         out.push_back(B.CreateExtractElement(v, (uint64_t)c2));
      set_def(&in->def, out);
      break;
   }
   case nir_intrinsic_bindless_image_store: {
      Value *layer;
      Value *c = coords(&layer);
      if (in->src[3].ssa->num_components != 4 || in->src[3].ssa->bit_size != 32)
         fail("image store value");
      SmallVector<Value *, 10> a = {t, c};
      if (layer)
         a.push_back(layer);
      a.push_back(vec(&in->src[3], 4, et));
      a.push_back(dim == GLSL_SAMPLER_DIM_BUF ? nullptr : src(&in->src[4], 0, i32));
      if (dim == GLSL_SAMPLER_DIM_BUF)
         a.pop_back();
      a.push_back(ConstantInt::get(i32, ti.access));
      call("air.write_texture_" + dimsfx + coh + tex_type_sfx(ti), voidt, a, D_TEX_WRITE);
      break;
   }
   case nir_intrinsic_bindless_image_atomic: {
      const bool buf = dim == GLSL_SAMPLER_DIM_BUF;
      if ((dim != GLSL_SAMPLER_DIM_2D && !buf) || arr || ti.type == nir_type_float32)
         fail("image atomic dim");
      const char *op;
      switch (nir_intrinsic_atomic_op(in)) {
      case nir_atomic_op_iadd: op = "add"; break;
      case nir_atomic_op_ior: op = "or"; break;
      case nir_atomic_op_iand: op = "and"; break;
      case nir_atomic_op_ixor: op = "xor"; break;
      case nir_atomic_op_umin: case nir_atomic_op_imin: op = "min"; break;
      case nir_atomic_op_umax: case nir_atomic_op_imax: op = "max"; break;
      case nir_atomic_op_xchg: op = "exchange"; break;
      default: fail("image atomic op");
      }
      bool sgn = ti.type == nir_type_int32;
      if (sgn)
         fail("signed image atomic");
      Value *layer;
      Value *c = coords(&layer);
      Value *v = src(&in->src[3], 0, i32);
      Value *v4v = B.CreateVectorSplat(4, v);
      std::string n = std::string(nir_intrinsic_atomic_op(in) == nir_atomic_op_xchg
                                     ? "air.atomic_exchange_explicit_texture_"
                                     : std::string("air.atomic_fetch_") + op + "_explicit_texture_") +
                      dimsfx + ".u.v4i32";
      /* Apple's frontend: a buffer takes a scalar coordinate and no
       * <2 x i32> argument after it; memory_coherence_device changes
       * neither name nor arguments */
      SmallVector<Value *, 6> a = {t, c};
      if (!buf)
         a.push_back(ConstantAggregateZero::get(FixedVectorType::get(i32, 2)));
      a.append({v4v, ConstantInt::get(i32, 0), ConstantInt::get(i32, ti.access)});
      Value *r = call(n, FixedVectorType::get(i32, 4), a, D_ATOMIC);
      set_def(&in->def, {B.CreateExtractElement(r, (uint64_t)0)});
      break;
   }
   case nir_intrinsic_bindless_image_levels:
      set_def(&in->def, {call("air.get_num_mip_levels_texture_" + dimsfx, i32, {t}, D_TEX_READ)});
      break;
   case nir_intrinsic_bindless_image_fence_kk:
      call("air.fence_texture_" + dimsfx, voidt, {t}, D_ATOMIC);
      break;
   default:
      fail("image intrinsic", nir_intrinsic_infos[in->intrinsic].name);
   }
}


/* The attributes Apple's frontend gives an internal noinline function of
 * the HMMA helpers (math_mode(safe) body) */
static void
hmma_fn_attrs(Function *fn)
{
   fn->setCallingConv(CallingConv::Fast);
   fn->addFnAttr(Attribute::Convergent);
   fn->addFnAttr(Attribute::NoInline);
   fn->addFnAttr(Attribute::NoUnwind);
   fn->addFnAttr(Attribute::WillReturn);
   fn->addFnAttr("approx-func-fp-math", "true");
   fn->addFnAttr("frame-pointer", "all");
   fn->addFnAttr("invariance-late-contract");
   fn->addFnAttr("invariance-late-reassoc");
   fn->addFnAttr("invariance-late-unsafe-fp-math");
   fn->addFnAttr("no-builtins");
   fn->addFnAttr("no-infs-fp-math", "true");
   fn->addFnAttr("no-nans-fp-math", "true");
   fn->addFnAttr("no-signed-zeros-fp-math", "true");
   fn->addFnAttr("no-trapping-math", "true");
   fn->addFnAttr("stack-protector-buffer-size", "8");
}

/* nir_to_msl's kk_hmma_hw_k8/k16 (simdgroup matrix form of the guest's
 * HMMA.F16), as the internal noinline function Apple's frontend makes of it:
 * a thread's two elements of an 8x8 matrix are lanes 0-1 of a <64 x T>. */
Function *
air_emitter::hmma_hw_fn(unsigned k)
{
   Function *&fn = hmma_fns[k == 16];
   if (fn)
      return fn;
   Type *v4i = FixedVectorType::get(i32, 4), *v2i = FixedVectorType::get(i32, 2);
   Type *v2h = FixedVectorType::get(f16, 2), *v2f = FixedVectorType::get(f32, 2);
   Type *m64h = FixedVectorType::get(f16, 64), *m64f = FixedVectorType::get(f32, 64);
   fn = Function::Create(FunctionType::get(v2i, {v4i, v2i, v2i, i32}, false),
                         GlobalValue::InternalLinkage, k == 16 ? "kk_hmma_hw_k16" : "kk_hmma_hw_k8",
                         M.get());
   hmma_fn_attrs(fn);

   IRBuilder<> H(BasicBlock::Create(C, "entry", fn));
   IRBuilder<> *saved = nullptr;
   (void)saved;
   Value *a = fn->getArg(0), *b = fn->getArg(1), *c = fn->getArg(2), *lane = fn->getArg(3);
   auto bit = [&](unsigned sh) { return H.CreateAnd(H.CreateLShr(lane, sh), 1); };
   auto ci = [&](uint64_t v) { return ConstantInt::get(i32, v); };
   Value *row = H.CreateAdd(H.CreateAdd(H.CreateMul(bit(4), ci(4)), H.CreateMul(bit(2), ci(2))), bit(1));
   Value *col = H.CreateAdd(H.CreateMul(bit(3), ci(4)), H.CreateMul(H.CreateAnd(lane, 1), ci(2)));
   Value *perm = H.CreateTrunc(H.CreateAdd(H.CreateMul(ci(4), row), H.CreateUDiv(col, ci(2))), i16);
   Value *inv = H.CreateTrunc(
      H.CreateAdd(H.CreateAdd(H.CreateAdd(H.CreateAdd(H.CreateMul(bit(4), ci(16)), H.CreateMul(bit(1), ci(8))),
                                          H.CreateMul(bit(3), ci(4))),
                              H.CreateMul(bit(2), ci(2))),
                  H.CreateAnd(lane, 1)),
      i16);
   Value *b_src = H.CreateTrunc(H.CreateAdd(H.CreateMul(ci(4), col), H.CreateLShr(row, 1)), i16);
   Value *b_shift = H.CreateMul(ci(16), H.CreateAnd(row, 1));

   Function *shf = decl("air.simd_shuffle.u.i32", i32, {i32, i16}, D_CONVERGENT);
   Function *h2f = decl("air.convert.f.v2f32.f.v2f16", v2f, {v2h}, D_PURE);
   Function *f2h = decl("air.convert.f.v2f16.f.v2f32", v2h, {v2f}, D_PURE);
   Function *mma = decl("air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32", m64f,
                        {m64h, m64h, m64f}, D_CONVERGENT);
   FastMathFlags cf = call_fmf();
   auto fcall = [&](Function *f, ArrayRef<Value *> args) {
      CallInst *r = H.CreateCall(f, args);
      if (isa<FPMathOperator>(r))
         r->setFastMathFlags(cf);
      return (Value *)r;
   };
   SmallVector<int, 64> widen(64, -1);
   widen[0] = 0;
   widen[1] = 1;
   auto shuffle = [&](Value *v, Value *idx) { return H.CreateCall(shf, {v, idx}); };
   auto hmat = [&](Value *bits) {
      return H.CreateShuffleVector(H.CreateBitCast(bits, v2h), PoisonValue::get(v2h), widen);
   };
   auto fmat = [&](Value *bits) {
      return H.CreateShuffleVector(fcall(h2f, {H.CreateBitCast(bits, v2h)}), PoisonValue::get(v2f), widen);
   };
   auto elems = [&](Value *m) { return H.CreateShuffleVector(m, PoisonValue::get(m64f), ArrayRef<int>{0, 1}); };
   auto round = [&](Value *m) {
      Value *r = fcall(h2f, {fcall(f2h, {elems(m)})});
      Value *wide = H.CreateShuffleVector(r, PoisonValue::get(v2f), widen);
      SmallVector<int, 64> merge(64);
      for (int i = 0; i < 64; i++)
         merge[i] = i < 2 ? i : 64 + i;
      return H.CreateShuffleVector(wide, m, merge);
   };
   auto bmat = [&](Value *bv) {
      Value *x = shuffle(bv, b_src), *y = shuffle(bv, H.CreateAdd(b_src, ConstantInt::get(i16, 4)));
      Value *lo = H.CreateAnd(H.CreateLShr(x, b_shift), 65535);
      Value *hi = H.CreateShl(H.CreateAnd(H.CreateLShr(y, b_shift), 65535), 16);
      return hmat(H.CreateOr(lo, hi));
   };
   auto ev = [&](Value *v, unsigned i) { return H.CreateExtractElement(v, (uint64_t)i); };

   Value *d0 = fmat(shuffle(ev(c, 0), perm));
   Value *d1 = fmat(shuffle(ev(c, 1), perm));
   Value *b0 = bmat(ev(b, 0));
   d0 = fcall(mma, {hmat(shuffle(ev(a, 0), perm)), b0, d0});
   d1 = fcall(mma, {hmat(shuffle(ev(a, 1), perm)), b0, d1});
   d0 = round(d0);
   d1 = round(d1);
   if (k == 16) {
      Value *b1 = bmat(ev(b, 1));
      d0 = fcall(mma, {hmat(shuffle(ev(a, 2), perm)), b1, d0});
      d1 = fcall(mma, {hmat(shuffle(ev(a, 3), perm)), b1, d1});
      d0 = round(d0);
      d1 = round(d1);
   }
   Value *r0 = shuffle(H.CreateBitCast(fcall(f2h, {elems(d0)}), i32), inv);
   Value *r1 = shuffle(H.CreateBitCast(fcall(f2h, {elems(d1)}), i32), inv);
   Value *r = H.CreateInsertElement(UndefValue::get(v2i), r0, (uint64_t)0);
   r = H.CreateInsertElement(r, r1, (uint64_t)1);
   H.CreateRet(r);
   return fn;
}

/* The zz_hmma pieces of msl_nir_forward_hmma, as nir_to_msl's kk_hmma_a/b/d
 * and kk_hmma_core(i)_k8/k16: hmma_hw_fn's IR per register. A, B and D
 * conversions are inline, at the main builder. */
Value *
air_emitter::hmma_shuffle(Value *x, Value *lane, nir_intrinsic_op op)
{
   /* The lane's source indices, computed once right after the lane value
    * (it dominates every use) */
   auto it = hmma_lane_idx.find(lane);
   if (it == hmma_lane_idx.end()) {
      IRBuilder<> H(C);
      if (auto *I = dyn_cast<Instruction>(lane)) {
         if (isa<PHINode>(I))
            H.SetInsertPoint(I->getParent(), I->getParent()->getFirstInsertionPt());
         else
            H.SetInsertPoint(I->getParent(), std::next(I->getIterator()));
      } else {
         H.SetInsertPoint(entry, entry->getFirstInsertionPt());
      }
      auto bit = [&](unsigned sh) { return H.CreateAnd(H.CreateLShr(lane, sh), 1); };
      auto ci = [&](uint64_t v) { return ConstantInt::get(i32, v); };
      Value *row = H.CreateAdd(H.CreateAdd(H.CreateMul(bit(4), ci(4)), H.CreateMul(bit(2), ci(2))), bit(1));
      Value *col = H.CreateAdd(H.CreateMul(bit(3), ci(4)), H.CreateMul(H.CreateAnd(lane, 1), ci(2)));
      Value *perm = H.CreateTrunc(H.CreateAdd(H.CreateMul(ci(4), row), H.CreateUDiv(col, ci(2))), i16);
      Value *inv = H.CreateTrunc(
         H.CreateAdd(H.CreateAdd(H.CreateAdd(H.CreateAdd(H.CreateMul(bit(4), ci(16)), H.CreateMul(bit(1), ci(8))),
                                             H.CreateMul(bit(3), ci(4))),
                                 H.CreateMul(bit(2), ci(2))),
                     H.CreateAnd(lane, 1)),
         i16);
      Value *b_src = H.CreateTrunc(H.CreateAdd(H.CreateMul(ci(4), col), H.CreateLShr(row, 1)), i16);
      Value *b_shift = H.CreateMul(ci(16), H.CreateAnd(row, 1));
      it = hmma_lane_idx.emplace(lane, std::array<Value *, 4>{perm, inv, b_src, b_shift}).first;
   }
   Value *perm = it->second[0], *inv = it->second[1], *b_src = it->second[2], *b_shift = it->second[3];
   Function *shf = decl("air.simd_shuffle.u.i32", i32, {i32, i16}, D_CONVERGENT);
   if (op == nir_intrinsic_zz_hmma_a_kk)
      return B.CreateCall(shf, {x, perm});
   if (op == nir_intrinsic_zz_hmma_d_kk)
      return B.CreateCall(shf, {x, inv});
   Value *lo = B.CreateCall(shf, {x, b_src});
   Value *hi = B.CreateCall(shf, {x, B.CreateAdd(b_src, ConstantInt::get(i16, 4))});
   return B.CreateOr(B.CreateAnd(B.CreateLShr(lo, b_shift), 65535),
                     B.CreateShl(B.CreateAnd(B.CreateLShr(hi, b_shift), 65535), 16));
}

/* One D tile from matrix registers: per K = 8 step an MMA, rounded to f16 */
Value *
air_emitter::hmma_core(IRBuilder<> &H, ArrayRef<Value *> a, ArrayRef<Value *> b, Value *c)
{
   Type *v2h = FixedVectorType::get(f16, 2), *v2f = FixedVectorType::get(f32, 2);
   Type *m64h = FixedVectorType::get(f16, 64), *m64f = FixedVectorType::get(f32, 64);
   Function *h2f = decl("air.convert.f.v2f32.f.v2f16", v2f, {v2h}, D_PURE);
   Function *f2h = decl("air.convert.f.v2f16.f.v2f32", v2h, {v2f}, D_PURE);
   Function *mma = decl("air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32", m64f,
                        {m64h, m64h, m64f}, D_CONVERGENT);
   FastMathFlags cf = call_fmf();
   auto fcall = [&](Function *f, ArrayRef<Value *> args) {
      CallInst *r = H.CreateCall(f, args);
      if (isa<FPMathOperator>(r))
         r->setFastMathFlags(cf);
      return (Value *)r;
   };
   SmallVector<int, 64> widen(64, -1);
   widen[0] = 0;
   widen[1] = 1;
   auto hmat = [&](Value *bits) {
      return H.CreateShuffleVector(H.CreateBitCast(bits, v2h), PoisonValue::get(v2h), widen);
   };
   auto elems = [&](Value *m) { return H.CreateShuffleVector(m, PoisonValue::get(m64f), ArrayRef<int>{0, 1}); };
   auto round = [&](Value *m) {
      Value *r = fcall(h2f, {fcall(f2h, {elems(m)})});
      Value *wide = H.CreateShuffleVector(r, PoisonValue::get(v2f), widen);
      SmallVector<int, 64> merge(64);
      for (int i = 0; i < 64; i++)
         merge[i] = i < 2 ? i : 64 + i;
      return H.CreateShuffleVector(wide, m, merge);
   };
   Value *d = H.CreateShuffleVector(fcall(h2f, {H.CreateBitCast(c, v2h)}), PoisonValue::get(v2f), widen);
   for (unsigned k = 0; k < a.size(); k++)
      d = round(fcall(mma, {hmat(a[k]), hmat(b[k]), d}));
   return H.CreateBitCast(fcall(f2h, {elems(d)}), i32);
}

Function *
air_emitter::hmma_core_fn(unsigned steps)
{
   Function *&fn = hmma_core_fns[steps == 2];
   if (fn)
      return fn;
   SmallVector<Type *, 5> args(2 * steps + 1, i32);
   fn = Function::Create(FunctionType::get(i32, args, false), GlobalValue::InternalLinkage,
                         steps == 2 ? "kk_hmma_core_k16" : "kk_hmma_core_k8", M.get());
   hmma_fn_attrs(fn);
   IRBuilder<> H(BasicBlock::Create(C, "entry", fn));
   SmallVector<Value *, 2> a, b;
   for (unsigned k = 0; k < steps; k++) {
      a.push_back(fn->getArg(k));
      b.push_back(fn->getArg(steps + k));
   }
   H.CreateRet(hmma_core(H, a, b, fn->getArg(2 * steps)));
   return fn;
}

/* Both D tiles of one call: (A row 0 step 0, row 1 step 0, row 0 step 1,
 * row 1 step 1, B step 0, step 1, C row 0, row 1) -> <2 x i32> */
Function *
air_emitter::hmma_core2_fn(unsigned steps)
{
   Function *&fn = hmma_core2_fns[steps == 2];
   if (fn)
      return fn;
   Type *v2i = FixedVectorType::get(i32, 2);
   SmallVector<Type *, 8> args(8, i32);
   fn = Function::Create(FunctionType::get(v2i, args, false), GlobalValue::InternalLinkage,
                         steps == 2 ? "kk_hmma_core2_k16" : "kk_hmma_core2_k8", M.get());
   hmma_fn_attrs(fn);
   IRBuilder<> H(BasicBlock::Create(C, "entry", fn));
   Value *r = UndefValue::get(v2i);
   for (unsigned t = 0; t < 2; t++) {
      Value *a[2] = {fn->getArg(t), fn->getArg(2 + t)}, *b[2] = {fn->getArg(4), fn->getArg(5)};
      r = H.CreateInsertElement(r, hmma_core(H, ArrayRef<Value *>(a, steps), ArrayRef<Value *>(b, steps),
                                             fn->getArg(6 + t)),
                                (uint64_t)t);
   }
   H.CreateRet(r);
   return fn;
}

/* --- intrinsics --- */

void
air_emitter::emit_intrinsic(nir_intrinsic_instr *in)
{
   switch (in->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_layer_id:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_amplification_id_kk: {
      /* gl_BaryCoord: nir_gather_info's system value of it (nir_to_msl
       * declares only the perspective one) */
      gl_system_value sv = in->intrinsic == nir_intrinsic_load_barycentric_coord_pixel
                              ? SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD
                              : nir_system_value_from_intrinsic(in->intrinsic);
      if (in->intrinsic == nir_intrinsic_load_barycentric_coord_pixel &&
          nir_intrinsic_interp_mode(in) == INTERP_MODE_NOPERSPECTIVE)
         fail("linear barycentric coordinates");
      Value *v = sysvals[sv];
      if (!v)
         fail("system value not declared", nir_intrinsic_infos[in->intrinsic].name);
      if (in->def.bit_size != (v->getType() == i1 ? 1u : 32u))
         fail("system value bit size");
      SmallVector<Value *, 3> out;
      if (v->getType()->isVectorTy()) {
         for (unsigned c = 0; c < in->def.num_components; c++)
            out.push_back(B.CreateExtractElement(v, (uint64_t)c));
      } else {
         out.push_back(v);
      }
      set_def(&in->def, out);
      break;
   }
   case nir_intrinsic_load_buffer_ptr_kk:
      if (nir_intrinsic_binding(in) != 0)
         fail("buffer binding");
      set_def(&in->def, {root_int});
      break;
   case nir_intrinsic_load_ro_sink_address_poly:
      set_def(&in->def, {ConstantInt::get(int_t(in->def.bit_size), 0)});
      break;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_offset: {
      unsigned bits = in->def.bit_size;
      if (bits == 1)
         fail("bool load");
      Type *t = int_t(bits);
      Value *base = src(&in->src[0], 0, i64);
      if (in->intrinsic == nir_intrinsic_load_global_constant_offset)
         base = B.CreateAdd(base, B.CreateZExt(src(&in->src[1], 0, int_t(in->src[1].ssa->bit_size)), i64));
      unsigned access = in->intrinsic == nir_intrinsic_load_global ? nir_intrinsic_access(in) : 0;
      SmallVector<Value *, 4> out;
      if (in->intrinsic == nir_intrinsic_load_global && (access & ACCESS_ATOMIC)) {
         if (in->def.num_components != 1 || bits != 32)
            fail("atomic load");
         Value *p = gptr(base, i32, 1);
         out.push_back(call("air.atomic.global.load.i32", i32,
                            {p, ConstantInt::get(i32, 0), ConstantInt::get(i32, 2),
                             ConstantInt::get(i32, 0),
                             ConstantInt::getBool(C, qualifier(access) >= 2)},
                            D_ATOMIC));
      } else {
         for (unsigned c = 0; c < in->def.num_components; c++) {
            Value *a = c ? B.CreateAdd(base, ConstantInt::get(i64, c * bits / 8)) : base;
            if (in->intrinsic == nir_intrinsic_load_global) {
               out.push_back(global_load(a, t, access));
            } else {
               LoadInst *l = B.CreateLoad(t, gptr(a, t, 2));
               l->setAlignment(Align(bits / 8));
               out.push_back(l);
            }
         }
      }
      set_def(&in->def, out);
      break;
   }
   case nir_intrinsic_load_global_constant_bounded: {
      unsigned bits = in->def.bit_size;
      Type *t = int_t(bits);
      Type *ot = int_t(in->src[1].ssa->bit_size);
      Value *off = src(&in->src[1], 0, ot);
      Value *cond = B.CreateICmpULT(off, src(&in->src[2], 0, ot));
      BasicBlock *cur = B.GetInsertBlock();
      BasicBlock *ld = BasicBlock::Create(C, "bounded", F);
      BasicBlock *join = BasicBlock::Create(C, "bjoin", F);
      B.CreateCondBr(cond, ld, join);
      B.SetInsertPoint(ld);
      Value *base = B.CreateAdd(src(&in->src[0], 0, i64), B.CreateZExt(off, i64));
      SmallVector<Value *, 4> vals;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         Value *a = c ? B.CreateAdd(base, ConstantInt::get(i64, c * bits / 8)) : base;
         LoadInst *l = B.CreateLoad(t, gptr(a, t, 2));
         l->setAlignment(Align(bits / 8));
         vals.push_back(l);
      }
      B.CreateBr(join);
      B.SetInsertPoint(join);
      SmallVector<Value *, 4> out;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         PHINode *p = B.CreatePHI(t, 2);
         p->addIncoming(vals[c], ld);
         p->addIncoming(ConstantInt::get(t, 0), cur);
         out.push_back(p);
      }
      set_def(&in->def, out);
      break;
   }
   case nir_intrinsic_store_global: {
      unsigned access = nir_intrinsic_access(in);
      unsigned bits = in->src[0].ssa->bit_size;
      if (bits == 1)
         fail("bool store");
      Type *t = int_t(bits);
      Value *base = src(&in->src[1], 0, i64);
      if (access & ACCESS_ATOMIC) {
         if (in->src[0].ssa->num_components != 1 || bits != 32)
            fail("atomic store");
         call("air.atomic.global.store.i32", voidt,
              {gptr(base, i32, 1), src(&in->src[0], 0, i32), ConstantInt::get(i32, 0),
               ConstantInt::get(i32, 2), ConstantInt::get(i32, 0),
               ConstantInt::getBool(C, qualifier(access) >= 2)},
              D_ATOMIC);
         break;
      }
      unsigned wm = nir_intrinsic_write_mask(in);
      for (unsigned c = 0; c < in->src[0].ssa->num_components; c++) {
         if (!(wm & (1u << c)))
            continue;
         Value *a = c ? B.CreateAdd(base, ConstantInt::get(i64, c * bits / 8)) : base;
         global_store(a, src(&in->src[0], c, t), access);
      }
      break;
   }
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_load_constant: {
      bool store = in->intrinsic == nir_intrinsic_store_shared ||
                   in->intrinsic == nir_intrinsic_store_scratch;
      bool sh = in->intrinsic == nir_intrinsic_load_shared || in->intrinsic == nir_intrinsic_store_shared;
      bool cst = in->intrinsic == nir_intrinsic_load_constant;
      nir_src *offs = &in->src[store ? 1 : 0];
      unsigned bits = store ? in->src[0].ssa->bit_size : in->def.bit_size;
      unsigned n = store ? in->src[0].ssa->num_components : in->def.num_components;
      if (bits == 1)
         fail("bool memory");
      Type *t = int_t(bits);
      if (offs->ssa->bit_size != 32 && offs->ssa->bit_size != 64)
         fail("offset bit size", std::to_string(offs->ssa->bit_size));
      Type *ot = int_t(offs->ssa->bit_size);
      Value *off = src(offs, 0, ot);
      unsigned base = (sh || cst) ? nir_intrinsic_base(in) : 0;
      if (base)
         off = B.CreateAdd(ConstantInt::get(ot, base), off);
      Value *mem;
      unsigned as;
      if (sh) {
         if (!shared)
            fail("shared without size");
         mem = shared;
         as = 3;
      } else if (cst) {
         if (!cdata)
            fail("constant data without data");
         mem = cdata;
         as = 2;
      } else {
         if (!scratch)
            fail("scratch without size");
         mem = scratch;
         as = 0;
      }
      Value *bp = B.CreateBitCast(mem, PointerType::get(i8, as));
      Value *p = B.CreateInBoundsGEP(i8, bp, B.CreateZExtOrTrunc(off, i64));
      unsigned align = nir_intrinsic_align(in);
      align = MIN2(align, bits / 8 * (n == 3 ? 1 : n));
      if (store) {
         unsigned wm = nir_intrinsic_write_mask(in);
         for (unsigned c = 0; c < n; c++) {
            if (!(wm & (1u << c)))
               continue;
            Value *pc = c ? B.CreateConstInBoundsGEP1_64(i8, p, c * bits / 8) : p;
            StoreInst *st = B.CreateStore(src(&in->src[0], c, t),
                                          B.CreateBitCast(pc, PointerType::get(t, as)));
            st->setAlignment(Align(MIN2(nir_intrinsic_align(in), bits / 8)));
         }
      } else {
         SmallVector<Value *, 4> out;
         if (n > 1 && n != 3 && sh) {
            Type *vt = FixedVectorType::get(t, n);
            LoadInst *l = B.CreateLoad(vt, B.CreateBitCast(p, PointerType::get(vt, as)));
            l->setAlignment(Align(align));
            for (unsigned c = 0; c < n; c++)
               out.push_back(B.CreateExtractElement(l, (uint64_t)c));
         } else {
            for (unsigned c = 0; c < n; c++) {
               Value *pc = c ? B.CreateConstInBoundsGEP1_64(i8, p, c * bits / 8) : p;
               LoadInst *l = B.CreateLoad(t, B.CreateBitCast(pc, PointerType::get(t, as)));
               l->setAlignment(Align(MIN2(nir_intrinsic_align(in), bits / 8)));
               out.push_back(l);
            }
         }
         set_def(&in->def, out);
      }
      break;
   }
   case nir_intrinsic_load_constant_agx: {
      unsigned bits = in->def.bit_size;
      Type *t = int_t(bits);
      Value *idx = B.CreateZExt(src(&in->src[1], 0, int_t(in->src[1].ssa->bit_size)), i64);
      Value *base = B.CreateAdd(src(&in->src[0], 0, i64), B.CreateMul(idx, ConstantInt::get(i64, bits / 8)));
      SmallVector<Value *, 4> out;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         Value *a = c ? B.CreateAdd(base, ConstantInt::get(i64, c * bits / 8)) : base;
         LoadInst *l = B.CreateLoad(t, gptr(a, t, 2));
         l->setAlignment(Align(bits / 8));
         out.push_back(l);
      }
      set_def(&in->def, out);
      break;
   }
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
      emit_atomic(in, false);
      break;
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      if (!shared)
         fail("shared without size");
      emit_atomic(in, true);
      break;
   case nir_intrinsic_barrier:
      emit_barrier(in);
      break;
   case nir_intrinsic_load_texture_handle_kk:
   case nir_intrinsic_load_depth_texture_kk: {
      tex_info ti = {};
      ti.dim = nir_intrinsic_image_dim(in);
      ti.array = nir_intrinsic_image_array(in);
      ti.depth = in->intrinsic == nir_intrinsic_load_depth_texture_kk;
      if (ti.depth) {
         ti.type = nir_type_float32;
         ti.access = 0;
      } else {
         ti.type = nir_intrinsic_dest_type(in);
         switch (nir_intrinsic_flags(in)) {
         case MSL_ACCESS_READ: ti.access = 1; break;
         case MSL_ACCESS_WRITE: ti.access = 2; break;
         case MSL_ACCESS_READ_WRITE: ti.access = 3; ti.coherent = true; break;
         default: ti.access = 0; break;
         }
         if (nir_intrinsic_access(in) & ACCESS_COHERENT)
            ti.coherent = true;
         if (ti.coherent && ti.access != 3)
            fail("coherent texture access");
      }
      tex_elem(ti);
      texinfo[&in->def] = ti;
      Value *raw = B.CreateLoad(i64, gptr(src(&in->src[0], 0, i64), i64, 2));
      cast<LoadInst>(raw)->setAlignment(Align(8));
      set_def(&in->def, {B.CreateIntToPtr(raw, PointerType::get(tex_struct(ti), 1))});
      break;
   }
   case nir_intrinsic_load_sampler_handle_kk: {
      Value *idx = B.CreateZExt(src(&in->src[0], 0, int_t(in->src[0].ssa->bit_size)), i64);
      Value *p = B.CreateInBoundsGEP(stab_t, stab,
                                     {ConstantInt::get(i32, 0), ConstantInt::get(i32, 0), idx,
                                      ConstantInt::get(i32, 0)});
      LoadInst *l = B.CreateLoad(PointerType::get(sampler_t, 2), p);
      l->setAlignment(Align(8));
      set_def(&in->def, {l});
      break;
   }
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_fence_kk:
      emit_image(in);
      break;
   case nir_intrinsic_ballot:
   case nir_intrinsic_elect:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_quad_vote_all:
   case nir_intrinsic_quad_vote_any:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_reduce:
      emit_subgroup(in);
      break;
   case nir_intrinsic_hmma_f16_kk: {
      unsigned k = nir_intrinsic_base(in);
      if (!nir_intrinsic_flags(in) || (k != 8 && k != 16))
         fail("hmma form");
      if (in->src[0].ssa->bit_size != 32 || in->src[0].ssa->num_components != 4 ||
          in->src[1].ssa->num_components != 2 || in->src[2].ssa->num_components != 2)
         fail("hmma operands");
      Function *fn = hmma_hw_fn(k);
      CallInst *r = B.CreateCall(fn, {vec(&in->src[0], 4, i32), vec(&in->src[1], 2, i32),
                                      vec(&in->src[2], 2, i32), src(&in->src[3], 0, i32)});
      r->setCallingConv(CallingConv::Fast);
      set_def(&in->def, {B.CreateExtractElement(r, (uint64_t)0), B.CreateExtractElement(r, (uint64_t)1)});
      break;
   }
   case nir_intrinsic_zz_hmma_a_kk:
   case nir_intrinsic_zz_hmma_b_kk:
   case nir_intrinsic_zz_hmma_d_kk:
      set_def(&in->def, {hmma_shuffle(src(&in->src[0], 0, i32), src(&in->src[1], 0, i32), in->intrinsic)});
      break;
   case nir_intrinsic_zz_hmma_core_kk: {
      const unsigned steps = in->num_components;
      if (steps != 1 && steps != 2)
         fail("hmma core form");
      SmallVector<Value *, 5> ops;
      for (unsigned s = 0; s < 2; s++) {
         for (unsigned k = 0; k < steps; k++)
            ops.push_back(src(&in->src[s], k, i32));
      }
      ops.push_back(src(&in->src[2], 0, i32));
      Value *r;
      if (nir_intrinsic_flags(in)) {
         r = hmma_core(B, ArrayRef<Value *>(ops).slice(0, steps), ArrayRef<Value *>(ops).slice(steps, steps),
                       ops[2 * steps]);
      } else {
         CallInst *call = B.CreateCall(hmma_core_fn(steps), ops);
         call->setCallingConv(CallingConv::Fast);
         r = call;
      }
      set_def(&in->def, {r});
      break;
   }
   case nir_intrinsic_zz_hmma_core2_kk: {
      const unsigned k = nir_intrinsic_base(in);
      if (k != 8 && k != 16)
         fail("hmma core form");
      SmallVector<Value *, 8> ops;
      for (unsigned s = 0; s < 3; s++) {
         for (unsigned i = 0; i < (s ? 2u : 4u); i++)
            ops.push_back(src(&in->src[s], i, i32));
      }
      CallInst *call = B.CreateCall(hmma_core2_fn(k / 8), ops);
      call->setCallingConv(CallingConv::Fast);
      set_def(&in->def, {B.CreateExtractElement(call, (uint64_t)0), B.CreateExtractElement(call, (uint64_t)1)});
      break;
   }
   case nir_intrinsic_printf_abort: {
      if (gfx)
         B.CreateBr(exit_block());
      else
         B.CreateRetVoid();
      BasicBlock *dead = BasicBlock::Create(C, "after_abort", F);
      B.SetInsertPoint(dead);
      break;
   }
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_per_primitive_input:
   case nir_intrinsic_load_output:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_clip_distance_kk:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id:
      if (!gfx)
         fail("intrinsic", nir_intrinsic_infos[in->intrinsic].name);
      emit_io(in);
      break;
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output:
   case nir_intrinsic_set_vertex_and_primitive_count:
   case nir_intrinsic_mesh_epilogue_kk:
   case nir_intrinsic_launch_mesh_workgroups:
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_store_task_payload:
      if (!mesh && !task)
         fail("intrinsic", nir_intrinsic_infos[in->intrinsic].name);
      emit_mesh(in);
      break;
   case nir_intrinsic_load_per_draw_ptr_kk:
      if (!per_draw)
         fail("per draw data");
      set_def(&in->def, {per_draw});
      break;
   /* Only what they tell about interpolation: no code */
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
      break;
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      if (nir->info.stage != MESA_SHADER_FRAGMENT)
         fail("intrinsic", nir_intrinsic_infos[in->intrinsic].name);
      emit_discard(in);
      break;
   default:
      fail("intrinsic", nir_intrinsic_infos[in->intrinsic].name);
   }
}

/* The AIR type suffix of a value type: f32, v4f32, i32, v2f16 */
static std::string
air_sfx(Type *t)
{
   std::string n;
   Type *e = t;
   if (auto *vt = dyn_cast<FixedVectorType>(t)) {
      n = "v" + std::to_string(vt->getNumElements());
      e = vt->getElementType();
   }
   if (e->isFloatTy())
      return n + "f32";
   if (e->isHalfTy())
      return n + "f16";
   return n + "i" + std::to_string(e->getPrimitiveSizeInBits());
}

/* out.member = v (comp < 0) or out.member[comp] = v */
void
air_emitter::store_member(io_member &m, int comp, Value *v)
{
   if (comp < 0 || m.comps == 1) {
      B.CreateStore(v, m.slot);
      return;
   }
   if (m.comps == 0) {
      Value *p = B.CreateConstInBoundsGEP2_32(m.ty, m.slot, 0, comp);
      B.CreateStore(v, p);
      return;
   }
   Value *cur = B.CreateLoad(m.ty, m.slot);
   B.CreateStore(B.CreateInsertElement(cur, v, (uint64_t)comp), m.slot);
}

Value *
air_emitter::load_member(io_member &m)
{
   return B.CreateLoad(m.ty, m.slot);
}

void
air_emitter::emit_io(nir_intrinsic_instr *in)
{
   auto comps_of = [&](Value *v, unsigned first, unsigned n) {
      SmallVector<Value *, 4> out;
      if (!v->getType()->isVectorTy()) {
         if (first != 0 || n != 1)
            fail("io components");
         out.push_back(v);
      } else {
         for (unsigned c = 0; c < n; c++)
            out.push_back(B.CreateExtractElement(v, (uint64_t)(first + c)));
      }
      return out;
   };
   switch (in->intrinsic) {
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id: {
      Value *id = in->intrinsic == nir_intrinsic_load_sample_pos
                     ? sysvals[SYSTEM_VALUE_SAMPLE_ID]
                     : src(&in->src[0], 0, i32);
      if (!id)
         fail("sample id");
      Value *p = call("air.get_sample_position.v2f32", FixedVectorType::get(f32, 2),
                      {id, ConstantInt::get(i32, 0)}, D_PURE, call_fmf());
      set_def(&in->def, comps_of(p, 0, in->def.num_components));
      break;
   }
   case nir_intrinsic_store_output: {
      if (!nir_src_is_const(in->src[1]))
         fail("indirect output");
      nir_io_semantics io = nir_intrinsic_io_semantics(in);
      unsigned loc = io.location + nir_src_as_uint(in->src[1]);
      unsigned comp = nir_intrinsic_component(in), wm = nir_intrinsic_write_mask(in);
      bool user, sc;
      slot_name(loc, &user, &sc);
      if (nir->info.stage != MESA_SHADER_VERTEX)
         sc = false;
      auto it = out_of.find(loc * 4 + (sc ? comp : 0));
      if (it == out_of.end())
         fail("output not declared", std::to_string(loc));
      io_member &m = outs[it->second];
      if (in->src[0].ssa->bit_size != m.elem->getPrimitiveSizeInBits())
         fail("output bit size");
      /* nir_to_msl: out.m = src.<mask> for one-component members, else
       * out.m.<component + mask bits> = src.<mask bits> */
      if (sc || m.comps == 1) {
         if (util_bitcount(wm) != 1)
            fail("scalar output write mask");
         store_member(m, -1, src(&in->src[0], ffs(wm) - 1, m.elem));
      } else {
         u_foreach_bit(i, wm) {
            if (comp + i >= m.comps)
               fail("output component");
            store_member(m, comp + i, src(&in->src[0], i, m.elem));
         }
      }
      break;
   }
   case nir_intrinsic_store_clip_distance_kk: {
      if (clip_out < 0 || nir_intrinsic_base(in) >= nir->info.clip_distance_array_size)
         fail("clip distance");
      store_member(outs[clip_out], nir_intrinsic_base(in), src(&in->src[0], 0, f32));
      break;
   }
   case nir_intrinsic_load_output: {
      if (!nir_src_is_const(in->src[0]) || nir_src_as_uint(in->src[0]) != 0)
         fail("indirect output load");
      nir_io_semantics io = nir_intrinsic_io_semantics(in);
      unsigned loc = io.location;
      Value *v;
      io_member *m;
      auto o = out_of.find(loc * 4);
      if (nir->info.outputs_written & BITFIELD64_BIT(loc)) {
         if (o == out_of.end())
            fail("output not declared");
         m = &outs[o->second];
         v = load_member(*m);
      } else {
         auto f = fbin_of.find(loc);
         if (f == fbin_of.end())
            fail("output input not declared");
         m = &ins[f->second];
         v = m->arg;
      }
      SmallVector<Value *, 4> c = comps_of(v, 0, m->comps);
      if (loc >= FRAG_RESULT_DATA0 && loc <= FRAG_RESULT_DATA7) {
         /* nir_to_msl pads to 4 components with 0, 0, 0, 1 of the type */
         nir_alu_type t = nir_intrinsic_dest_type(in);
         const bool flt = nir_alu_type_get_base_type(t) == nir_type_float;
         /* The member's type comes from the stores, which may differ in
          * class (kk's output format forcing): that reinterpretation is
          * left to MSL */
         if (flt != m->elem->isFloatingPointTy())
            fail("output load type class");
         Constant *one;
         if (flt)
            one = ConstantFP::get(m->elem, 1.0);
         else
            one = ConstantInt::get(m->elem, 1);
         while (c.size() < 4)
            c.push_back(c.size() == 3 ? one : Constant::getNullValue(m->elem));
      }
      if (in->def.num_components > c.size() || in->def.bit_size != m->elem->getPrimitiveSizeInBits())
         fail("output load components");
      c.resize(in->def.num_components);
      set_def(&in->def, c);
      break;
   }
   default: {
      /* load_input, load_interpolated_input, load_per_primitive_input */
      nir_src *off = &in->src[in->intrinsic == nir_intrinsic_load_interpolated_input ? 1 : 0];
      if (!nir_src_is_const(*off))
         fail("indirect input");
      nir_io_semantics io = nir_intrinsic_io_semantics(in);
      unsigned loc = io.location + nir_src_as_uint(*off);
      unsigned comp = nir_intrinsic_component(in), n = in->def.num_components;
      bool user, sc;
      slot_name(loc, &user, &sc);
      auto it = in_of.find(loc * 4 + (sc ? comp : 0));
      if (it == in_of.end())
         fail("input not declared", std::to_string(loc));
      io_member &m = ins[it->second];
      if (in->def.bit_size != m.elem->getPrimitiveSizeInBits())
         fail("input bit size");
      Value *v = m.arg;
      if (m.form == io_member::VERTEX_VALUE) {
         std::string sg;
         nir_alu_type t = (nir_alu_type)io_in[loc].type;
         if (nir_alu_type_get_base_type(t) == nir_type_uint)
            sg = ".u";
         else if (nir_alu_type_get_base_type(t) == nir_type_int)
            sg = ".s";
         v = call("air.get_vertex_value" + sg + "." + air_sfx(m.ty), m.ty,
                  {m.arg, ConstantInt::get(i32, opts.flat_vertex == 1 ? 1 : 2)}, D_TEX_READ,
                  m.elem->isFloatingPointTy() ? call_fmf() : FastMathFlags());
      } else if (m.form == io_member::INTERPOLANT) {
         if (in->intrinsic != nir_intrinsic_load_interpolated_input)
            fail("interpolant load");
         nir_intrinsic_instr *bary = nir_src_as_intrinsic(in->src[0]);
         if (!bary)
            fail("barycentric source");
         const char *persp = io_in[loc].interpolation == INTERP_MODE_NOPERSPECTIVE ? "no_perspective"
                                                                                : "perspective";
         std::string sfx = std::string("_") + persp + "." + air_sfx(m.ty);
         switch (bary->intrinsic) {
         case nir_intrinsic_load_barycentric_pixel:
            v = call("air.interpolate_center" + sfx, m.ty, {m.arg}, D_TEX_READ, call_fmf());
            break;
         case nir_intrinsic_load_barycentric_centroid:
            v = call("air.interpolate_centroid" + sfx, m.ty, {m.arg}, D_TEX_READ, call_fmf());
            break;
         case nir_intrinsic_load_barycentric_at_sample:
            v = call("air.interpolate_sample" + sfx, m.ty, {m.arg, src(&bary->src[0], 0, i32)},
                     D_TEX_READ, call_fmf());
            break;
         case nir_intrinsic_load_barycentric_at_offset: {
            /* + 0.5f: Metal's offsets are from the pixel's corner */
            Value *o = vec(&bary->src[0], 2, f32);
            o = with_fmf(B.CreateFAdd(o, ConstantFP::get(FixedVectorType::get(f32, 2), 0.5)),
                         fmf(FP_DEFAULT));
            v = call("air.interpolate_offset" + sfx, m.ty, {m.arg, o}, D_TEX_READ, call_fmf());
            break;
         }
         default:
            fail("barycentric", nir_intrinsic_infos[bary->intrinsic].name);
         }
      }
      if (sc) {
         if (n != 1)
            fail("scalar input components");
         set_def(&in->def, {v});
      } else if (n < m.comps) {
         set_def(&in->def, comps_of(v, comp, n));
      } else {
         set_def(&in->def, comps_of(v, 0, n));
      }
      break;
   }
   }
}

/* Fragment-only: discard, helper lanes, derivatives */
void
air_emitter::emit_discard(nir_intrinsic_instr *in)
{
   auto discard = [&]() { call("air.discard_fragment", voidt, {}, D_ATOMIC); };
   auto terminate = [&]() {
      discard();
      /* return {}; */
      if (!zero_bb) {
         zero_bb = BasicBlock::Create(C, "terminate", F);
         IRBuilder<> ZB(zero_bb);
         if (ret_t == voidt)
            ZB.CreateRetVoid();
         else
            ZB.CreateRet(Constant::getNullValue(ret_t));
      }
      B.CreateBr(zero_bb);
      B.SetInsertPoint(BasicBlock::Create(C, "after_terminate", F));
   };
   switch (in->intrinsic) {
   case nir_intrinsic_demote:
      discard();
      break;
   case nir_intrinsic_terminate:
      terminate();
      break;
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate_if: {
      BasicBlock *then = BasicBlock::Create(C, "discard", F);
      BasicBlock *join = BasicBlock::Create(C, "discard_join", F);
      B.CreateCondBr(src(&in->src[0], 0, i1), then, join);
      B.SetInsertPoint(then);
      if (in->intrinsic == nir_intrinsic_demote_if) {
         discard();
         B.CreateBr(join);
      } else {
         terminate();
         B.CreateBr(join); /* unreachable block after the terminate */
      }
      B.SetInsertPoint(join);
      break;
   }
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
      set_def(&in->def, {call("air.simd_is_helper_thread", i1, {}, D_CONVERGENT)});
      break;
   default: {
      const bool x = in->intrinsic == nir_intrinsic_ddx || in->intrinsic == nir_intrinsic_ddx_coarse ||
                     in->intrinsic == nir_intrinsic_ddx_fine;
      unsigned n = in->def.num_components;
      Type *et = flt_t(in->def.bit_size);
      Value *v = vec(&in->src[0], n, et);
      Type *vt = v->getType();
      Value *r = call(std::string(x ? "air.dfdx." : "air.dfdy.") + air_sfx(vt), vt, {v},
                      D_CONVERGENT, call_fmf());
      SmallVector<Value *, 4> out;
      if (n == 1)
         out.push_back(r);
      else
         for (unsigned c = 0; c < n; c++)
            out.push_back(B.CreateExtractElement(r, (uint64_t)c));
      set_def(&in->def, out);
      break;
   }
   }
}

/* --- ALU --- */

void
air_emitter::emit_load_const(nir_load_const_instr *lc)
{
   SmallVector<Value *, 4> out;
   for (unsigned c = 0; c < lc->def.num_components; c++) {
      uint64_t v;
      switch (lc->def.bit_size) {
      case 1: v = lc->value[c].b; break;
      case 8: v = lc->value[c].u8; break;
      case 16: v = lc->value[c].u16; break;
      case 32: v = lc->value[c].u32; break;
      default: v = lc->value[c].u64; break;
      }
      out.push_back(ConstantInt::get(int_t(lc->def.bit_size), v));
   }
   set_def(&lc->def, out);
}

static bool
alu_has_const_src(const nir_alu_instr *instr, unsigned count)
{
   for (unsigned i = 0; i < count; i++)
      if (nir_src_is_const(instr->src[i].src))
         return true;
   return false;
}

void
air_emitter::emit_alu(nir_alu_instr *alu)
{
   fp_mode m = alu_mode(alu);
   const nir_op_info *info = &nir_op_infos[alu->op];
   SmallVector<Value *, 4> out;

   bool vecop = alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4 ||
                alu->op == nir_op_vec5 || alu->op == nir_op_vec8 || alu->op == nir_op_vec16;
   if (info->output_size > 1 || vecop) {
      /* Vector-producing (unpack, vecN) ops */
      Value *r;
      Value *x = nullptr;
      if (!vecop)
         x = alu_src(alu, 0, 0, i32);
      switch (alu->op) {
      case nir_op_unpack_unorm_4x8:
         r = call("air.unpack.unorm4x8.v4f32", FixedVectorType::get(f32, 4), {x}, D_PURE, call_fmf());
         break;
      case nir_op_unpack_snorm_4x8:
         r = call("air.unpack.snorm4x8.v4f32", FixedVectorType::get(f32, 4), {x}, D_PURE, call_fmf());
         break;
      case nir_op_unpack_unorm_2x16:
         r = call("air.unpack.unorm2x16.v2f32", FixedVectorType::get(f32, 2), {x}, D_PURE, call_fmf());
         break;
      case nir_op_unpack_snorm_2x16:
         r = call("air.unpack.snorm2x16.v2f32", FixedVectorType::get(f32, 2), {x}, D_PURE, call_fmf());
         break;
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_vec5:
      case nir_op_vec8:
      case nir_op_vec16:
         for (unsigned c = 0; c < alu->def.num_components; c++)
            out.push_back(alu_src(alu, c, 0, nullptr));
         set_def(&alu->def, out);
         return;
      default:
         fail("alu", info->name);
      }
      for (unsigned c = 0; c < alu->def.num_components; c++)
         out.push_back(B.CreateExtractElement(r, (uint64_t)c));
      set_def(&alu->def, out);
      return;
   }

   for (unsigned c = 0; c < alu->def.num_components; c++)
      out.push_back(emit_alu_comp(alu, c, m));
   set_def(&alu->def, out);
}

Value *
air_emitter::emit_alu_comp(nir_alu_instr *alu, unsigned c, fp_mode m)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   unsigned dbits = alu->def.bit_size;
   unsigned sbits = alu->src[0].src.ssa->bit_size;
   FastMathFlags F_ = fmf(m);
   FastMathFlags CF = call_fmf();
   auto I = [&](unsigned i) { return alu_src(alu, i, c, int_t(alu->src[i].src.ssa->bit_size)); };
   auto Fl = [&](unsigned i) { return alu_src(alu, i, c, flt_t(alu->src[i].src.ssa->bit_size)); };
   auto precise = [&]() {
      return dbits == 32 && (nir_alu_instr_is_inf_preserve(alu) || nir_alu_instr_is_nan_preserve(alu));
   };
   /* fp32 functions: fast_ unless precise::; fp16 has no fast variants */
   auto mathname = [&](const char *n) {
      std::string t = dbits == 16 ? ".f16" : ".f32";
      if (dbits == 16)
         return std::string("air.") + n + t;
      return std::string(precise() ? "air." : "air.fast_") + n + t;
   };
   auto fcall1 = [&](const std::string &n) {
      Type *t = flt_t(dbits);
      return call(n, t, {Fl(0)}, D_PURE, CF);
   };
   auto fcall2 = [&](const std::string &n) {
      Type *t = flt_t(dbits);
      return call(n, t, {Fl(0), Fl(1)}, D_PURE, CF);
   };
   /* 8/16-bit integer math is done on promoted ints, as in MSL */
   auto promote = [&](Value *v, bool sgn) {
      return v->getType()->getIntegerBitWidth() < 32 ? (sgn ? B.CreateSExt(v, i32) : B.CreateZExt(v, i32)) : v;
   };
   auto demote = [&](Value *v) {
      return dbits < 32 ? B.CreateTrunc(v, int_t(dbits)) : v;
   };
   auto wa14 = [&](unsigned nsrc) {
      return wa(14) && (nir_alu_instr_is_inf_preserve(alu) || nir_alu_instr_is_nan_preserve(alu)) &&
             alu_has_const_src(alu, nsrc);
   };
   auto fcmp = [&](CmpInst::Predicate p, Value *a, Value *b) {
      return with_fmf(B.CreateFCmp(p, a, b), F_);
   };
   auto isnan_bits = [&](unsigned i) {
      unsigned bits = alu->src[i].src.ssa->bit_size;
      Value *x = I(i);
      uint64_t absm = bits == 16 ? 0x7fff : 0x7fffffff, inf = bits == 16 ? 0x7c00 : 0x7f800000;
      if (bits != 16 && bits != 32)
         fail("isnan bit size");
      return B.CreateICmpUGT(B.CreateAnd(x, ConstantInt::get(x->getType(), absm)),
                             ConstantInt::get(x->getType(), inf));
   };

   switch (alu->op) {
   case nir_op_mov:
      return alu_src(alu, 0, c, nullptr);
   case nir_op_iadd: return B.CreateAdd(I(0), I(1));
   case nir_op_isub: return B.CreateSub(I(0), I(1));
   case nir_op_imul: return B.CreateMul(I(0), I(1));
   case nir_op_iand: return B.CreateAnd(I(0), I(1));
   case nir_op_ior: return B.CreateOr(I(0), I(1));
   case nir_op_ixor: return B.CreateXor(I(0), I(1));
   case nir_op_inot: return B.CreateNot(I(0));
   case nir_op_ineg: return B.CreateNeg(I(0));
   case nir_op_fadd: {
      /* As the InstCombine of Apple's -O2 frontend: a + (-b) -> a - b,
       * (-a) + b -> b - a (the backend fuses the two forms differently) */
      Value *x = Fl(0), *y = Fl(1);
      auto neg = [](Value *v) -> Value * {
         auto *u = dyn_cast<UnaryOperator>(v);
         return u && u->getOpcode() == Instruction::FNeg ? u->getOperand(0) : nullptr;
      };
      /* (-a) + (-b) -> -(a + b) only where signed zeros may change (a = 1,
       * b = -1: +0 vs -0); otherwise (-a) - b, as the frontend keeps it */
      if (neg(x) && neg(y) && F_.noSignedZeros())
         return with_fmf(B.CreateFNeg(with_fmf(B.CreateFAdd(neg(x), neg(y)), F_)), F_);
      if (Value *ny = neg(y))
         return with_fmf(B.CreateFSub(x, ny), F_);
      if (Value *nx = neg(x))
         return with_fmf(B.CreateFSub(y, nx), F_);
      return with_fmf(B.CreateFAdd(x, y), F_);
   }
   case nir_op_fsub: return with_fmf(B.CreateFSub(Fl(0), Fl(1)), F_);
   case nir_op_fdiv: return with_fmf(B.CreateFDiv(Fl(0), Fl(1)), F_);
   case nir_op_fneg:
      /* The frontend gives unary minus the function's flags even inside a
       * math_mode pragma; the backend folds them into -(1/x) and the like */
      return with_fmf(B.CreateFNeg(Fl(0)), fmf(FP_DEFAULT));
   case nir_op_frcp:
      return with_fmf(B.CreateFDiv(ConstantFP::get(flt_t(dbits), 1.0), Fl(0)), F_);
   case nir_op_fmul: {
      Value *r = with_fmf(B.CreateFMul(Fl(0), Fl(1)), F_);
      /* KK_WORKAROUND_14 */
      if (wa14(2))
         r = B.CreateSelect(root_null, ConstantFP::get(flt_t(dbits), 1.0), r);
      return r;
   }
   case nir_op_idiv:
   case nir_op_irem:
   case nir_op_imod: {
      Value *a = promote(I(0), true), *b = promote(I(1), true);
      return demote(alu->op == nir_op_idiv ? B.CreateSDiv(a, b) : B.CreateSRem(a, b));
   }
   case nir_op_udiv:
   case nir_op_umod: {
      Value *a = promote(I(0), false), *b = promote(I(1), false);
      return demote(alu->op == nir_op_udiv ? B.CreateUDiv(a, b) : B.CreateURem(a, b));
   }
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr: {
      bool sgn = alu->op == nir_op_ishr;
      Value *a = I(0), *n = I(1);
      if (dbits < 32) {
         a = promote(a, sgn);
         n = B.CreateZExtOrTrunc(n, i32);
      } else if (n->getType() != a->getType()) {
         n = B.CreateZExtOrTrunc(n, a->getType());
      }
      /* Metal masks the count to the (promoted) width, as Apple's frontend
       * writes it: and i32 n, 31 / and i64 n, 63 */
      n = B.CreateAnd(n, ConstantInt::get(n->getType(), n->getType()->getIntegerBitWidth() - 1));
      Value *r = alu->op == nir_op_ishl ? B.CreateShl(a, n)
                 : sgn                  ? B.CreateAShr(a, n)
                                        : B.CreateLShr(a, n);
      return demote(r);
   }
   case nir_op_ieq: return B.CreateICmpEQ(I(0), I(1));
   case nir_op_ine: return B.CreateICmpNE(I(0), I(1));
   case nir_op_ilt: return B.CreateICmpSLT(I(0), I(1));
   case nir_op_ige: return B.CreateICmpSGE(I(0), I(1));
   case nir_op_ult: return B.CreateICmpULT(I(0), I(1));
   case nir_op_uge: return B.CreateICmpUGE(I(0), I(1));
   case nir_op_flt: return fcmp(CmpInst::FCMP_OLT, Fl(0), Fl(1));
   case nir_op_fge: return fcmp(CmpInst::FCMP_OGE, Fl(0), Fl(1));
   case nir_op_feq:
      if (nir_alu_srcs_equal(alu, alu, 0, 1))
         return B.CreateNot(isnan_bits(0));
      return fcmp(CmpInst::FCMP_OEQ, Fl(0), Fl(1));
   case nir_op_fneu:
      if (nir_alu_srcs_equal(alu, alu, 0, 1))
         return isnan_bits(0);
      return fcmp(CmpInst::FCMP_UNE, Fl(0), Fl(1));
   case nir_op_bcsel: {
      Value *cond = alu_src(alu, 0, c, i1);
      /* KK_WORKAROUND_10 (nir_to_msl: compute shaders only) */
      if (wa(10) && nir->info.stage == MESA_SHADER_COMPUTE)
         cond = B.CreateAnd(cond, B.CreateNot(root_null));
      Value *a = alu_src(alu, 1, c, nullptr);
      Value *b = alu_src(alu, 2, c, nullptr);
      if (a->getType()->isPointerTy() || b->getType()->isPointerTy()) {
         if (a->getType() != b->getType())
            fail("handle select");
      } else if (a->getType() != b->getType()) {
         Type *it = int_t(dbits);
         a = as(a, it);
         b = as(b, it);
      }
      return B.CreateSelect(cond, a, b);
   }
   case nir_op_b2b1: return alu_src(alu, 0, c, i1);
   case nir_op_b2b32:
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
   case nir_op_b2i64:
      return B.CreateZExt(alu_src(alu, 0, c, i1), int_t(dbits));
   case nir_op_b2f32:
      return with_fmf(B.CreateSelect(alu_src(alu, 0, c, i1), ConstantFP::get(f32, 1.0),
                                     ConstantFP::get(f32, 0.0)), F_);
   case nir_op_b2f16:
      return call("air.convert.f.f16.u.i1", f16, {alu_src(alu, 0, c, i1)}, D_PURE, F_);
   case nir_op_i2f16:
   case nir_op_i2f32:
   case nir_op_u2f16:
   case nir_op_u2f32: {
      bool sgn = alu->op == nir_op_i2f16 || alu->op == nir_op_i2f32;
      if (sbits == 1)
         fail("bool to float");
      std::string n = std::string("air.convert.f.") + (dbits == 16 ? "f16" : "f32") +
                      (sgn ? ".s." : ".u.") + "i" + std::to_string(sbits);
      return call(n, flt_t(dbits), {I(0)}, D_PURE, F_);
   }
   case nir_op_f2i8: case nir_op_f2i16: case nir_op_f2i32: case nir_op_f2i64:
   case nir_op_f2u8: case nir_op_f2u16: case nir_op_f2u32: case nir_op_f2u64: {
      bool sgn = alu->op == nir_op_f2i8 || alu->op == nir_op_f2i16 ||
                 alu->op == nir_op_f2i32 || alu->op == nir_op_f2i64;
      std::string n = std::string("air.convert.") + (sgn ? "s." : "u.") + "i" +
                      std::to_string(dbits) + ".f." + (sbits == 16 ? "f16" : "f32");
      return call(n, int_t(dbits), {Fl(0)}, D_PURE);
   }
   case nir_op_i2i8: case nir_op_i2i16: case nir_op_i2i32: case nir_op_i2i64:
      return B.CreateSExtOrTrunc(I(0), int_t(dbits));
   case nir_op_u2u8: case nir_op_u2u16: case nir_op_u2u32: case nir_op_u2u64:
      return B.CreateZExtOrTrunc(I(0), int_t(dbits));
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
      if (sbits == 16)
         return Fl(0);
      return B.CreateFPTrunc(Fl(0), f16);
   case nir_op_f2f32:
      if (sbits == 32)
         return Fl(0);
      return B.CreateFPExt(Fl(0), f32);
   case nir_op_isign: {
      Value *x = I(0);
      Type *t = x->getType();
      Value *neg = B.CreateSelect(B.CreateICmpSLT(x, ConstantInt::get(t, 0)),
                                  ConstantInt::get(t, -1, true), ConstantInt::get(t, 1));
      return B.CreateSelect(B.CreateICmpEQ(x, ConstantInt::get(t, 0)), ConstantInt::get(t, 0), neg);
   }
   case nir_op_uadd_sat:
   case nir_op_iadd_sat:
   case nir_op_usub_sat:
   case nir_op_umul_high:
   case nir_op_imul_high: {
      if (dbits != 32)
         fail("alu bit size", info->name);
      const char *n = alu->op == nir_op_uadd_sat   ? "air.add_sat.u.i32"
                      : alu->op == nir_op_iadd_sat ? "air.add_sat.s.i32"
                      : alu->op == nir_op_usub_sat ? "air.sub_sat.u.i32"
                      : alu->op == nir_op_umul_high ? "air.mul_hi.u.i32"
                                                    : "air.mul_hi.s.i32";
      return call(n, i32, {I(0), I(1)}, D_PURE);
   }
   case nir_op_bitfield_insert:
      if (dbits != 32)
         fail("alu bit size", info->name);
      return call("air.insert_bits.u.i32", i32, {I(0), I(1), I(2), I(3)}, D_PURE);
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
      if (dbits != 32)
         fail("alu bit size", info->name);
      return call(alu->op == nir_op_ubitfield_extract ? "air.extract_bits.u.i32" : "air.extract_bits.s.i32",
                  i32, {I(0), I(1), I(2)}, D_PURE);
   case nir_op_bitfield_reverse:
   case nir_op_bit_count:
   case nir_op_uclz: {
      if (sbits != 16 && sbits != 32 && sbits != 64)
         fail("alu bit size", info->name);
      std::string sfx = ".i" + std::to_string(sbits);
      Type *st = int_t(sbits);
      Value *r;
      if (alu->op == nir_op_uclz)
         r = call("air.clz" + sfx, st, {I(0), ConstantInt::getFalse(C)}, D_PURE);
      else
         r = call((alu->op == nir_op_bit_count ? "air.popcount" : "air.reverse_bits") + sfx, st, {I(0)},
                  D_PURE);
      return B.CreateZExtOrTrunc(r, int_t(dbits));
   }
   case nir_op_imax:
   case nir_op_imin:
   case nir_op_umax:
   case nir_op_umin: {
      bool sgn = alu->op == nir_op_imax || alu->op == nir_op_imin;
      bool mx = alu->op == nir_op_imax || alu->op == nir_op_umax;
      Value *a = promote(I(0), sgn), *b = promote(I(1), sgn);
      std::string n = std::string("air.") + (mx ? "max" : "min") + (sgn ? ".s." : ".u.") +
                      itype_name(a->getType());
      return demote(call(n, a->getType(), {a, b}, D_PURE));
   }
   case nir_op_iabs:
      if (dbits != 32)
         fail("alu bit size", info->name);
      return call("air.abs.s.i32", i32, {I(0)}, D_PURE);
   case nir_op_fabs:
      return fcall1(mathname("fabs"));
   case nir_op_fceil: return fcall1(mathname("ceil"));
   case nir_op_fcos: return fcall1(mathname("cos"));
   case nir_op_fsin: return fcall1(mathname("sin"));
   case nir_op_fexp2: return fcall1(mathname("exp2"));
   case nir_op_flog2: return fcall1(mathname("log2"));
   case nir_op_ffloor: return fcall1(mathname("floor"));
   case nir_op_fsqrt: return fcall1(mathname("sqrt"));
   case nir_op_frsq: return fcall1(mathname("rsqrt"));
   case nir_op_fpow: return fcall2(mathname("pow"));
   case nir_op_frem: return fcall2(mathname("fmod"));
   case nir_op_ldexp:
      return call(mathname("ldexp"), flt_t(dbits), {Fl(0), I(1)}, D_PURE, CF);
   case nir_op_fsat:
      return fcall1(dbits == 16 ? "air.saturate.f16" : "air.fast_saturate.f32");
   case nir_op_fround_even:
      return fcall1(dbits == 16 ? "air.rint.f16" : "air.fast_rint.f32");
   case nir_op_ftrunc:
      return fcall1(dbits == 16 ? "air.trunc.f16" : "air.fast_trunc.f32");
   case nir_op_fsign:
      return fcall1(dbits == 16 ? "air.sign.f16" : "air.sign.f32");
   case nir_op_ffma: {
      Type *t = flt_t(dbits);
      return call(dbits == 16 ? "air.fma.f16" : "air.fma.f32", t, {Fl(0), Fl(1), Fl(2)}, D_PURE, CF);
   }
   case nir_op_ffract: {
      if (nir_alu_instr_is_inf_preserve(alu) || nir_alu_instr_is_nan_preserve(alu)) {
         Value *x = Fl(0);
         Value *fl = call(dbits == 16 ? "air.floor.f16" : "air.fast_floor.f32", flt_t(dbits), {x}, D_PURE, CF);
         return with_fmf(B.CreateFSub(x, fl), F_);
      }
      return fcall1(dbits == 16 ? "air.fract.f16" : "air.fast_fract.f32");
   }
   case nir_op_flrp: {
      if (nir_alu_instr_is_signed_zero_preserve(alu) || nir_alu_instr_is_inf_preserve(alu) ||
          nir_alu_instr_is_nan_preserve(alu)) {
         Value *a = Fl(0), *b = Fl(1), *t = Fl(2);
         if (wa14(3))
            t = B.CreateSelect(root_null, ConstantFP::get(flt_t(dbits), 1.0), t);
         Value *d = with_fmf(B.CreateFSub(b, a), F_);
         return with_fmf(B.CreateFAdd(a, with_fmf(B.CreateFMul(d, t), F_)), F_);
      }
      Type *t = flt_t(dbits);
      return call(dbits == 16 ? "air.mix.f16" : "air.mix.f32", t, {Fl(0), Fl(1), Fl(2)}, D_PURE, CF);
   }
   case nir_op_fmin:
   case nir_op_fmax: {
      bool is_min = alu->op == nir_op_fmin;
      Value *r = fcall2(mathname(is_min ? "fmin" : "fmax"));
      /* As nir_to_msl: only +0 against -0 needs the select, not with a
       * nonzero constant operand */
      if (nir_alu_instr_is_signed_zero_preserve(alu) && !src_is_nonzero_const(alu, 0) &&
          !src_is_nonzero_const(alu, 1)) {
         Value *eq = fcmp(CmpInst::FCMP_OEQ, Fl(0), Fl(1));
         Value *ab = is_min ? B.CreateOr(I(0), I(1)) : B.CreateAnd(I(0), I(1));
         r = B.CreateSelect(eq, B.CreateBitCast(ab, flt_t(dbits)), r);
      }
      return r;
   }
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4: {
      unsigned n = info->input_sizes[0];
      Type *et = flt_t(sbits);
      Value *a = UndefValue::get(FixedVectorType::get(et, n));
      Value *b = UndefValue::get(FixedVectorType::get(et, n));
      for (unsigned k = 0; k < n; k++) {
         a = B.CreateInsertElement(a, alu_src(alu, 0, k, et), (uint64_t)k);
         b = B.CreateInsertElement(b, alu_src(alu, 1, k, et), (uint64_t)k);
      }
      std::string name = "air.dot.v" + std::to_string(n) + (sbits == 16 ? "f16" : "f32");
      return call(name, et, {a, b}, D_PURE, CF);
   }
   case nir_op_fisfinite:
   case nir_op_fisnormal: {
      Value *x = I(0);
      Type *t = x->getType();
      bool h = sbits == 16;
      Value *abs = B.CreateAnd(x, ConstantInt::get(t, h ? 0x7fff : 0x7fffffff));
      if (alu->op == nir_op_fisfinite)
         return B.CreateICmpULT(abs, ConstantInt::get(t, h ? 0x7c00 : 0x7f800000));
      return B.CreateICmpULT(B.CreateSub(abs, ConstantInt::get(t, h ? 0x400 : 0x800000)),
                             ConstantInt::get(t, h ? 0x7800 : 0x7f000000));
   }
   case nir_op_pack_snorm_4x8:
   case nir_op_pack_unorm_4x8:
   case nir_op_pack_snorm_2x16:
   case nir_op_pack_unorm_2x16: {
      unsigned n = info->input_sizes[0];
      Value *v = UndefValue::get(FixedVectorType::get(f32, n));
      for (unsigned k = 0; k < n; k++)
         v = B.CreateInsertElement(v, alu_src(alu, 0, k, f32), (uint64_t)k);
      const char *nm = alu->op == nir_op_pack_snorm_4x8   ? "air.pack.snorm4x8.v4f32"
                       : alu->op == nir_op_pack_unorm_4x8 ? "air.pack.unorm4x8.v4f32"
                       : alu->op == nir_op_pack_snorm_2x16 ? "air.pack.snorm2x16.v2f32"
                                                           : "air.pack.unorm2x16.v2f32";
      return call(nm, i32, {v}, D_PURE);
   }
   default:
      fail("alu", info->name);
   }
}


/* --- mesh and object (task) shaders --- */

/* nir_to_msl's mesh VertexOut / PrimitiveOut (msl_iomap.c mesh_output_blocks)
 * and output plan (msl_gather_mesh_groups) */
void
air_emitter::scan_mesh()
{
   mesh_t = StructType::create(C, "struct._mesh_t");
   grid_t = StructType::create(C, "struct._mesh_grid_properties_t");
   /* An object shader always takes the payload */
   if (task)
      return;
   std::vector<nir_to_air_mesh_store> st(4096);
   msl_gather_mesh_plan(nir, &minfo, st.data(), st.size());
   if (minfo.num_stores > st.size())
      fail("mesh stores");
   for (unsigned i = 0; i < minfo.num_stores; i++)
      mstore[st[i].instr] = st[i];

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_mesh_epilogue_kk) {
            if (mesh_clip_z)
               fail("two mesh epilogues");
            mesh_clip_z = &nir_instr_as_intrinsic(instr)->src[0];
         }
      }
   }
   if (!mesh_clip_z)
      fail("mesh without epilogue");

   msl_gather_io_slots(nir, io_in, io_out);
   auto member = [&](mesh_member &m, const std::string &name, uint32_t type, unsigned comps) {
      m.name = name;
      m.elem = io_elem(type, m.tyname);
      m.comps = comps;
      m.ty = comps == 1 ? m.elem : (Type *)FixedVectorType::get(m.elem, comps);
      if (comps > 1)
         m.tyname += std::to_string(comps);
   };
   const uint64_t written = nir->info.outputs_written;
   const uint64_t per_prim = nir->info.per_primitive_outputs;
   {
      mesh_member m;
      member(m, "position", nir_type_float32, 4);
      m.kind = mesh_member::POSITION;
      m.loc = VARYING_SLOT_POS;
      vmem_of[VARYING_SLOT_POS] = vmem.size();
      vmem.push_back(m);
   }
   /* A mesh of points has a point size (1.0 when the shader writes none),
    * the others none: Metal rejects it there (msl_mesh_output_is_member) */
   if (nir->info.mesh.primitive_type == MESA_PRIM_POINTS) {
      mesh_member m;
      member(m, "point_size", nir_type_float32, 1);
      m.kind = mesh_member::POINT_SIZE;
      m.loc = VARYING_SLOT_PSIZ;
      vmem_of[VARYING_SLOT_PSIZ] = vmem.size();
      vmem.push_back(m);
   }
   unsigned data = 0;
   u_foreach_bit64(loc, written & ~per_prim) {
      if (loc == VARYING_SLOT_POS || loc == VARYING_SLOT_PSIZ)
         continue;
      bool user, sc;
      std::string nm = slot_name(loc, &user, &sc);
      if (loc >= VARYING_SLOT_VAR0 && loc <= VARYING_SLOT_VAR31) {
         mesh_member m;
         member(m, nm, io_out[loc].type, MAX2(io_out[loc].num_components, 1u));
         m.kind = mesh_member::VERTEX_DATA;
         m.data_index = data++;
         m.loc = loc;
         vmem_of[loc] = vmem.size();
         vmem.push_back(m);
      } else if (loc == VARYING_SLOT_PRIMITIVE_ID || loc == VARYING_SLOT_LAYER ||
                 loc == VARYING_SLOT_VIEWPORT || loc == VARYING_SLOT_CULL_PRIMITIVE) {
         fail("mesh vertex builtin", std::to_string(loc));
      }
   }
   data = 0;
   u_foreach_bit64(loc, written & per_prim) {
      mesh_member m;
      m.loc = loc;
      if (loc >= VARYING_SLOT_VAR0 && loc <= VARYING_SLOT_VAR31) {
         bool user, sc;
         member(m, slot_name(loc, &user, &sc), io_out[loc].type,
                MAX2(io_out[loc].num_components, 1u));
         m.kind = mesh_member::PRIM_DATA;
         m.data_index = data++;
      } else if (loc == VARYING_SLOT_PRIMITIVE_ID) {
         member(m, "primitive_id", nir_type_uint32, 1);
         m.kind = mesh_member::PRIM_ID;
      } else if (loc == VARYING_SLOT_VIEWPORT) {
         member(m, "viewport_array_index", nir_type_uint32, 1);
         m.kind = mesh_member::VIEWPORT;
      } else if (loc == VARYING_SLOT_LAYER) {
         member(m, "render_target_array_index", nir_type_uint32, 1);
         m.kind = mesh_member::LAYER;
      } else if (loc == VARYING_SLOT_CULL_PRIMITIVE) {
         m.name = "primitive_culled";
         m.tyname = "bool";
         m.elem = m.ty = i1;
         m.kind = mesh_member::CULLED;
      } else if (loc == VARYING_SLOT_POS) {
         fail("per-primitive position");
      } else {
         continue; /* indices, not a member */
      }
      pmem_of[loc] = pmem.size();
      pmem.push_back(m);
   }
}

/* threadgroup VertexOut mesh_vtx[] / PrimitiveOut mesh_prim[] (one array per
 * member) and uchar mesh_idx[], or the locals of streamed groups; uint
 * mesh_count[2] */
void
air_emitter::build_mesh_storage()
{
   const unsigned maxv = nir->info.mesh.max_vertices_out, maxp = nir->info.mesh.max_primitives_out;
   auto tg = [&](Type *t, const char *name) {
      auto *g = new GlobalVariable(*M, t, false, GlobalValue::InternalLinkage, UndefValue::get(t),
                                   name, nullptr, GlobalValue::NotThreadLocal, 3);
      g->setAlignment(Align(16));
      return g;
   };
   auto zero_alloca = [&](Type *t) {
      AllocaInst *a = B.CreateAlloca(t);
      B.CreateStore(Constant::getNullValue(t), a);
      return a;
   };
   mesh_count = tg(ArrayType::get(i32, 2), "mesh_count");
   if (minfo.fuse_vertices) {
      vlocal.resize(minfo.vertex_groups);
      for (auto &g : vlocal)
         for (auto &m : vmem)
            g.push_back(zero_alloca(m.ty));
   } else {
      for (auto &m : vmem)
         m.staged = tg(ArrayType::get(m.ty == i1 ? i8 : m.ty, maxv), ("mesh_vtx_" + m.name).c_str());
   }
   if (minfo.fuse_primitives) {
      plocal.resize(minfo.primitive_groups);
      for (auto &g : plocal)
         for (auto &m : pmem)
            g.push_back(zero_alloca(m.ty));
      for (unsigned g = 0; g < minfo.primitive_groups; g++)
         ilocal.push_back(zero_alloca(FixedVectorType::get(i8, 3)));
   } else {
      for (auto &m : pmem)
         m.staged = tg(ArrayType::get(m.ty == i1 ? i8 : m.ty, maxp), ("mesh_prim_" + m.name).c_str());
      mesh_idx = tg(ArrayType::get(i8, msl_mesh_prim_verts(nir) * maxp), "mesh_idx");
   }
}

/* mesh_out.set_vertex(idx, v): the position after the clip space conversion
 * (z = fma(-z, c, fma(w, c, z))), then every vertex member */
void
air_emitter::mesh_set_vertex(Value *idx, const std::vector<Value *> &vals)
{
   Value *cz = src(mesh_clip_z, 0, f32);
   for (unsigned i = 0; i < vmem.size(); i++) {
      const mesh_member &m = vmem[i];
      Value *v = vals[i];
      if (m.kind == mesh_member::POSITION) {
         Value *z = B.CreateExtractElement(v, (uint64_t)2), *w = B.CreateExtractElement(v, (uint64_t)3);
         Value *in = call("air.fma.f32", f32, {w, cz, z}, D_PURE, call_fmf());
         Value *nz = with_fmf(B.CreateFNeg(z), fmf(FP_DEFAULT));
         Value *r = call("air.fma.f32", f32, {nz, cz, in}, D_PURE, call_fmf());
         v = B.CreateInsertElement(v, r, (uint64_t)2);
         call("air.set_position_mesh", voidt, {mesh_out, idx, v}, D_TEX_WRITE);
      } else if (m.kind == mesh_member::POINT_SIZE) {
         if (msl_mesh_default_point_size(nir))
            v = ConstantFP::get(f32, 1.0);
         call("air.set_point_size_mesh", voidt, {mesh_out, idx, v}, D_TEX_WRITE);
      } else {
         call("air.set_vertex_data_mesh." + air_sfx(m.ty), voidt,
              {mesh_out, ConstantInt::get(i32, m.data_index), idx, v}, D_TEX_WRITE);
      }
   }
}

void
air_emitter::mesh_set_primitive(Value *idx, const std::vector<Value *> &vals)
{
   for (unsigned i = 0; i < pmem.size(); i++) {
      const mesh_member &m = pmem[i];
      Value *v = vals[i];
      switch (m.kind) {
      case mesh_member::PRIM_DATA:
         call("air.set_primitive_data_mesh." + air_sfx(m.ty), voidt,
              {mesh_out, ConstantInt::get(i32, m.data_index), idx, v}, D_TEX_WRITE);
         break;
      case mesh_member::CULLED:
         call("air.set_primitive_culled_mesh", voidt, {mesh_out, idx, v}, D_TEX_WRITE);
         break;
      case mesh_member::PRIM_ID:
         call("air.set_primitive_id_mesh", voidt, {mesh_out, idx, v}, D_TEX_WRITE);
         break;
      case mesh_member::VIEWPORT:
         call("air.set_viewport_array_index_mesh.i32", voidt, {mesh_out, idx, v}, D_TEX_WRITE);
         break;
      case mesh_member::LAYER:
         call("air.set_render_target_array_index_mesh.i32", voidt, {mesh_out, idx, v}, D_TEX_WRITE);
         break;
      default:
         fail("primitive member");
      }
   }
}

/* A streamed vertex or primitive is complete: hand it to the mesh
 * (mesh_group_end_to_msl) */
void
air_emitter::mesh_group_end(const nir_to_air_mesh_store &st, nir_intrinsic_instr *in)
{
   Value *idx = src(&in->src[1], 0, i32);
   std::vector<Value *> vals;
   if (!st.per_primitive) {
      for (unsigned i = 0; i < vmem.size(); i++)
         vals.push_back(B.CreateLoad(vmem[i].ty, vlocal[st.group][i]));
      mesh_set_vertex(idx, vals);
      return;
   }
   if (!pmem.empty()) {
      for (unsigned i = 0; i < pmem.size(); i++)
         vals.push_back(B.CreateLoad(pmem[i].ty, plocal[st.group][i]));
      mesh_set_primitive(idx, vals);
   }
   if (st.has_indices) {
      Value *iv = B.CreateLoad(FixedVectorType::get(i8, 3), ilocal[st.group]);
      const unsigned n = msl_mesh_prim_verts(nir);
      for (unsigned v = 0; v < n; v++) {
         Value *at = B.CreateAdd(B.CreateMul(ConstantInt::get(i32, n), idx), ConstantInt::get(i32, v));
         call("air.set_index_mesh", voidt, {mesh_out, at, B.CreateExtractElement(iv, (uint64_t)v)},
              D_TEX_WRITE);
      }
   }
}

void
air_emitter::emit_mesh(nir_intrinsic_instr *in)
{
   /* Element c of a member: its address in a staged array or a local */
   auto elem_ptr = [&](Value *base, Type *ty, Type *elem, unsigned c, unsigned as) -> Value * {
      if (!ty->isVectorTy())
         return base;
      Value *p = B.CreateBitCast(base, PointerType::get(elem, as));
      return B.CreateConstInBoundsGEP1_32(elem, p, c);
   };
   auto staged_ptr = [&](GlobalVariable *g, Value *idx) {
      return B.CreateInBoundsGEP(g->getValueType(), g, {ConstantInt::get(i64, 0), B.CreateZExt(idx, i64)});
   };
   switch (in->intrinsic) {
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output: {
      const bool prim = in->intrinsic == nir_intrinsic_store_per_primitive_output;
      auto sit = mstore.find(in);
      if (sit == mstore.end())
         fail("mesh store without group");
      const nir_to_air_mesh_store &st = sit->second;
      const bool fused = prim ? minfo.fuse_primitives : minfo.fuse_vertices;
      if (!nir_src_is_const(in->src[2]))
         fail("indirect mesh output");
      nir_io_semantics io = nir_intrinsic_io_semantics(in);
      unsigned loc = io.location + nir_src_as_uint(in->src[2]);
      unsigned wm = nir_intrinsic_write_mask(in), comp = nir_intrinsic_component(in);
      Value *idx = src(&in->src[1], 0, i32);
      if (loc == VARYING_SLOT_PRIMITIVE_INDICES) {
         u_foreach_bit(i, wm) {
            Value *v = B.CreateTrunc(src(&in->src[0], in->num_components > 1 ? i : 0,
                                         int_t(in->src[0].ssa->bit_size)), i8);
            if (fused) {
               Value *p = elem_ptr(ilocal[st.group], FixedVectorType::get(i8, 3), i8, comp + i, 0);
               B.CreateStore(v, p);
            } else {
               Value *at = B.CreateAdd(B.CreateMul(ConstantInt::get(i32, msl_mesh_prim_verts(nir)), idx),
                                       ConstantInt::get(i32, comp + i));
               B.CreateStore(v, staged_ptr(mesh_idx, at));
            }
         }
      } else {
         auto &mo = prim ? pmem_of : vmem_of;
         auto mit = mo.find(loc);
         if (mit != mo.end()) {
            mesh_member &m = prim ? pmem[mit->second] : vmem[mit->second];
            /* mesh_output_store_to_msl: dst.<component + set bits> =
             * src.<set bits>; a one-component member takes the set bit */
            if (m.comps == 1 && util_bitcount(wm) != 1)
               fail("mesh output write mask");
            Value *base;
            unsigned as = 0;
            if (fused) {
               base = (prim ? plocal : vlocal)[st.group][mit->second];
            } else {
               base = staged_ptr(m.staged, idx);
               as = 3;
            }
            u_foreach_bit(i, wm) {
               const unsigned sc = in->num_components > 1 ? i : 0;
               Value *v;
               if (m.kind == mesh_member::CULLED) {
                  /* bool = value: nonzero */
                  if (nir_alu_type_get_base_type(nir_intrinsic_src_type(in)) == nir_type_float)
                     fail("float cull store");
                  Value *x = src(&in->src[0], sc, int_t(in->src[0].ssa->bit_size));
                  v = in->src[0].ssa->bit_size == 1 ? x : B.CreateICmpNE(x, ConstantInt::get(x->getType(), 0));
               } else {
                  if (in->src[0].ssa->bit_size != m.elem->getPrimitiveSizeInBits())
                     fail("mesh output bit size");
                  v = src(&in->src[0], sc, m.elem);
               }
               const unsigned dc = m.comps == 1 ? 0 : comp + i;
               if (dc >= m.comps)
                  fail("mesh output component");
               if (!fused && m.ty == i1)
                  v = B.CreateZExt(v, i8);
               B.CreateStore(v, elem_ptr(base, m.ty, m.elem, dc, as));
            }
         }
      }
      if (fused && st.last)
         mesh_group_end(st, in);
      break;
   }
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output: {
      const bool prim = in->intrinsic == nir_intrinsic_load_per_primitive_output;
      if (!nir_src_is_const(in->src[1]))
         fail("indirect mesh output load");
      nir_io_semantics io = nir_intrinsic_io_semantics(in);
      unsigned loc = io.location + nir_src_as_uint(in->src[1]);
      unsigned comp = nir_intrinsic_component(in), n = in->def.num_components;
      Value *idx = src(&in->src[0], 0, i32);
      Type *dt = int_t(in->def.bit_size);
      SmallVector<Value *, 4> out;
      if (loc == VARYING_SLOT_PRIMITIVE_INDICES) {
         if (minfo.fuse_primitives)
            fail("index load of streamed primitives");
         for (unsigned c = 0; c < n; c++) {
            Value *at = B.CreateAdd(B.CreateMul(ConstantInt::get(i32, msl_mesh_prim_verts(nir)), idx),
                                    ConstantInt::get(i32, comp + c));
            out.push_back(B.CreateZExt(B.CreateLoad(i8, staged_ptr(mesh_idx, at)), dt));
         }
      } else {
         auto &mo = prim ? pmem_of : vmem_of;
         auto mit = mo.find(loc);
         if (mit == mo.end()) {
            for (unsigned c = 0; c < n; c++)
               out.push_back(ConstantInt::get(dt, 0));
         } else {
            mesh_member &m = prim ? pmem[mit->second] : vmem[mit->second];
            if (!m.staged || m.ty == i1 || comp + n > m.comps ||
                in->def.bit_size != m.elem->getPrimitiveSizeInBits())
               fail("mesh output load");
            if (nir_alu_type_get_base_type(nir_intrinsic_dest_type(in)) !=
                nir_alu_type_get_base_type((nir_alu_type)io_out[loc].type))
               fail("mesh output load type");
            Value *base = staged_ptr(m.staged, idx);
            for (unsigned c = 0; c < n; c++)
               out.push_back(B.CreateLoad(m.elem, elem_ptr(base, m.ty, m.elem, comp + c, 3)));
         }
      }
      set_def(&in->def, out);
      break;
   }
   case nir_intrinsic_set_vertex_and_primitive_count:
      B.CreateStore(src(&in->src[0], 0, i32), B.CreateConstInBoundsGEP2_32(mesh_count->getValueType(), mesh_count, 0, 0));
      B.CreateStore(src(&in->src[1], 0, i32), B.CreateConstInBoundsGEP2_32(mesh_count->getValueType(), mesh_count, 0, 1));
      break;
   case nir_intrinsic_mesh_epilogue_kk:
      emit_mesh_epilogue(in);
      break;
   case nir_intrinsic_launch_mesh_workgroups:
      if (!mesh_grid)
         fail("mesh grid");
      call("air.set_threadgroups_per_grid_mesh_properties", voidt,
           {mesh_grid, vec(&in->src[0], 3, i32)}, D_TEX_WRITE);
      break;
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_store_task_payload: {
      const bool store = in->intrinsic == nir_intrinsic_store_task_payload;
      if (!payload)
         fail("task payload");
      nir_src *offs = &in->src[store ? 1 : 0];
      unsigned bits = store ? in->src[0].ssa->bit_size : in->def.bit_size;
      unsigned n = store ? in->src[0].ssa->num_components : in->def.num_components;
      if (bits == 1)
         fail("bool payload");
      Type *t = int_t(bits);
      Value *off = B.CreateAdd(ConstantInt::get(i32, nir_intrinsic_base(in)),
                               src(offs, 0, int_t(offs->ssa->bit_size)));
      Value *p = B.CreateInBoundsGEP(i8, payload, B.CreateZExtOrTrunc(off, i64));
      SmallVector<Value *, 4> out;
      for (unsigned c = 0; c < n; c++) {
         Value *pc = c ? B.CreateConstInBoundsGEP1_64(i8, p, c * bits / 8) : p;
         pc = B.CreateBitCast(pc, PointerType::get(t, 6));
         if (store) {
            if (nir_intrinsic_write_mask(in) & (1u << c))
               B.CreateStore(src(&in->src[0], c, t), pc)->setAlignment(Align(bits / 8));
         } else {
            LoadInst *l = B.CreateLoad(t, pc);
            l->setAlignment(Align(bits / 8));
            out.push_back(l);
         }
      }
      if (!store)
         set_def(&in->def, out);
      break;
   }
   default:
      fail("intrinsic", nir_intrinsic_infos[in->intrinsic].name);
   }
}

/* mesh_epilogue_to_msl: the primitive count, then the staged vertices and
 * primitives into the mesh, each invocation every threads-th one */
void
air_emitter::emit_mesh_epilogue(nir_intrinsic_instr *in)
{
   const unsigned threads = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];
   const unsigned maxv = nir->info.mesh.max_vertices_out, maxp = nir->info.mesh.max_primitives_out;
   Value *lid = src(&in->src[1], 0, i32);
   Value *c0 = B.CreateLoad(i32, B.CreateConstInBoundsGEP2_32(mesh_count->getValueType(), mesh_count, 0, 0));
   Value *c1 = B.CreateLoad(i32, B.CreateConstInBoundsGEP2_32(mesh_count->getValueType(), mesh_count, 0, 1));
   Value *nv = call("air.min.u.i32", i32, {c0, ConstantInt::get(i32, maxv)}, D_PURE);
   Value *np = call("air.min.u.i32", i32, {c1, ConstantInt::get(i32, maxp)}, D_PURE);
   {
      BasicBlock *set = BasicBlock::Create(C, "mesh_count", F), *join = BasicBlock::Create(C, "mesh_count_join", F);
      B.CreateCondBr(B.CreateICmpEQ(lid, ConstantInt::get(i32, 0)), set, join);
      B.SetInsertPoint(set);
      call("air.set_primitive_count_mesh", voidt, {mesh_out, np}, D_TEX_WRITE);
      B.CreateBr(join);
      B.SetInsertPoint(join);
   }
   auto loop = [&](Value *count, const std::function<void(Value *)> &body) {
      BasicBlock *pre = B.GetInsertBlock();
      BasicBlock *head = BasicBlock::Create(C, "mesh_loop", F), *bb = BasicBlock::Create(C, "mesh_body", F);
      BasicBlock *exit = BasicBlock::Create(C, "mesh_loop_exit", F);
      B.CreateBr(head);
      B.SetInsertPoint(head);
      PHINode *i = B.CreatePHI(i32, 2);
      i->addIncoming(lid, pre);
      B.CreateCondBr(B.CreateICmpULT(i, count), bb, exit);
      B.SetInsertPoint(bb);
      body(i);
      Value *next = B.CreateAdd(i, ConstantInt::get(i32, threads));
      i->addIncoming(next, B.GetInsertBlock());
      B.CreateBr(head);
      B.SetInsertPoint(exit);
   };
   if (!minfo.fuse_vertices) {
      loop(nv, [&](Value *i) {
         std::vector<Value *> vals;
         for (auto &m : vmem)
            vals.push_back(B.CreateLoad(m.ty, B.CreateInBoundsGEP(m.staged->getValueType(), m.staged,
                                                                  {ConstantInt::get(i64, 0), B.CreateZExt(i, i64)})));
         mesh_set_vertex(i, vals);
      });
   }
   if (!minfo.fuse_primitives) {
      loop(np, [&](Value *i) {
         if (!pmem.empty()) {
            std::vector<Value *> vals;
            for (auto &m : pmem) {
               Value *p = B.CreateInBoundsGEP(m.staged->getValueType(), m.staged,
                                              {ConstantInt::get(i64, 0), B.CreateZExt(i, i64)});
               Value *v = B.CreateLoad(m.ty == i1 ? i8 : m.ty, p);
               if (m.ty == i1)
                  v = B.CreateTrunc(v, i1);
               vals.push_back(v);
            }
            mesh_set_primitive(i, vals);
         }
         const unsigned n = msl_mesh_prim_verts(nir);
         for (unsigned v = 0; v < n; v++) {
            Value *at = B.CreateAdd(B.CreateMul(ConstantInt::get(i32, n), i), ConstantInt::get(i32, v));
            Value *x = B.CreateLoad(i8, B.CreateInBoundsGEP(mesh_idx->getValueType(), mesh_idx,
                                                             {ConstantInt::get(i64, 0), B.CreateZExt(at, i64)}));
            call("air.set_index_mesh", voidt, {mesh_out, at, x}, D_TEX_WRITE);
         }
      });
   }
}

/* --- control flow --- */

BasicBlock *
air_emitter::edge_target(nir_block *from, nir_block *to)
{
   auto it = loop_of_header.find(to->index);
   if (it != loop_of_header.end()) {
      loop_info &li = loops[it->second];
      if (from->index >= li.first && from->index <= li.last && li.latch)
         return li.latch;
   }
   return bb_start[to->index];
}

void
air_emitter::emit_terminator(nir_block *block)
{
   nir_block *s0 = block->successors[0], *s1 = block->successors[1];
   if (s1) {
      nir_if *nif = nir_block_get_following_if(block);
      if (!nif)
         fail("two successors without if");
      Value *cond = src(&nif->condition, 0, i1);
      B.CreateCondBr(cond, edge_target(block, s0), edge_target(block, s1));
   } else if (!s0 || s0 == impl->end_block) {
      if (gfx)
         B.CreateBr(exit_block());
      else
         B.CreateRetVoid();
   } else {
      B.CreateBr(edge_target(block, s0));
   }
}

void
air_emitter::emit_block(nir_block *block)
{
   if (nir_stopped())
      fail("stopped");
   B.SetInsertPoint(bb_start[block->index]);
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_alu:
         emit_alu(nir_instr_as_alu(instr));
         break;
      case nir_instr_type_load_const:
         emit_load_const(nir_instr_as_load_const(instr));
         break;
      case nir_instr_type_undef: {
         /* nir_to_msl writes undefs as 0 */
         nir_undef_instr *u = nir_instr_as_undef(instr);
         SmallVector<Value *, 4> out(u->def.num_components,
                                     ConstantInt::get(int_t(u->def.bit_size), 0));
         set_def(&u->def, out);
         break;
      }
      case nir_instr_type_intrinsic:
         emit_intrinsic(nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_tex:
         emit_tex(nir_instr_as_tex(instr));
         break;
      case nir_instr_type_phi: {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         if (phi->def.bit_size != 1 && phi->def.bit_size != 8 && phi->def.bit_size != 16 &&
             phi->def.bit_size != 32 && phi->def.bit_size != 64)
            fail("phi bit size");
         SmallVector<PHINode *, 4> ps;
         SmallVector<Value *, 4> vals;
         for (unsigned c = 0; c < phi->def.num_components; c++) {
            PHINode *p = B.CreatePHI(int_t(phi->def.bit_size), 2);
            ps.push_back(p);
            vals.push_back(p);
         }
         set_def(&phi->def, vals);
         phis.push_back({phi, ps});
         break;
      }
      case nir_instr_type_jump:
         break; /* the block's successor encodes it */
      default:
         fail("instruction type");
      }
   }
   bb_end[block->index] = B.GetInsertBlock();
   emit_terminator(block);
}

void
air_emitter::emit_cf_list(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         emit_block(nir_cf_node_as_block(node));
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         emit_cf_list(&nif->then_list);
         emit_cf_list(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         emit_cf_list(&loop->body);
         auto it = loop_of_header.find(nir_loop_first_block(loop)->index);
         loop_info &li = loops[it->second];
         if (li.latch) {
            /* KK_WORKAROUND_2: for (uint64_t no_crash = 0; no_crash < UINT64_MAX; ++no_crash) */
            /* The exit after 2^64 iterations returns: it never happens,
             * and an edge into the block after the loop would break the
             * dominance of values defined in its break blocks */
            B.SetInsertPoint(li.latch);
            Value *next = B.CreateAdd(li.counter, ConstantInt::get(i64, 1));
            Value *go = B.CreateICmpULT(next, ConstantInt::get(i64, UINT64_MAX));
            if (gfx) {
               wa2_exit = exit_block();
            } else if (!wa2_exit) {
               wa2_exit = BasicBlock::Create(C, "no_crash_exit", F);
               IRBuilder<>(wa2_exit).CreateRetVoid();
            }
            B.CreateCondBr(go, bb_start[nir_loop_first_block(loop)->index], wa2_exit);
            li.counter->addIncoming(next, li.latch);
         }
         break;
      }
      default:
         fail("cf node");
      }
   }
}

void
air_emitter::fill_phis()
{
   for (auto &e : phis) {
      nir_phi_instr *phi = e.first;
      nir_block *blk = phi->instr.block;
      auto lit = loop_of_header.find(blk->index);
      loop_info *li = lit != loop_of_header.end() ? &loops[lit->second] : nullptr;
      if (li && !li->latch)
         li = nullptr;
      for (unsigned c = 0; c < e.second.size(); c++) {
         PHINode *p = e.second[c];
         Type *t = p->getType();
         PHINode *lp = nullptr;
         nir_foreach_phi_src(ps, phi) {
            Value *v = src(&ps->src, c, t);
            if (v->getType()->isPointerTy())
               fail("handle phi");
            BasicBlock *pred = bb_end[ps->pred->index];
            if (li && ps->pred->index >= li->first && ps->pred->index <= li->last) {
               if (!lp) {
                  IRBuilder<> LB(li->latch, li->latch->begin());
                  lp = LB.CreatePHI(t, 2);
                  p->addIncoming(lp, li->latch);
               }
               lp->addIncoming(v, pred);
            } else {
               p->addIncoming(v, pred);
            }
         }
      }
   }
}

/* What the SimplifyCFG of Apple's -O2 frontend does to nir_to_msl's nested
 * if/else: a join block holding nothing but phis and a branch is folded
 * into its successor, whose phis then take the values from the join's
 * predecessors directly (one join with many inputs instead of a chain). The
 * backend's code (and its fp results) depends on that shape. */
static bool
fold_empty_joins(Function *F)
{
   bool changed = true;
   while (changed) {
      changed = false;
      for (auto it = F->begin(); it != F->end();) {
         BasicBlock *BB = &*it++;
         if (BB == &F->getEntryBlock() || pred_empty(BB))
            continue;
         auto *br = dyn_cast<BranchInst>(BB->getTerminator());
         if (!br || br->isConditional())
            continue;
         BasicBlock *S = br->getSuccessor(0);
         if (S == BB || BB->getFirstNonPHI() != br)
            continue;
         /* Every use of a join phi is S's phi on the edge from BB (a use on
          * another edge, e.g. a loop's back edge, keeps the join) */
         bool ok = true;
         for (PHINode &P : BB->phis()) {
            for (Use &U : P.uses()) {
               auto *UP = dyn_cast<PHINode>(U.getUser());
               if (!UP || UP->getParent() != S || UP->getIncomingBlock(U) != BB)
                  ok = false;
            }
         }
         SmallPtrSet<BasicBlock *, 8> spreds(pred_begin(S), pred_end(S));
         for (BasicBlock *P : predecessors(BB))
            ok &= !spreds.count(P);
         if (!ok)
            continue;
         SmallVector<BasicBlock *, 8> preds(predecessors(BB));
         for (PHINode &SP : S->phis()) {
            Value *V = SP.getIncomingValueForBlock(BB);
            for (BasicBlock *P : preds) {
               auto *VP = dyn_cast<PHINode>(V);
               SP.addIncoming(VP && VP->getParent() == BB ? VP->getIncomingValueForBlock(P) : V, P);
            }
            while (SP.getBasicBlockIndex(BB) >= 0)
               SP.removeIncomingValue(BB, false);
         }
         SmallPtrSet<BasicBlock *, 8> done;
         for (BasicBlock *P : preds) {
            if (done.insert(P).second)
               P->getTerminator()->replaceUsesOfWith(BB, S);
         }
         while (auto *P = dyn_cast<PHINode>(&BB->front())) {
            if (!P->use_empty())
               return false;
            P->eraseFromParent();
         }
         BB->eraseFromParent();
         changed = true;
      }
      /* A block whose only predecessor branches to it unconditionally is
       * merged into it (entry into the first block, the last one into the
       * return block) */
      for (auto it = F->begin(); it != F->end();) {
         BasicBlock *BB = &*it++;
         BasicBlock *P = BB->getSinglePredecessor();
         if (!P || P == BB || BB == &F->getEntryBlock())
            continue;
         auto *br = dyn_cast<BranchInst>(P->getTerminator());
         if (!br || br->isConditional() || br->getSuccessor(0) != BB)
            continue;
         while (auto *phi = dyn_cast<PHINode>(&BB->front())) {
            phi->replaceAllUsesWith(phi->getIncomingValue(0));
            phi->eraseFromParent();
         }
         br->eraseFromParent();
         P->getInstList().splice(P->end(), BB->getInstList());
         /* phi incoming blocks are not uses */
         P->replaceSuccessorsPhiUsesWith(BB, P);
         BB->replaceAllUsesWith(P);
         if (it != F->end() && &*it == BB)
            ++it;
         BB->eraseFromParent();
         changed = true;
      }
   }
   return true;
}

static void
collect_loops(struct exec_list *list, std::vector<loop_info> &loops)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         collect_loops(&nir_cf_node_as_if(node)->then_list, loops);
         collect_loops(&nir_cf_node_as_if(node)->else_list, loops);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *l = nir_cf_node_as_loop(node);
         loop_info li;
         li.loop = l;
         li.first = nir_loop_first_block(l)->index;
         li.last = nir_loop_last_block(l)->index;
         loops.push_back(li);
         collect_loops(&l->body, loops);
      }
   }
}

/* --- outlining (nir_to_air_options::outline) --- */

/* Code that occurs two or more times in identical form (same instructions,
 * constants and structure; only the values flowing in differ), like a
 * SPIR-V function the front end inlined at every call, is emitted once as
 * an internal noinline function and called at each copy: the backend then
 * compiles it once instead of once per copy. A region is a span of
 * consecutive control flow nodes (ifs and loops with the blocks between
 * them) of one list. Exact by construction: the function is the region's
 * own code, every memory access still happens where, when and as often as
 * before, and copies share one function only when LLVM's FunctionComparator
 * finds their bodies identical (a copy nothing matched is inlined back).
 * Candidates: at least OL_MIN_INSTRS instructions, no float ALU op (the fp
 * shape stays as it was), only global memory access (no barrier, subgroup,
 * texture, image, I/O, shared or scratch access), no jump out of it. */
static constexpr unsigned OL_MIN_INSTRS = 64;
/* Start nodes sharing a shape: at most this many of them are paired. These
 * limits change the emitted AIR: bump NIR_TO_AIR_VERSION with them. */
static constexpr unsigned OL_MAX_PAIRING = 256;
/* Span lengths tried per start node (the longest a partner matched, each
 * also one node shorter) */
static constexpr unsigned OL_MAX_LENS = 8;
/* Largest aggregate an outlined function may return (outline_extract):
 * scalar values in all (vector lanes counted), i1 and 64-bit ones among
 * them. Close above what recorded shaders return (36, 3, 3): what the AGX
 * backend takes beyond that is untested. */
static constexpr unsigned OL_MAX_RET_VALUES = 40;
static constexpr unsigned OL_MAX_RET_I1 = 4;
static constexpr unsigned OL_MAX_RET_64 = 4;
/* Encoding work for the candidate spans, in instructions visited: this
 * many per instruction of the shader */
static constexpr uint64_t OL_BUDGET_PER_INSTR = 64;

struct ol_enc {
   /* msl_infer_types of the shader: values it types as float stay out */
   struct hash_table *types = nullptr;
   std::vector<uint64_t> v;
   std::unordered_map<const nir_def *, uint32_t> defs;
   std::vector<nir_def *> def_list;
   std::unordered_map<const nir_block *, uint32_t> blocks;
   std::unordered_map<const nir_def *, uint32_t> ins;
   unsigned instrs = 0;
   unsigned loop_depth = 0;
   bool ok = true;
   /* Phi sources from here are the span's entry edge (loop headers of its
    * first node); loose (shapes only): from anywhere outside */
   const nir_block *entry_pred = nullptr;
   bool loose = false;
};

enum ol_tag : uint64_t {
   OL_ALU = 1, OL_CONST, OL_UNDEF, OL_INTRIN, OL_PHI, OL_JUMP, OL_BLOCK, OL_IF, OL_ELSE, OL_ENDIF,
   OL_LOOP, OL_ENDLOOP, OL_OUT, OL_LIVE,
};

static uint64_t
ol_t(ol_tag t, uint64_t x = 0)
{
   return (uint64_t)t << 56 | x;
}

static bool
ol_number_def(nir_def *d, void *data)
{
   ol_enc *e = (ol_enc *)data;
   if (e->defs.emplace(d, (uint32_t)e->defs.size()).second)
      e->def_list.push_back(d);
   return true;
}

static void ol_number_list(ol_enc &e, struct exec_list *list);

static void
ol_number_node(ol_enc &e, nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *b = nir_cf_node_as_block(node);
      e.blocks.emplace(b, (uint32_t)e.blocks.size());
      nir_foreach_instr(instr, b)
         nir_foreach_def(instr, ol_number_def, &e);
      break;
   }
   case nir_cf_node_if:
      ol_number_list(e, &nir_cf_node_as_if(node)->then_list);
      ol_number_list(e, &nir_cf_node_as_if(node)->else_list);
      break;
   case nir_cf_node_loop:
      ol_number_list(e, &nir_cf_node_as_loop(node)->body);
      break;
   default:
      e.ok = false;
   }
}

static void
ol_number_list(ol_enc &e, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list)
      ol_number_node(e, node);
}

static uint64_t
ol_shape(const nir_def *d)
{
   return d->bit_size << 8 | d->num_components;
}

/* A value used in the region: defined inside (its number), a constant
 * (its value: the backend sees a constant), or an input (numbered by first
 * use) */
static void
ol_src(ol_enc &e, nir_def *d)
{
   auto it = e.defs.find(d);
   if (it != e.defs.end()) {
      e.v.push_back(1ull << 32 | it->second);
      return;
   }
   nir_instr *pi = nir_def_instr(d);
   if (pi->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(pi);
      e.v.push_back(2ull << 32 | ol_shape(d));
      for (unsigned c = 0; c < d->num_components; c++)
         e.v.push_back(nir_const_value_as_uint(lc->value[c], d->bit_size));
      return;
   }
   if (pi->type == nir_instr_type_undef) {
      e.v.push_back(3ull << 32 | ol_shape(d));
      return;
   }
   auto in = e.ins.emplace(d, (uint32_t)e.ins.size());
   e.v.push_back(4ull << 32 | in.first->second);
   e.v.push_back(ol_shape(d));
}

static bool
ol_is_float(nir_alu_type t)
{
   return nir_alu_type_get_base_type(t) == nir_type_float;
}

static void
ol_instr(ol_enc &e, nir_instr *instr)
{
   e.instrs++;
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const nir_op_info *info = &nir_op_infos[alu->op];
      if (ol_is_float(info->output_type)) {
         e.ok = false;
         return;
      }
      for (unsigned i = 0; i < info->num_inputs; i++) {
         if (ol_is_float(info->input_types[i]) ||
             (e.types && msl_types_src_is_float(e.types, &alu->src[i].src))) {
            e.ok = false;
            return;
         }
      }
      e.v.push_back(ol_t(OL_ALU, alu->op));
      e.v.push_back(ol_shape(&alu->def) | (uint64_t)alu->no_signed_wrap << 32 |
                    (uint64_t)alu->no_unsigned_wrap << 33 | (uint64_t)alu->fp_math_ctrl << 40);
      for (unsigned i = 0; i < info->num_inputs; i++) {
         ol_src(e, alu->src[i].src.ssa);
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); c++)
            e.v.push_back(alu->src[i].swizzle[c]);
      }
      break;
   }
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      e.v.push_back(ol_t(OL_CONST, ol_shape(&lc->def)));
      for (unsigned c = 0; c < lc->def.num_components; c++)
         e.v.push_back(nir_const_value_as_uint(lc->value[c], lc->def.bit_size));
      break;
   }
   case nir_instr_type_undef:
      e.v.push_back(ol_t(OL_UNDEF, ol_shape(&nir_instr_as_undef(instr)->def)));
      break;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      switch (in->intrinsic) {
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_global_constant_offset:
      case nir_intrinsic_load_global_constant_bounded:
      case nir_intrinsic_store_global:
      case nir_intrinsic_global_atomic:
      case nir_intrinsic_global_atomic_swap:
      case nir_intrinsic_load_buffer_ptr_kk:
      /* Compute system values: the kernel's arguments */
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_num_workgroups:
         break;
      /* Nothing convergent (barriers, subgroup ops, derivatives, texture
       * sampling): the helpers are not marked convergent */
      default:
         e.ok = false;
         return;
      }
      const nir_intrinsic_info *info = &nir_intrinsic_infos[in->intrinsic];
      e.v.push_back(ol_t(OL_INTRIN, in->intrinsic));
      e.v.push_back(in->num_components);
      if (info->has_dest)
         e.v.push_back(ol_shape(&in->def));
      for (unsigned i = 0; i < info->num_indices; i++)
         e.v.push_back(in->const_index[i]);
      for (unsigned i = 0; i < info->num_srcs; i++)
         ol_src(e, in->src[i].ssa);
      break;
   }
   case nir_instr_type_phi: {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      e.v.push_back(ol_t(OL_PHI, ol_shape(&phi->def)));
      std::vector<std::pair<uint32_t, nir_def *>> srcs;
      nir_foreach_phi_src(ps, phi) {
         if (e.types && msl_types_src_is_float(e.types, &ps->src)) {
            e.ok = false;
            return;
         }
         auto b = e.blocks.find(ps->pred);
         if (b != e.blocks.end()) {
            srcs.push_back({b->second, ps->src.ssa});
         } else if (ps->pred == e.entry_pred || e.loose) {
            srcs.push_back({UINT32_MAX, ps->src.ssa});
         } else {
            e.ok = false;
            return;
         }
      }
      std::sort(srcs.begin(), srcs.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });
      for (auto &s : srcs) {
         e.v.push_back(s.first);
         ol_src(e, s.second);
      }
      break;
   }
   case nir_instr_type_jump: {
      nir_jump_instr *j = nir_instr_as_jump(instr);
      if ((j->type != nir_jump_break && j->type != nir_jump_continue) || !e.loop_depth) {
         e.ok = false;
         return;
      }
      e.v.push_back(ol_t(OL_JUMP, j->type));
      break;
   }
   default:
      e.ok = false;
   }
}

static void ol_list(ol_enc &e, struct exec_list *list);

static void
ol_node(ol_enc &e, nir_cf_node *node)
{
   if (!e.ok)
      return;
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *b = nir_cf_node_as_block(node);
      e.v.push_back(ol_t(OL_BLOCK, e.blocks[b]));
      nir_foreach_instr(instr, b) {
         ol_instr(e, instr);
         if (!e.ok)
            return;
      }
      break;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      e.v.push_back(ol_t(OL_IF));
      ol_src(e, nif->condition.ssa);
      ol_list(e, &nif->then_list);
      e.v.push_back(ol_t(OL_ELSE));
      ol_list(e, &nif->else_list);
      e.v.push_back(ol_t(OL_ENDIF));
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      if (nir_loop_has_continue_construct(loop)) {
         e.ok = false;
         return;
      }
      e.v.push_back(ol_t(OL_LOOP, loop->control));
      e.loop_depth++;
      ol_list(e, &loop->body);
      e.loop_depth--;
      e.v.push_back(ol_t(OL_ENDLOOP));
      break;
   }
   default:
      e.ok = false;
   }
}

static void
ol_list(ol_enc &e, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list)
      ol_node(e, node);
}

static bool
ol_inside_if(const ol_enc &e, nir_if *nif)
{
   return e.blocks.count(nir_if_first_then_block(nif)) != 0;
}

/* The canonical form of the span first..last (consecutive nodes of one
 * list). outputs: also what it hands on, the phis of the block after it
 * (their values from inside) and the values used after it. */
static bool
ol_encode(nir_cf_node *first, nir_cf_node *last, bool outputs, ol_enc &e)
{
   if (nir_stopped())
      throw bail{"stopped", ""};
   nir_cf_node *before = nir_cf_node_prev(first);
   if (before && before->type == nir_cf_node_block)
      e.entry_pred = nir_cf_node_as_block(before);
   for (nir_cf_node *n = first;; n = nir_cf_node_next(n)) {
      ol_number_node(e, n);
      if (n == last)
         break;
   }
   for (nir_cf_node *n = first;; n = nir_cf_node_next(n)) {
      ol_node(e, n);
      if (n == last || !e.ok)
         break;
   }
   if (!e.ok || !outputs)
      return e.ok;
   nir_cf_node *after = nir_cf_node_next(last);
   if (!after || after->type != nir_cf_node_block)
      return false;
   e.v.push_back(ol_t(OL_OUT));
   nir_foreach_phi(phi, nir_cf_node_as_block(after)) {
      std::vector<std::pair<uint32_t, nir_def *>> srcs;
      nir_foreach_phi_src(ps, phi) {
         auto b = e.blocks.find(ps->pred);
         if (b != e.blocks.end())
            srcs.push_back({b->second, ps->src.ssa});
      }
      std::sort(srcs.begin(), srcs.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });
      e.v.push_back(ol_shape(&phi->def) << 8 | srcs.size());
      for (auto &s : srcs) {
         e.v.push_back(s.first);
         ol_src(e, s.second);
      }
   }
   /* Values used past the span (other than by those phis) */
   nir_block *after_b = nir_cf_node_as_block(after);
   for (unsigned i = 0; i < e.def_list.size(); i++) {
      bool live = false;
      nir_foreach_use_including_if(s, e.def_list[i]) {
         if (nir_src_is_if(s)) {
            live |= !ol_inside_if(e, nir_src_use_if(s));
            continue;
         }
         nir_instr *ui = nir_src_use_instr(s);
         if (e.blocks.count(ui->block))
            continue;
         if (ui->type == nir_instr_type_phi && ui->block == after_b)
            continue;
         live = true;
      }
      if (live)
         e.v.push_back(ol_t(OL_LIVE, i));
   }
   return true;
}

static uint64_t
ol_hash(const std::vector<uint64_t> &v)
{
   uint64_t h = 1469598103934665603ull;
   for (uint64_t x : v)
      h = (h ^ x) * 1099511628211ull;
   return h;
}

void
air_emitter::outline_scan()
{
   struct cand {
      ol_span s;
      unsigned instrs;
   };
   std::vector<std::vector<cand>> classes;

   /* Per list: the shape of each if/loop node and of the block after it.
    * Runs of equal shapes at two places (in one list or in two) are the
    * spans tried. */
   struct olist {
      std::vector<nir_cf_node *> nd;
      std::vector<uint64_t> sh, bh;
      std::vector<bool> valid;
      std::vector<std::vector<unsigned>> lens;
   };
   std::vector<olist> lists;
   std::function<void(struct exec_list *)> walk = [&](struct exec_list *list) {
      olist l;
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            walk(&nir_cf_node_as_if(node)->then_list);
            walk(&nir_cf_node_as_if(node)->else_list);
            l.nd.push_back(node);
         } else if (node->type == nir_cf_node_loop) {
            walk(&nir_cf_node_as_loop(node)->body);
            l.nd.push_back(node);
         }
      }
      const unsigned k = l.nd.size();
      if (k == 0)
         return;
      l.sh.resize(k);
      l.bh.resize(k);
      l.valid.resize(k);
      l.lens.resize(k);
      for (unsigned i = 0; i < k; i++) {
         ol_enc e;
         e.types = msl_types;
         l.valid[i] = ol_encode(l.nd[i], l.nd[i], false, e);
         l.sh[i] = ol_hash(e.v);
         nir_cf_node *b = nir_cf_node_next(l.nd[i]);
         ol_enc eb;
         eb.types = msl_types;
         eb.loose = true;
         /* 0: never equal (see below) */
         l.bh[i] = b && i + 1 < k && ol_encode(b, b, false, eb) ? ol_hash(eb.v) | 1 : 0;
      }
      lists.push_back(std::move(l));
   };
   walk(&impl->body);

   std::unordered_map<uint64_t, std::vector<std::pair<unsigned, unsigned>>> by;
   for (unsigned li = 0; li < lists.size(); li++) {
      for (unsigned i = 0; i < lists[li].nd.size(); i++) {
         if (lists[li].valid[i])
            by[lists[li].sh[i]].push_back({li, i});
      }
   }
   for (auto &g : by) {
      /* Shapes with more copies: the first OL_MAX_PAIRING are paired */
      const unsigned gn = std::min<size_t>(g.second.size(), OL_MAX_PAIRING);
      for (unsigned a = 0; a < gn; a++) {
         for (unsigned b = a + 1; b < gn; b++) {
            olist &A = lists[g.second[a].first], &Bl = lists[g.second[b].first];
            const unsigned i = g.second[a].second, j = g.second[b].second;
            const bool same = &A == &Bl;
            unsigned t = 1;
            while (i + t < A.nd.size() && j + t < Bl.nd.size() && (!same || i + t < j) &&
                   A.valid[i + t] && Bl.valid[j + t] && A.sh[i + t] == Bl.sh[j + t] &&
                   A.bh[i + t - 1] && A.bh[i + t - 1] == Bl.bh[j + t - 1])
               t++;
            A.lens[i].push_back(t);
            Bl.lens[j].push_back(t);
         }
      }
   }
   /* Candidate spans. A first pass keeps one hash per encoding; only the
    * spans whose hash repeats are encoded again in full and grouped
    * exactly. The encoding work is bounded per shader. */
   uint64_t shader_instrs = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block)
         shader_instrs++;
   }
   uint64_t budget = shader_instrs * OL_BUDGET_PER_INSTR, spent = 0;
   struct hcand {
      ol_span s;
      uint64_t h;
   };
   std::vector<hcand> hc;
   for (olist &l : lists) {
      for (unsigned i = 0; i < l.nd.size() && spent < budget; i++) {
         std::vector<unsigned> &ls = l.lens[i];
         const size_t n = ls.size();
         for (size_t x = 0; x < n; x++) {
            if (ls[x] > 1)
               ls.push_back(ls[x] - 1);
         }
         std::sort(ls.begin(), ls.end(), std::greater<unsigned>());
         ls.erase(std::unique(ls.begin(), ls.end()), ls.end());
         if (ls.size() > OL_MAX_LENS)
            ls.resize(OL_MAX_LENS);
         for (unsigned t : ls) {
            ol_enc e;
            e.types = msl_types;
            const bool ok = ol_encode(l.nd[i], l.nd[i + t - 1], true, e);
            spent += e.defs.size() + e.instrs;
            if (ok && e.instrs >= OL_MIN_INSTRS)
               hc.push_back({{l.nd[i], l.nd[i + t - 1]}, ol_hash(e.v)});
            if (spent >= budget)
               break;
         }
      }
   }
   std::unordered_map<uint64_t, std::vector<unsigned>> by_hash;
   for (unsigned c = 0; c < hc.size(); c++)
      by_hash[hc[c].h].push_back(c);
   for (auto &g : by_hash) {
      if (g.second.size() < 2)
         continue;
      std::map<std::vector<uint64_t>, unsigned> ids;
      for (unsigned c : g.second) {
         ol_enc e;
         e.types = msl_types;
         ol_encode(hc[c].s.first, hc[c].s.last, true, e);
         auto id = ids.emplace(std::move(e.v), (unsigned)classes.size());
         if (id.second)
            classes.emplace_back();
         classes[id.first->second].push_back({hc[c].s, e.instrs});
      }
   }

   /* Largest saving first ((copies - 1) * size); a span never overlaps or
    * nests in one already taken */
   std::vector<unsigned> order;
   for (unsigned c = 0; c < classes.size(); c++) {
      if (classes[c].size() >= 2)
         order.push_back(c);
   }
   std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
      return (uint64_t)(classes[a].size() - 1) * classes[a][0].instrs >
             (uint64_t)(classes[b].size() - 1) * classes[b][0].instrs;
   });
   std::unordered_set<const nir_cf_node *> taken, has_taken;
   auto conflicts = [&](const ol_span &s) {
      for (nir_cf_node *n = s.first;; n = nir_cf_node_next(n)) {
         if (taken.count(n) || has_taken.count(n))
            return true;
         if (n == s.last)
            break;
      }
      for (nir_cf_node *p = s.first->parent; p; p = p->parent) {
         if (taken.count(p))
            return true;
      }
      return false;
   };
   unsigned cand_count = 0;
   for (auto &c : classes)
      cand_count += c.size();
   for (unsigned c : order) {
      std::vector<ol_span> g;
      std::unordered_set<const nir_cf_node *> in_class;
      for (auto &m : classes[c]) {
         if (conflicts(m.s))
            continue;
         /* Copies of one class may overlap each other */
         bool clash = false;
         for (nir_cf_node *x = m.s.first;; x = nir_cf_node_next(x)) {
            clash |= in_class.count(x) != 0;
            if (x == m.s.last)
               break;
         }
         if (clash)
            continue;
         for (nir_cf_node *x = m.s.first;; x = nir_cf_node_next(x)) {
            in_class.insert(x);
            if (x == m.s.last)
               break;
         }
         g.push_back(m.s);
      }
      if (g.size() < 2)
         continue;
      for (auto &s : g) {
         for (nir_cf_node *n = s.first;; n = nir_cf_node_next(n)) {
            taken.insert(n);
            if (n == s.last)
               break;
         }
         for (nir_cf_node *p = s.first->parent; p; p = p->parent)
            has_taken.insert(p);
      }
      if (getenv("MESA_KK_AIR_DEBUG")) {
         unsigned nn = 0;
         for (nir_cf_node *n = g[0].first;; n = nir_cf_node_next(n)) {
            nn++;
            if (n == g[0].last)
               break;
         }
         fprintf(stderr, "kkair outline chose class %u: copies=%zu of %zu instrs=%u nodes=%u\n", c, g.size(),
                 classes[c].size(), classes[c][0].instrs, nn);
      }
      ol_groups.push_back(std::move(g));
   }
   if (getenv("MESA_KK_AIR_DEBUG")) {
      unsigned rep = 0, spans = 0;
      for (auto &g : ol_groups)
         spans += g.size();
      for (unsigned c : order)
         rep += classes[c].size() >= 2;
      fprintf(stderr, "kkair outline scan: instrs=%llu encoded=%llu (budget %llu) spans_hashed=%zu "
                      "candidates=%u classes=%zu repeated=%u chosen_groups=%zu spans=%u\n",
              (unsigned long long)shader_instrs, (unsigned long long)spent, (unsigned long long)budget,
              hc.size(), cand_count, classes.size(), rep, ol_groups.size(), spans);
   }
}

/* Moves one span's blocks into a new function and calls it in their place.
 * Returns the function, or nullptr when the emitted span is not the
 * single-entry shape expected (then nothing but a block split changed). */
Function *
air_emitter::outline_extract(const ol_span &r, CallInst **callp)
{
   nir_cf_node *before = nir_cf_node_prev(r.first), *after = nir_cf_node_next(r.last);
   if (!before || !after || before->type != nir_cf_node_block || after->type != nir_cf_node_block)
      return nullptr;
   BasicBlock *pe = bb_end[nir_cf_node_as_block(before)->index];
   BasicBlock *merge_bb = bb_start[nir_cf_node_as_block(after)->index];
   if (!pe || !merge_bb || pe->getParent() != F || merge_bb->getParent() != F || !pe->getTerminator())
      return nullptr;
   /* The span's entry: the branch that enters it, in a block of its own */
   BasicBlock *entry_bb = pe->splitBasicBlock(pe->getTerminator(), "ol_entry");
   bb_end[nir_cf_node_as_block(before)->index] = pe;

   /* KK_WORKAROUND_2's loop exit is the one other way out */
   SmallPtrSet<BasicBlock *, 4> exits;
   if (wa2_exit)
      exits.insert(wa2_exit);
   if (ret_bb)
      exits.insert(ret_bb);
   SmallPtrSet<BasicBlock *, 32> blocks;
   SmallVector<BasicBlock *, 64> work = {entry_bb};
   blocks.insert(entry_bb);
   BasicBlock *exit_bb = nullptr;
   while (!work.empty()) {
      BasicBlock *bb = work.pop_back_val();
      Instruction *t = bb->getTerminator();
      if (!t || isa<ReturnInst>(t) || isa<UnreachableInst>(t))
         return nullptr;
      for (BasicBlock *s : successors(bb)) {
         if (s == merge_bb)
            continue;
         if (exits.count(s)) {
            if (exit_bb && exit_bb != s)
               return nullptr;
            exit_bb = s;
            continue;
         }
         if (s == entry_bb || s == &F->getEntryBlock())
            return nullptr;
         if (blocks.insert(s).second)
            work.push_back(s);
      }
   }
   if (exit_bb && !exit_bb->phis().empty())
      return nullptr;
   SmallVector<BasicBlock *, 64> order = {entry_bb};
   for (BasicBlock &bb : *F) {
      if (&bb != entry_bb && blocks.count(&bb))
         order.push_back(&bb);
   }
   auto merge_use = [&](Use &u) {
      auto *p = dyn_cast<PHINode>(u.getUser());
      return p && p->getParent() == merge_bb && blocks.count(p->getIncomingBlock(u));
   };
   SetVector<Instruction *> live;
   for (BasicBlock *bb : order) {
      if (bb != entry_bb) {
         for (BasicBlock *p : predecessors(bb)) {
            if (!blocks.count(p))
               return nullptr;
         }
      }
      for (Instruction &I : *bb) {
         if (isa<AllocaInst>(I))
            return nullptr;
         for (Use &u : I.uses()) {
            auto *ui = dyn_cast<Instruction>(u.getUser());
            if (!ui)
               return nullptr;
            if (!blocks.count(ui->getParent()) && !merge_use(u))
               live.insert(&I);
         }
      }
   }

   /* Outputs: the merge phis' values from the span, then the values used
    * past it */
   struct ol_out {
      PHINode *phi;
      SmallVector<std::pair<BasicBlock *, Value *>, 2> in;
   };
   std::vector<ol_out> outs_;
   for (PHINode &p : merge_bb->phis()) {
      ol_out o{&p, {}};
      for (unsigned k = 0; k < p.getNumIncomingValues(); k++) {
         if (blocks.count(p.getIncomingBlock(k)))
            o.in.push_back({p.getIncomingBlock(k), p.getIncomingValue(k)});
      }
      if (!o.in.empty())
         outs_.push_back(std::move(o));
   }

   /* Inputs: values from outside, in order of first use */
   SetVector<Value *> inputs;
   auto consider = [&](Value *v) {
      if (isa<Argument>(v))
         inputs.insert(v);
      else if (auto *I = dyn_cast<Instruction>(v); I && !blocks.count(I->getParent()))
         inputs.insert(v);
   };
   for (BasicBlock *bb : order) {
      for (Instruction &I : *bb) {
         for (Value *op : I.operands())
            consider(op);
      }
   }
   for (auto &o : outs_) {
      for (auto &p : o.in)
         consider(p.second);
   }
   for (Value *v : inputs) {
      if (v->getType()->isPointerTy())
         return nullptr;
   }
   for (Instruction *I : live) {
      if (I->getType()->isPointerTy() || I->getType()->isVoidTy())
         return nullptr;
   }

   SmallVector<Type *, 16> argt;
   for (Value *v : inputs)
      argt.push_back(v->getType());
   SmallVector<Type *, 8> rett;
   for (auto &o : outs_)
      rett.push_back(o.phi->getType());
   for (Instruction *I : live)
      rett.push_back(I->getType());
   if (exit_bb)
      rett.push_back(i1);
   /* The AGX backend aborts the whole compiler service ("unable to
    * translate instruction: ret") on some large returned aggregates: a
    * mesh shader's kk_outlined returning 34 values, 11 of them i1 and 11
    * i64, did; the largest any recorded OoT/MKW shader returns are 36
    * values, at most 3 i1 and 3 i64. Bigger spans stay inline. */
   {
      unsigned n = 0, n1 = 0, n64 = 0;
      for (Type *t : rett) {
         const unsigned lanes = isa<FixedVectorType>(t) ? cast<FixedVectorType>(t)->getNumElements() : 1;
         Type *e = t->getScalarType();
         n += lanes;
         n1 += e->isIntegerTy(1) ? lanes : 0;
         n64 += e->isIntegerTy(64) || e->isDoubleTy() ? lanes : 0;
      }
      if (n > OL_MAX_RET_VALUES || n1 > OL_MAX_RET_I1 || n64 > OL_MAX_RET_64) {
         if (getenv("MESA_KK_AIR_DEBUG"))
            fprintf(stderr, "kkair outline: return of %u values (%u i1, %u 64-bit) too large, kept inline\n", n,
                    n1, n64);
         return nullptr;
      }
   }
   Type *rt = rett.empty() ? voidt : (Type *)StructType::get(C, rett);

   Function *h = Function::Create(FunctionType::get(rt, argt, false), GlobalValue::InternalLinkage,
                                  "kk_outlined", M.get());
   h->setCallingConv(CallingConv::Fast);
   for (const Attribute &a : F->getAttributes().getFnAttrs()) {
      if (a.isStringAttribute())
         h->addFnAttr(a);
   }
   h->addFnAttr(Attribute::NoInline);
   h->addFnAttr(Attribute::NoUnwind);

   for (BasicBlock *bb : order)
      h->getBasicBlockList().splice(h->end(), F->getBasicBlockList(), bb);
   DenseMap<Value *, unsigned> arg_of;
   for (unsigned i = 0; i < inputs.size(); i++) {
      arg_of[inputs[i]] = i;
      inputs[i]->replaceUsesWithIf(h->getArg(i), [&](Use &u) {
         auto *ui = dyn_cast<Instruction>(u.getUser());
         return ui && ui->getFunction() == h;
      });
   }
   auto mapv = [&](Value *v) -> Value * {
      auto it = arg_of.find(v);
      return it != arg_of.end() ? (Value *)h->getArg(it->second) : v;
   };

   BasicBlock *out_bb = BasicBlock::Create(C, "ol_out", h);
   BasicBlock *nc_bb = exit_bb ? BasicBlock::Create(C, "ol_exit", h) : nullptr;
   for (BasicBlock *bb : order) {
      Instruction *t = bb->getTerminator();
      for (unsigned s = 0; s < t->getNumSuccessors(); s++) {
         if (t->getSuccessor(s) == merge_bb)
            t->setSuccessor(s, out_bb);
         else if (exit_bb && t->getSuccessor(s) == exit_bb)
            t->setSuccessor(s, nc_bb);
      }
   }
   IRBuilder<> OB(out_bb);
   SmallVector<Value *, 8> vals;
   for (auto &o : outs_) {
      if (o.in.size() == 1) {
         vals.push_back(mapv(o.in[0].second));
      } else {
         PHINode *p = OB.CreatePHI(o.phi->getType(), o.in.size());
         for (auto &in : o.in)
            p->addIncoming(mapv(in.second), in.first);
         vals.push_back(p);
      }
   }
   for (Instruction *I : live)
      vals.push_back(I);
   if (rt->isVoidTy()) {
      OB.CreateRetVoid();
   } else {
      Value *rv = UndefValue::get(rt);
      for (unsigned k = 0; k < vals.size(); k++)
         rv = OB.CreateInsertValue(rv, vals[k], {k});
      if (exit_bb)
         rv = OB.CreateInsertValue(rv, ConstantInt::getFalse(C), {(unsigned)vals.size()});
      OB.CreateRet(rv);
   }
   if (nc_bb) {
      IRBuilder<> NB(nc_bb);
      NB.CreateRet(NB.CreateInsertValue(UndefValue::get(rt), ConstantInt::getTrue(C),
                                        {(unsigned)vals.size()}));
   }

   BasicBlock *call_bb = BasicBlock::Create(C, "ol_call", F, merge_bb);
   IRBuilder<> CB(call_bb);
   CallInst *ci = CB.CreateCall(h, inputs.getArrayRef());
   ci->setCallingConv(CallingConv::Fast);
   for (unsigned k = 0; k < outs_.size(); k++) {
      PHINode *p = outs_[k].phi;
      for (unsigned j = p->getNumIncomingValues(); j-- > 0;) {
         if (blocks.count(p->getIncomingBlock(j)))
            p->removeIncomingValue(j, false);
      }
      p->addIncoming(CB.CreateExtractValue(ci, {k}), call_bb);
   }
   for (unsigned k = 0; k < live.size(); k++) {
      Value *ev = CB.CreateExtractValue(ci, {(unsigned)outs_.size() + k});
      live[k]->replaceUsesWithIf(ev, [&](Use &u) {
         auto *ui = dyn_cast<Instruction>(u.getUser());
         return ui && ui->getFunction() == F;
      });
   }
   if (exit_bb)
      CB.CreateCondBr(CB.CreateExtractValue(ci, {(unsigned)vals.size()}), exit_bb, merge_bb);
   else
      CB.CreateBr(merge_bb);
   pe->getTerminator()->replaceSuccessorWith(entry_bb, call_bb);
   *callp = ci;
   return h;
}

/* InlineFunction leaves the returned struct as insertvalue/extractvalue
 * pairs: each field read becomes the value written (non-fast-math shaders
 * get no pre-optimisation to clean them up) */
static void
ol_fold_struct(Function *F)
{
   SmallVector<Instruction *, 32> dead;
   for (BasicBlock &bb : *F) {
      for (Instruction &I : bb) {
         auto *ev = dyn_cast<ExtractValueInst>(&I);
         if (!ev)
            continue;
         if (Value *v = FindInsertedValue(ev->getAggregateOperand(), ev->getIndices())) {
            ev->replaceAllUsesWith(v);
            dead.push_back(ev);
         }
      }
   }
   for (Instruction *I : dead)
      I->eraseFromParent();
   bool changed = true;
   while (changed) {
      changed = false;
      for (BasicBlock &bb : *F) {
         for (auto it = bb.begin(); it != bb.end();) {
            Instruction &I = *it++;
            if (isa<InsertValueInst>(I) && I.use_empty()) {
               I.eraseFromParent();
               changed = true;
            }
         }
      }
   }
}

void
air_emitter::outline_apply()
{
   unsigned spans = 0, extracted = 0, functions = 0, calls = 0, inlined = 0, loop_calls = 0;
   for (auto &g : ol_groups) {
      /* Debug count: calls of a function that holds a loop */
      bool has_loop = false;
      for (nir_cf_node *n = g[0].first;; n = nir_cf_node_next(n)) {
         nir_foreach_block_in_cf_node(blk, n)
            has_loop |= blk->cf_node.parent->type == nir_cf_node_loop;
         if (n == g[0].last)
            break;
      }
      std::vector<std::pair<Function *, std::vector<CallInst *>>> uniq;
      for (auto &r : g) {
         spans++;
         CallInst *ci = nullptr;
         Function *h = outline_extract(r, &ci);
         if (!h)
            continue;
         extracted++;
         bool merged = false;
         for (auto &u : uniq) {
            GlobalNumberState gn;
            if (FunctionComparator(u.first, h, &gn).compare() == 0) {
               ci->setCalledFunction(u.first);
               h->eraseFromParent();
               u.second.push_back(ci);
               merged = true;
               break;
            }
         }
         if (!merged)
            uniq.push_back({h, {ci}});
      }
      /* A body no other copy matched: back where it was */
      for (auto &u : uniq) {
         if (u.second.size() > 1) {
            functions++;
            calls += u.second.size();
            loop_calls += has_loop ? u.second.size() : 0;
            continue;
         }
         InlineFunctionInfo ifi;
         if (InlineFunction(*u.second[0], ifi).isSuccess()) {
            u.first->eraseFromParent();
            inlined++;
         } else {
            functions++;
            calls++;
         }
      }
   }
   if (inlined)
      ol_fold_struct(F);
   if (getenv("MESA_KK_AIR_DEBUG"))
      fprintf(stderr, "kkair outline: groups=%zu spans=%u extracted=%u functions=%u calls=%u loop_calls=%u "
                      "inlined_back=%u\n",
              ol_groups.size(), spans, extracted, functions, calls, loop_calls, inlined);
}

/* --- metadata --- */

void
air_emitter::finish_metadata()
{
   auto S = [&](StringRef s) -> Metadata * { return MDString::get(C, s); };
   auto N = [&](int v) -> Metadata * { return ConstantAsMetadata::get(ConstantInt::get(i32, v)); };

   M->addModuleFlag(Module::Warning, "SDK Version",
                    ConstantDataArray::get(C, ArrayRef<uint32_t>{opts.os_major >= 27 ? 27u : 26u, 0u}));
   M->addModuleFlag(Module::Error, "wchar_size", 4);
   M->addModuleFlag(Module::Max, "frame-pointer", 2);
   M->addModuleFlag(Module::Max, "air.max_device_buffers", 31);
   M->addModuleFlag(Module::Max, "air.max_constant_buffers", 31);
   M->addModuleFlag(Module::Max, "air.max_threadgroup_buffers", 31);
   M->addModuleFlag(Module::Max, "air.max_textures", 128);
   M->addModuleFlag(Module::Max, "air.max_read_write_textures", 8);
   M->addModuleFlag(Module::Max, "air.max_samplers", 16);

   SmallVector<Metadata *, 12> argmd;
   unsigned idx = 0;
   SmallVector<Metadata *, 12> outmd;
   if (gfx) {
      unsigned i;
      BITSET_FOREACH_SET(i, gfx_sv, SYSTEM_VALUE_MAX) {
         for (auto &e : gfx_sysval_table) {
            if (e.sv != (gl_system_value)i)
               continue;
            SmallVector<Metadata *, 10> md = {N(idx), S(e.attr)};
            if (e.q0)
               md.push_back(S(e.q0));
            if (e.q1)
               md.push_back(S(e.q1));
            if (e.sv == SYSTEM_VALUE_SAMPLE_MASK_IN && nir->info.fs.post_depth_coverage)
               md.push_back(S("air.post_depth_coverage"));
            md.append({S("air.arg_type_name"), S(e.type), S("air.arg_name"), S(e.name)});
            argmd.push_back(MDNode::get(C, md));
            idx++;
         }
      }
      for (auto &m : ins) {
         SmallVector<Metadata *, 12> md = {N(idx)};
         md.append(m.md.begin(), m.md.end());
         md.append({S("air.arg_type_name"), S(m.tyname), S("air.arg_name"), S(m.name)});
         argmd.push_back(MDNode::get(C, md));
         idx++;
      }
      for (auto &m : outs) {
         SmallVector<Metadata *, 12> md(m.md.begin(), m.md.end());
         md.append({S("air.arg_type_name"), S(m.tyname), S("air.arg_name"), S(m.name)});
         outmd.push_back(MDNode::get(C, md));
      }
   } else {
      for (unsigned i : cs_sv) {
         auto &e = sysval_table[i];
         argmd.push_back(MDNode::get(C, {N(idx), S(e.attr), S("air.arg_type_name"), S(e.type),
                                         S("air.arg_name"), S(e.name)}));
         idx++;
      }
      if (payload) {
         argmd.push_back(MDNode::get(C, {N(idx), S("air.payload"), S("air.arg_type_size"), N(1),
                                         S("air.arg_type_align_size"), N(1), S("air.arg_type_name"),
                                         S("uchar"), S("air.arg_name"), S("payload")}));
         idx++;
      }
      if (mesh) {
         SmallVector<Metadata *, 8> vm, pm;
         auto mmd = [&](const mesh_member &m) -> Metadata * {
            SmallVector<Metadata *, 8> md;
            switch (m.kind) {
            case mesh_member::POSITION: md.push_back(S("air.position")); break;
            case mesh_member::POINT_SIZE: md.push_back(S("air.point_size")); break;
            case mesh_member::VERTEX_DATA:
               md.append({S("air.mesh_vertex_data"), N(m.data_index), S("user(" + m.name + ")")});
               break;
            case mesh_member::PRIM_DATA:
               md.append({S("air.mesh_primitive_data"), N(m.data_index), S("user(" + m.name + ")")});
               break;
            case mesh_member::CULLED: md.push_back(S("air.primitive_culled")); break;
            case mesh_member::PRIM_ID: md.push_back(S("air.primitive_id")); break;
            case mesh_member::VIEWPORT: md.push_back(S("air.viewport_array_index")); break;
            case mesh_member::LAYER: md.push_back(S("air.render_target_array_index")); break;
            }
            md.append({S("air.arg_type_name"), S(m.tyname), S("air.arg_name"), S(m.name)});
            return MDNode::get(C, md);
         };
         for (auto &m : vmem)
            vm.push_back(mmd(m));
         for (auto &m : pmem)
            pm.push_back(mmd(m));
         const unsigned maxv = nir->info.mesh.max_vertices_out, maxp = nir->info.mesh.max_primitives_out;
         Metadata *ti = MDNode::get(C, {S("air.mesh_type_info"), MDNode::get(C, vm), MDNode::get(C, pm),
                                        N(maxv), N(maxp),
                                        S(std::string("air.") + msl_mesh_topology(nir))});
         argmd.push_back(MDNode::get(
            C, {N(idx), S("air.mesh"), ti, S("air.arg_type_name"),
                S("mesh<VertexOut, PrimitiveOut, " + std::to_string(maxv) + ", " +
                  std::to_string(maxp) + ", " + msl_mesh_topology(nir) + ">"),
                S("air.arg_name"), S("mesh_out")}));
         idx++;
      }
      if (task) {
         argmd.push_back(MDNode::get(C, {N(idx), S("air.mesh_grid_properties"), S("air.arg_type_name"),
                                         S("mesh_grid_properties"), S("air.arg_name"), S("mesh_grid")}));
         idx++;
      }
   }
   Metadata *contents = MDNode::get(C, {N(0), N(8), N(1), S("ulong"), S("contents")});
   argmd.push_back(MDNode::get(C, {N(idx), S("air.buffer"), S("air.buffer_size"), N(8),
                                   S("air.location_index"), N(0), N(1), S("air.read"),
                                   S("air.address_space"), N(2), S("air.struct_type_info"),
                                   contents, S("air.arg_type_size"), N(8),
                                   S("air.arg_type_align_size"), N(8), S("air.arg_type_name"),
                                   S("Buffer"), S("air.arg_name"), S("buf0")}));
   idx++;
   Metadata *smp = MDNode::get(C, {N(0), S("air.sampler"), S("air.location_index"), N(0), N(1),
                                   S("air.arg_type_name"), S("sampler"), S("air.arg_name"),
                                   S("handles")});
   Metadata *handles = MDNode::get(C, {N(0), N(8), N(4096), S("sampler"), S("handles"),
                                       S("air.indirect_argument"), smp});
   argmd.push_back(MDNode::get(C, {N(idx), S("air.indirect_buffer"), S("air.buffer_size"),
                                   N(32768), S("air.location_index"), N(1), N(1), S("air.read"),
                                   S("air.address_space"), N(2), S("air.struct_type_info"),
                                   handles, S("air.arg_type_size"), N(32768),
                                   S("air.arg_type_align_size"), N(8), S("air.arg_type_name"),
                                   S("SamplerTable"), S("air.arg_name"), S("sampler_table")}));
   idx++;
   if (uses_per_draw && (gfx || mesh || task))
      argmd.push_back(MDNode::get(C, {N(idx), S("air.buffer"), S("air.buffer_size"), N(8),
                                      S("air.location_index"), N(2), N(1), S("air.read"),
                                      S("air.address_space"), N(2), S("air.struct_type_info"),
                                      contents, S("air.arg_type_size"), N(8),
                                      S("air.arg_type_align_size"), N(8), S("air.arg_type_name"),
                                      S("Buffer"), S("air.arg_name"), S("per_draw")}));

   /* Apple's frontend marks the arguments a function never reads
    * air.arg_unused (stage 1 kernels keep their form): a declared but unused
    * [[sample_id]] (nir_to_msl adds it for the sample mask) then does not
    * make the fragment shader run per sample */
   if (gfx || mesh || task) {
      if (argmd.size() != F->arg_size())
         fail("argument metadata count");
      /* The root table and per-draw addresses are computed up front:
       * dropped when nothing used them, so the buffers count as unused */
      auto drop = [](Value *v) {
         while (auto *I = dyn_cast_or_null<Instruction>(v)) {
            if (!I->use_empty())
               return;
            Value *op = I->getNumOperands() ? I->getOperand(0) : nullptr;
            I->eraseFromParent();
            v = op;
         }
      };
      /* root_null is root_int's only other user: one chain */
      drop(root_null);
      drop(per_draw);
      for (unsigned a = 0; a < argmd.size(); a++) {
         if (!F->getArg(a)->use_empty())
            continue;
         MDNode *n = cast<MDNode>(argmd[a]);
         SmallVector<Metadata *, 24> ops(n->op_begin(), n->op_end());
         ops.push_back(S("air.arg_unused"));
         argmd[a] = MDNode::get(C, ops);
      }
   }

   if (gfx) {
      SmallVector<Metadata *, 4> fn = {ConstantAsMetadata::get(F), MDNode::get(C, outmd),
                                       MDNode::get(C, argmd)};
      const bool fs = nir->info.stage == MESA_SHADER_FRAGMENT;
      if (fs && nir->info.fs.early_fragment_tests)
         fn.push_back(S("early_fragment_tests"));
      M->getOrInsertNamedMetadata(fs ? "air.fragment" : "air.vertex")->addOperand(MDNode::get(C, fn));
   } else {
      M->getOrInsertNamedMetadata(mesh ? "air.mesh" : task ? "air.object" : "air.kernel")
         ->addOperand(MDNode::get(C, {ConstantAsMetadata::get(F), MDNode::get(C, {}),
                                      MDNode::get(C, argmd)}));
   }
   NamedMDNode *co = M->getOrInsertNamedMetadata("air.compile_options");
   co->addOperand(MDNode::get(C, {S("air.compile.denorms_disable")}));
   co->addOperand(MDNode::get(C, {S("air.compile.fast_math_disable")}));
   co->addOperand(MDNode::get(C, {S("air.compile.framebuffer_fetch_enable")}));
   bool v29 = opts.os_major >= 27;
   M->getOrInsertNamedMetadata("air.version")->addOperand(MDNode::get(C, {N(2), N(v29 ? 9 : 8), N(0)}));
   M->getOrInsertNamedMetadata("air.language_version")
      ->addOperand(MDNode::get(C, {S("Metal"), N(4), N(v29 ? 1 : 0), N(0)}));
   if (opts.nonce)
      M->getOrInsertNamedMetadata("kk.nonce")->addOperand(MDNode::get(C, {S(opts.nonce)}));
}

/* --- metallib --- */

static void
put16(std::vector<uint8_t> &b, uint16_t v)
{
   b.push_back(v & 0xff);
   b.push_back(v >> 8);
}
static void
put32(std::vector<uint8_t> &b, uint32_t v)
{
   for (unsigned i = 0; i < 4; i++)
      b.push_back((v >> (8 * i)) & 0xff);
}
static void
put64(std::vector<uint8_t> &b, uint64_t v)
{
   for (unsigned i = 0; i < 8; i++)
      b.push_back((v >> (8 * i)) & 0xff);
}
static void
tag(std::vector<uint8_t> &b, const char *t, const std::vector<uint8_t> &payload)
{
   b.insert(b.end(), t, t + 4);
   put16(b, payload.size());
   b.insert(b.end(), payload.begin(), payload.end());
}

/* The single-function metallib xcrun metallib writes (the layout of
 * airspike-20261201/tools/mtlpack.py), with the bitcode verbatim */
/* type: 0 vertex, 1 fragment, 2 kernel. layer: the MTLDataType of a vertex
 * function's render_target_array_index output (LAYR tag), 0 without one */
static std::vector<uint8_t>
pack_metallib(const SmallVectorImpl<char> &bc, const char *name, bool v29, uint8_t type,
              uint8_t layer)
{
   std::vector<uint8_t> entry, p;
   p.assign(name, name + strlen(name) + 1);
   tag(entry, "NAME", p);
   tag(entry, "TYPE", {type});
   uint8_t hash[CC_SHA256_DIGEST_LENGTH];
   CC_SHA256(bc.data(), (CC_LONG)bc.size(), hash);
   tag(entry, "HASH", std::vector<uint8_t>(hash, hash + sizeof(hash)));
   p.clear();
   put64(p, bc.size());
   tag(entry, "MDSZ", p);
   p.clear();
   put64(p, 0);
   put64(p, 0);
   put64(p, 0);
   tag(entry, "OFFT", p);
   p.clear();
   put16(p, 2);
   put16(p, v29 ? 9 : 8);
   put16(p, 4);
   put16(p, v29 ? 1 : 0);
   tag(entry, "VERS", p);
   if (layer)
      tag(entry, "LAYR", {layer});
   entry.insert(entry.end(), {'E', 'N', 'D', 'T'});

   std::vector<uint8_t> e2;
   put32(e2, entry.size() + 4);
   e2.insert(e2.end(), entry.begin(), entry.end());

   std::vector<uint8_t> flist;
   put32(flist, 1);
   flist.insert(flist.end(), e2.begin(), e2.end());
   flist.insert(flist.end(), {'E', 'N', 'D', 'T'});
   std::vector<uint8_t> pub, priv;
   put32(pub, 4);
   pub.insert(pub.end(), {'E', 'N', 'D', 'T'});
   priv = pub;

   uint64_t o_fl = 0x58, o_pub = o_fl + flist.size(), o_priv = o_pub + pub.size(),
            o_bc = o_priv + priv.size(), size = o_bc + bc.size();
   std::vector<uint8_t> out;
   out.insert(out.end(), {'M', 'T', 'L', 'B'});
   put16(out, 0x8001);
   put16(out, 2);
   put16(out, v29 ? 9 : 8);
   out.push_back(0);
   out.push_back(0x81);
   put16(out, v29 ? 27 : 26);
   put16(out, 0);
   put64(out, size);
   put64(out, o_fl);
   put64(out, e2.size());
   put64(out, o_pub);
   put64(out, pub.size());
   put64(out, o_priv);
   put64(out, priv.size());
   put64(out, o_bc);
   put64(out, bc.size());
   out.insert(out.end(), flist.begin(), flist.end());
   out.insert(out.end(), pub.begin(), pub.end());
   out.insert(out.end(), priv.begin(), priv.end());
   out.insert(out.end(), bc.begin(), bc.end());
   return out;
}

bool
air_emitter::run(nir_to_air_result *res)
{
   impl = nir_shader_get_entrypoint(nir);
   nir_index_blocks(impl);
   nir_index_ssa_defs(impl);

   M = std::make_unique<Module>("kk", C);
   bool v29 = opts.os_major >= 27;
   M->setTargetTriple(v29 ? "air64_v29-apple-macosx27.0.0" : "air64_v28-apple-macosx26.0.0");
   M->setDataLayout("e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-"
                    "v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-"
                    "v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32");

   i1 = Type::getInt1Ty(C);
   i8 = Type::getInt8Ty(C);
   i16 = Type::getInt16Ty(C);
   i32 = Type::getInt32Ty(C);
   i64 = Type::getInt64Ty(C);
   f16 = Type::getHalfTy(C);
   f32 = Type::getFloatTy(C);
   voidt = Type::getVoidTy(C);
   buffer_t = StructType::create(C, {ArrayType::get(i64, 1)}, "struct.Buffer");
   sampler_t = StructType::create(C, "struct._sampler_t");
   msampler_t = StructType::create(C, {PointerType::get(sampler_t, 2)}, "struct.metal::sampler");
   stab_t = StructType::create(C, {ArrayType::get(msampler_t, MSL_MAX_SAMPLERS)}, "struct.SamplerTable");

   msl_types = msl_infer_types(nir);
   struct types_guard {
      struct hash_table *&t;
      ~types_guard() { if (t) _mesa_hash_table_destroy(t, NULL); t = nullptr; }
   } guard{msl_types};

   try {
      scan();
      build_function();
      defs.resize(impl->ssa_alloc);
      bb_start.resize(impl->num_blocks);
      bb_end.resize(impl->num_blocks);
      nir_foreach_block(block, impl)
         bb_start[block->index] = BasicBlock::Create(C, "b" + std::to_string(block->index), F);

      collect_loops(&impl->body, loops);
      for (unsigned l = 0; l < loops.size(); l++) {
         loop_of_header[loops[l].first] = l;
         if (nir_loop_has_continue_construct(loops[l].loop))
            fail("loop continue construct");
         /* KK_WORKAROUND_2 */
         if (wa(2)) {
            loops[l].latch = BasicBlock::Create(C, "latch", F);
            IRBuilder<> HB(bb_start[loops[l].first]);
            loops[l].counter = HB.CreatePHI(i64, 2, "no_crash");
         }
      }

      if (opts.outline)
         outline_scan();

      B.SetInsertPoint(entry);
      B.CreateBr(bb_start[nir_start_block(impl)->index]);

      /* Counter phis must sit with the header's phis: emit the header's
       * NIR phis after them (CreatePHI appends at the block end, before
       * any non-phi) */
      emit_cf_list(&impl->body);
      for (auto &li : loops) {
         if (li.counter) {
            /* incoming from outside the loop: every non-latch predecessor */
            for (BasicBlock *pred : predecessors(li.counter->getParent())) {
               if (pred != li.latch && li.counter->getBasicBlockIndex(pred) < 0)
                  li.counter->addIncoming(ConstantInt::get(i64, 0), pred);
            }
         }
      }
      fill_phis();
      if (!ol_groups.empty())
         outline_apply();
      if (!fold_empty_joins(F))
         fail("join folding");
      for (Function &G : *M) {
         if (G.getName().startswith("kk_outlined") && !fold_empty_joins(&G))
            fail("join folding");
      }
      finish_metadata();
   } catch (const bail &b) {
      res->reason = b.reason;
      snprintf(res->detail, sizeof(res->detail), "%s", b.detail.c_str());
      return false;
   }

   std::string err;
   raw_string_ostream es(err);
   /* The verifier prints the offending IR only when asked: printing broken
    * IR can itself fault */
   if (verifyModule(*M, getenv("MESA_KK_AIR_DEBUG") ? &es : nullptr)) {
      res->reason = "llvm verifier";
      es.flush();
      snprintf(res->detail, sizeof(res->detail), "%s", err.c_str());
      if (getenv("MESA_KK_AIR_DEBUG")) {
         fprintf(stderr, "kkair verifier: %s\n", err.c_str());
         if (strstr(getenv("MESA_KK_AIR_DEBUG"), "ll")) {
            std::string ir;
            raw_string_ostream os(ir);
            M->print(os, nullptr);
            os.flush();
            fprintf(stderr, "%s\n", ir.c_str());
         }
      }
      return false;
   }
   if (getenv("MESA_KK_AIR_DEBUG") && strstr(getenv("MESA_KK_AIR_DEBUG"), "ll")) {
      std::string s;
      raw_string_ostream os(s);
      M->print(os, nullptr);
      os.flush();
      fprintf(stderr, "%s\n", s.c_str());
   }

   if (opts.fast_math) {
      preoptimize(*M);
      /* MESA_KK_AIR_DEBUG: the passes' output verified too (debug only) */
      if (getenv("MESA_KK_AIR_DEBUG") && verifyModule(*M, &es)) {
         es.flush();
         fprintf(stderr, "kkair verifier after preoptimize: %s\n", err.c_str());
         res->reason = "llvm verifier after preoptimize";
         return false;
      }
      if (getenv("MESA_KK_AIR_DEBUG") && strstr(getenv("MESA_KK_AIR_DEBUG"), "ll")) {
         std::string s;
         raw_string_ostream os(s);
         M->print(os, nullptr);
         os.flush();
         fprintf(stderr, "; after preoptimize\n%s\n", s.c_str());
      }
   }

   SmallVector<char, 0> bc;
   raw_svector_ostream bs(bc);
   WriteBitcodeToFile(*M, bs);
   uint8_t type = 2, layer = 0;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      type = 0;
      auto l = out_of.find(VARYING_SLOT_LAYER * 4);
      if (l != out_of.end()) {
         /* MTLDataTypeUInt / MTLDataTypeInt */
         const std::string &tn = outs[l->second].tyname;
         if (tn == "uint")
            layer = 33;
         else if (tn == "int")
            layer = 29;
         else {
            res->reason = "layer output type";
            return false;
         }
      }
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      type = 1;
   } else if (mesh) {
      type = 7;
   } else if (task) {
      type = 8;
   }
   std::vector<uint8_t> lib = pack_metallib(bc, "main_entrypoint", v29, type, layer);
   res->metallib = malloc(lib.size());
   if (!res->metallib) {
      res->reason = "out of memory";
      return false;
   }
   memcpy(res->metallib, lib.data(), lib.size());
   res->size = lib.size();
   if (opts.stub && (type == 0 || type == 1))
      emit_stub(res, v29, type, layer);
   return true;
}

/* options->stub: turns the module (already written) into the stub and writes
 * that too. The entry point keeps its type, arguments and metadata, which
 * is all of the stage interface. */
void
air_emitter::emit_stub(nir_to_air_result *res, bool v29, uint8_t type, uint8_t layer)
{
   /* The inputs the code reads: Metal compiles a vertex stage for the set of
    * inputs its fragment stage reads (whole inputs, not components; probe:
    * a stub that also reads a declared but unread input, or misses a read
    * one, leaves the vertex stage to compile again with the real fragment
    * shader) */
   SmallVector<bool, 32> read;
   for (Argument &A : F->args()) {
      read.push_back(!A.use_empty());
      /* An input read through an interpolant or vertex value pointer
       * (address space 1): no stub reads those, so none is made */
      auto *pt = dyn_cast<PointerType>(A.getType());
      if (type == 1 && read.back() && pt && pt->getAddressSpace() == 1)
         return;
   }
   F->deleteBody();
   /* What only the code used: the outlined helpers (they may call each
    * other) */
   for (bool again = true; again;) {
      again = false;
      for (Function &G : make_early_inc_range(*M)) {
         if (&G != F && !G.isDeclaration() && G.use_empty()) {
            G.eraseFromParent();
            again = true;
         }
      }
   }
   IRBuilder<> SB(BasicBlock::Create(C, "entry", F));
   Type *rt = F->getReturnType();
   if (rt->isVoidTy()) {
      SB.CreateRetVoid();
   } else {
      Value *ret = Constant::getNullValue(rt);
      if (type == 1) {
         /* A fragment stub reads the inputs the real one reads: the vertex
          * stage compiled with it is then the one the real pair needs */
         Value *acc = ConstantFP::get(f32, 0.0);
         for (Argument &A : F->args()) {
            if (!read[A.getArgNo()])
               continue;
            Value *v = &A;
            if (v->getType()->isVectorTy())
               v = SB.CreateExtractElement(v, (uint64_t)0);
            if (v->getType()->isFloatingPointTy())
               v = SB.CreateFPCast(v, f32);
            else if (v->getType()->isIntegerTy())
               v = SB.CreateUIToFP(v, f32);
            else
               continue;
            acc = SB.CreateFAdd(acc, v);
         }
         /* Into the first output */
         SmallVector<unsigned, 4> path;
         Type *t = rt;
         while (auto *st = dyn_cast<StructType>(t)) {
            if (st->getNumElements() == 0)
               break;
            path.push_back(0);
            t = st->getElementType(0);
         }
         auto cast = [&](Type *to) -> Value * {
            if (to->isFloatingPointTy())
               return SB.CreateFPCast(acc, to);
            return to->isIntegerTy() ? SB.CreateFPToUI(acc, to) : nullptr;
         };
         Value *leaf = nullptr;
         if (auto *vt = dyn_cast<FixedVectorType>(t)) {
            if (Value *e = cast(vt->getElementType()))
               leaf = SB.CreateInsertElement(Constant::getNullValue(vt), e, (uint64_t)0);
         } else {
            leaf = cast(t);
         }
         if (leaf)
            ret = path.empty() ? leaf : SB.CreateInsertValue(ret, leaf, path);
      }
      SB.CreateRet(ret);
   }
   if (verifyModule(*M, nullptr))
      return;

   SmallVector<char, 0> bc;
   raw_svector_ostream bs(bc);
   WriteBitcodeToFile(*M, bs);
   std::vector<uint8_t> lib = pack_metallib(bc, "main_entrypoint", v29, type, layer);
   res->stub = malloc(lib.size());
   if (!res->stub)
      return;
   memcpy(res->stub, lib.data(), lib.size());
   res->stub_size = lib.size();
}

} /* namespace */

extern "C" bool
nir_to_air_available(void)
{
   return true;
}

extern "C" __thread const uint64_t *nir_stop_mark = nullptr;

extern "C" bool
nir_to_air(nir_shader *nir, const struct nir_to_air_options *options,
           struct nir_to_air_result *result)
{
   result->metallib = NULL;
   result->size = 0;
   result->stub = NULL;
   result->stub_size = 0;
   result->reason = NULL;
   result->detail[0] = '\0';
   air_emitter e(nir, options);
   return e.run(result);
}
