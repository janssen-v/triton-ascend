// RUN: triton-opt --triton-to-linalg --split-input-file %s | FileCheck %s

// The tile begins 256 elements past the consumed pointer, which already
// starts seven elements into the buffer.
// CHECK-LABEL: func.func @consume_static(
// CHECK: %[[PTR:.*]] = hivm.hir.custom
// CHECK-SAME: -> memref<?xbf16, strided<[1], offset: 7>>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [263]
// CHECK: memref.copy %[[VIEW]],
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_static(%base: !tt.ptr<bf16>, %out: !tt.ptr<bf16>, %token: i32) {
    %slot = arith.constant 7 : i64
    %p = tt.addptr %base, %slot : !tt.ptr<bf16>, i64
    %q = hivm.hir.custom
        {hivm.is_distributed, no_side_effect, hivm.pipe = #hivm.pipe<PIPE_S>,
         hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>,
         symbol = "aclshmem_consume_token_bfloat16_ptr_1d"}
        "dist.aclshmem_consume_token_bfloat16_ptr_1d"
        ins(%p, %token : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %i = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %c = arith.constant dense<256> : tensor<256xi32>
    %j = arith.addi %i, %c : tensor<256xi32>
    %s = tt.splat %q : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>>
    %src = tt.addptr %s, %j : tensor<256x!tt.ptr<bf16>>, tensor<256xi32>
    %v = tt.load %src : tensor<256x!tt.ptr<bf16>>
    %d = tt.splat %out : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>>
    %dst = tt.addptr %d, %i : tensor<256x!tt.ptr<bf16>>, tensor<256xi32>
    tt.store %dst, %v : tensor<256x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// A runtime offset must be read from the token-dependent descriptor.
// CHECK-LABEL: func.func @consume_dynamic(
// CHECK: %[[TILE:.*]] = arith.constant 256 : index
// CHECK: %[[PTR:.*]] = hivm.hir.custom
// CHECK-SAME: -> memref<?xbf16, strided<[1], offset: ?>>
// CHECK: %{{[^,]+}}, %[[SLOT:[^,]+]], %{{.*}} = memref.extract_strided_metadata %[[PTR]]
// CHECK: %[[OFFSET:.*]] = arith.addi %[[SLOT]], %[[TILE]]
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [%[[OFFSET]]]
// CHECK: memref.copy %[[VIEW]],
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_dynamic(%base: !tt.ptr<bf16>, %out: !tt.ptr<bf16>, %token: i32, %slot: i64) {
    %p = tt.addptr %base, %slot : !tt.ptr<bf16>, i64
    %q = hivm.hir.custom
        {hivm.is_distributed, no_side_effect, hivm.pipe = #hivm.pipe<PIPE_S>,
         hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>,
         symbol = "aclshmem_consume_token_bfloat16_ptr_1d"}
        "dist.aclshmem_consume_token_bfloat16_ptr_1d"
        ins(%p, %token : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %i = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %c = arith.constant dense<256> : tensor<256xi32>
    %j = arith.addi %i, %c : tensor<256xi32>
    %s = tt.splat %q : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>>
    %src = tt.addptr %s, %j : tensor<256x!tt.ptr<bf16>>, tensor<256xi32>
    %v = tt.load %src : tensor<256x!tt.ptr<bf16>>
    %d = tt.splat %out : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>>
    %dst = tt.addptr %d, %i : tensor<256x!tt.ptr<bf16>>, tensor<256xi32>
    tt.store %dst, %v : tensor<256x!tt.ptr<bf16>>
    tt.return
  }
}
