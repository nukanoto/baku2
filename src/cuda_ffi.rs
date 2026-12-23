//! Safe RAII wrappers over the minimal `extern "C"` CUDA boundary in
//! `kernels/baku2_cuda.h`.
//!
//! When this crate is compiled without CUDA (e.g. on macOS for `cargo check`),
//! every raw entry point is replaced by a stub returning an error code. That
//! keeps host-side crates and unit tests compiling while the CUDA paths are
//! guarded by `#[cfg(has_cuda)]` in the integration tests.

use std::ffi::{c_void, CStr};
use std::ptr::{null, null_mut};

use anyhow::{bail, Context, Result};

use crate::types::GgmlType;

mod raw {
    #[cfg(has_cuda)]
    use std::ffi::{c_char, c_void};

    #[cfg(has_cuda)]
    extern "C" {
        pub fn baku2_cuda_device_count(count: *mut i32) -> i32;
        pub fn baku2_cuda_set_device(device_id: i32) -> i32;
        pub fn baku2_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn baku2_cuda_free(ptr: *mut c_void) -> i32;
        pub fn baku2_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn baku2_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn baku2_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn baku2_cuda_memset(
            ptr: *mut c_void,
            value: i32,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_stream_create(stream: *mut *mut c_void) -> i32;
        pub fn baku2_stream_destroy(stream: *mut c_void) -> i32;
        pub fn baku2_stream_sync(stream: *mut c_void) -> i32;

        pub fn baku2_cublas_create(handle: *mut *mut c_void) -> i32;
        pub fn baku2_cublas_destroy(handle: *mut c_void) -> i32;
        pub fn baku2_cublas_set_stream(handle: *mut c_void, stream: *mut c_void) -> i32;

        pub fn baku2_graph_begin_capture(stream: *mut c_void) -> i32;
        pub fn baku2_graph_end_capture(stream: *mut c_void, graph_exec: *mut *mut c_void) -> i32;
        pub fn baku2_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
        pub fn baku2_graph_destroy(graph_exec: *mut c_void) -> i32;

        pub fn baku2_cuda_last_error_string() -> *const c_char;

        pub fn baku2_embed_lookup_q8_0(
            tok_embd_q8_0: *const c_void,
            token_ids_dev: *const i32,
            out_f16: *mut u16,
            n_tokens: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_linear_quant_f16(
            cublas_handle: *mut c_void,
            weight: *const c_void,
            w_dtype: i32,
            x_f16: *const u16,
            y_f16: *mut u16,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_linear_quant_f32(
            cublas_handle: *mut c_void,
            weight: *const c_void,
            w_dtype: i32,
            x_f16: *const u16,
            y_f32: *mut f32,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_ffn_gate_up_swiglu_quant_f16(
            cublas_handle: *mut c_void,
            w_gate: *const c_void,
            gate_dtype: i32,
            w_up: *const c_void,
            up_dtype: i32,
            x_f16: *const u16,
            out_f16: *mut u16,
            gate_tmp_f16: *mut u16,
            up_tmp_f16: *mut u16,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            n_ff: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_argmax_f32(
            logits: *const f32,
            n_vocab: i32,
            out_token_dev: *mut i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_argmax_batch_f32(
            logits: *const f32,
            n_rows: i32,
            n_vocab: i32,
            out_idx_dev: *mut i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_topk_batch_f32(
            logits_f32: *const f32,
            n_rows: i32,
            n_vocab: i32,
            k: i32,
            out_ids_dev: *mut i32,
            out_vals_dev: *mut f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_repack_quant_bytes(src_dtype: i32, n_out: i32, k_in: i32) -> usize;

        pub fn baku2_repack_quant_weights(
            src_dtype: i32,
            src_dev: *const c_void,
            dst_dev: *mut c_void,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_linear_qkvg_quant_f16(
            cublas_handle: *mut c_void,
            w_qkvg: *const c_void,
            w_dtype: i32,
            x_f16: *const u16,
            out_q: *mut u16,
            out_k: *mut u16,
            out_v: *mut u16,
            out_gate: *mut u16,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            q_dim: i32,
            kv_dim: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_rms_norm_f16(
            x: *const u16,
            weight_or_null: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_residual_add_rms_norm_f16(
            residual: *const u16,
            branch: *const u16,
            post_norm_w: *const f32,
            post_eps: f32,
            next_norm_w_or_null: *const f32,
            next_eps: f32,
            updated_residual_out: *mut u16,
            normed_out_or_null: *mut u16,
            n_tokens: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_qk_norm_rope_kv_write_f16(
            q: *mut u16,
            k: *mut u16,
            v: *const u16,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            positions_dev: *const i32,
            k_cache_f16: *mut u16,
            v_cache_f16: *mut u16,
            k_cache_q4_1: *mut c_void,
            v_cache_q4_1: *mut c_void,
            kv_is_q4_1: i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            max_ctx: i32,
            rope_theta: f32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_gate_sigmoid_mul_f16(
            attn_out: *const u16,
            gate: *const u16,
            out: *mut u16,
            total_elems: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_swiglu_f16(
            gate: *const u16,
            up: *const u16,
            out: *mut u16,
            total_elems: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_logit_scale_softcap_f32(
            logits: *mut f32,
            n_tokens: i32,
            n_vocab: i32,
            scale: f32,
            softcap: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_attention_f16(
            q: *const u16,
            k_cache_f16: *const u16,
            v_cache_f16: *const u16,
            k_cache_q4_1: *const c_void,
            v_cache_q4_1: *const c_void,
            kv_is_q4_1: i32,
            out: *mut u16,
            positions_dev: *const i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            max_ctx: i32,
            attn_scale: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_qk_norm_rope_kv_write_f16_paged(
            q: *mut u16,
            k: *mut u16,
            v: *const u16,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            positions_dev: *const i32,
            slot_ids_dev: *const i32,
            page_tables_dev: *const i32,
            max_pages_per_slot: i32,
            page_size: i32,
            k_cache_f16: *mut u16,
            v_cache_f16: *mut u16,
            k_cache_q4_1: *mut c_void,
            v_cache_q4_1: *mut c_void,
            kv_is_q4_1: i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            swa_ring_cap: i32,
            max_ctx: i32,
            rope_theta: f32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_attention_f16_paged(
            q: *const u16,
            k_cache_f16: *const u16,
            v_cache_f16: *const u16,
            k_cache_q4_1: *const c_void,
            v_cache_q4_1: *const c_void,
            kv_is_q4_1: i32,
            out: *mut u16,
            positions_dev: *const i32,
            slot_ids_dev: *const i32,
            page_tables_dev: *const i32,
            max_pages_per_slot: i32,
            page_size: i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            swa_ring_cap: i32,
            max_ctx: i32,
            same_slot: i32,
            attn_scale: f32,
            stream: *mut c_void,
        ) -> i32;
    }

    #[cfg(not(has_cuda))]
    mod stubs {
        use std::ffi::{c_char, c_void};

        pub const NO_CUDA: i32 = -1000;

        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_device_count(count: *mut i32) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_set_device(device_id: i32) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_free(ptr: *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cuda_memset(
            ptr: *mut c_void,
            value: i32,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_stream_create(stream: *mut *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_stream_destroy(stream: *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_stream_sync(stream: *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cublas_create(handle: *mut *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cublas_destroy(handle: *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_cublas_set_stream(handle: *mut c_void, stream: *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_graph_begin_capture(stream: *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_graph_end_capture(
            stream: *mut c_void,
            graph_exec: *mut *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_graph_destroy(graph_exec: *mut c_void) -> i32 {
            NO_CUDA
        }
        pub unsafe fn baku2_cuda_last_error_string() -> *const c_char {
            b"baku2 built without CUDA\0".as_ptr() as *const c_char
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_embed_lookup_q8_0(
            tok_embd_q8_0: *const c_void,
            token_ids_dev: *const i32,
            out_f16: *mut u16,
            n_tokens: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_linear_quant_f16(
            cublas_handle: *mut c_void,
            weight: *const c_void,
            w_dtype: i32,
            x_f16: *const u16,
            y_f16: *mut u16,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_linear_quant_f32(
            cublas_handle: *mut c_void,
            weight: *const c_void,
            w_dtype: i32,
            x_f16: *const u16,
            y_f32: *mut f32,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_ffn_gate_up_swiglu_quant_f16(
            cublas_handle: *mut c_void,
            w_gate: *const c_void,
            gate_dtype: i32,
            w_up: *const c_void,
            up_dtype: i32,
            x_f16: *const u16,
            out_f16: *mut u16,
            gate_tmp_f16: *mut u16,
            up_tmp_f16: *mut u16,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            n_ff: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_argmax_f32(
            logits: *const f32,
            n_vocab: i32,
            out_token_dev: *mut i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_argmax_batch_f32(
            logits: *const f32,
            n_rows: i32,
            n_vocab: i32,
            out_idx_dev: *mut i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_topk_batch_f32(
            logits_f32: *const f32,
            n_rows: i32,
            n_vocab: i32,
            k: i32,
            out_ids_dev: *mut i32,
            out_vals_dev: *mut f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_repack_quant_bytes(
            src_dtype: i32,
            n_out: i32,
            k_in: i32,
        ) -> usize {
            0
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_repack_quant_weights(
            src_dtype: i32,
            src_dev: *const c_void,
            dst_dev: *mut c_void,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_linear_qkvg_quant_f16(
            cublas_handle: *mut c_void,
            w_qkvg: *const c_void,
            w_dtype: i32,
            x_f16: *const u16,
            out_q: *mut u16,
            out_k: *mut u16,
            out_v: *mut u16,
            out_gate: *mut u16,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            q_dim: i32,
            kv_dim: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_rms_norm_f16(
            x: *const u16,
            weight_or_null: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_residual_add_rms_norm_f16(
            residual: *const u16,
            branch: *const u16,
            post_norm_w: *const f32,
            post_eps: f32,
            next_norm_w_or_null: *const f32,
            next_eps: f32,
            updated_residual_out: *mut u16,
            normed_out_or_null: *mut u16,
            n_tokens: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_qk_norm_rope_kv_write_f16(
            q: *mut u16,
            k: *mut u16,
            v: *const u16,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            positions_dev: *const i32,
            k_cache_f16: *mut u16,
            v_cache_f16: *mut u16,
            k_cache_q4_1: *mut c_void,
            v_cache_q4_1: *mut c_void,
            kv_is_q4_1: i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            max_ctx: i32,
            rope_theta: f32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_gate_sigmoid_mul_f16(
            attn_out: *const u16,
            gate: *const u16,
            out: *mut u16,
            total_elems: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_swiglu_f16(
            gate: *const u16,
            up: *const u16,
            out: *mut u16,
            total_elems: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_logit_scale_softcap_f32(
            logits: *mut f32,
            n_tokens: i32,
            n_vocab: i32,
            scale: f32,
            softcap: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_attention_f16(
            q: *const u16,
            k_cache_f16: *const u16,
            v_cache_f16: *const u16,
            k_cache_q4_1: *const c_void,
            v_cache_q4_1: *const c_void,
            kv_is_q4_1: i32,
            out: *mut u16,
            positions_dev: *const i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            max_ctx: i32,
            attn_scale: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_qk_norm_rope_kv_write_f16_paged(
            q: *mut u16,
            k: *mut u16,
            v: *const u16,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            positions_dev: *const i32,
            slot_ids_dev: *const i32,
            page_tables_dev: *const i32,
            max_pages_per_slot: i32,
            page_size: i32,
            k_cache_f16: *mut u16,
            v_cache_f16: *mut u16,
            k_cache_q4_1: *mut c_void,
            v_cache_q4_1: *mut c_void,
            kv_is_q4_1: i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            swa_ring_cap: i32,
            max_ctx: i32,
            rope_theta: f32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_attention_f16_paged(
            q: *const u16,
            k_cache_f16: *const u16,
            v_cache_f16: *const u16,
            k_cache_q4_1: *const c_void,
            v_cache_q4_1: *const c_void,
            kv_is_q4_1: i32,
            out: *mut u16,
            positions_dev: *const i32,
            slot_ids_dev: *const i32,
            page_tables_dev: *const i32,
            max_pages_per_slot: i32,
            page_size: i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            is_swa: i32,
            swa_window: i32,
            swa_ring_cap: i32,
            max_ctx: i32,
            same_slot: i32,
            attn_scale: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
    }

    #[cfg(not(has_cuda))]
    pub use stubs::*;
}

/// Convert a CUDA/cuBLAS error code into an `anyhow::Error` with the runtime
/// error string when available.
fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = raw::baku2_cuda_last_error_string();
        if ptr.is_null() {
            String::from("unknown CUDA error")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    bail!("CUDA error {rc}: {msg}")
}

/// Query the number of visible CUDA devices.
pub fn device_count() -> Result<i32> {
    let mut count = 0i32;
    check(unsafe { raw::baku2_cuda_device_count(&mut count) })?;
    Ok(count)
}

/// Select the active CUDA device.
pub fn set_device(device_id: i32) -> Result<()> {
    check(unsafe { raw::baku2_cuda_set_device(device_id as i32) })
}

/// Owned device allocation. Freed automatically through `baku2_cuda_free`.
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}

// DeviceBuf is an owned handle to device memory; the CUDA runtime APIs used
// through the FFI layer are thread-safe once a device is selected.
unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    /// Allocate `bytes` bytes of uninitialized device memory.
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: null_mut(),
                bytes: 0,
            });
        }
        let mut ptr: *mut c_void = null_mut();
        check(unsafe { raw::baku2_cuda_malloc(&mut ptr, bytes) })?;
        if ptr.is_null() {
            bail!("baku2_cuda_malloc returned null for {bytes} bytes");
        }
        Ok(Self { ptr, bytes })
    }

    /// Allocate a device buffer and synchronously copy `src` into it.
    pub fn from_slice(src: &[u8]) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        if !src.is_empty() {
            buf.copy_from_host(src)?;
            // Make sure the copy has completed before the caller can drop the
            // source slice (typically a memory-mapped GGUF region).
            check(unsafe { raw::baku2_stream_sync(null_mut()) })?;
        }
        Ok(buf)
    }

    /// Copy host bytes into the start of this buffer.
    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<()> {
        self.copy_from_host_on(src, null_mut::<c_void>())
    }

    /// Copy host bytes into the start of this buffer using an explicit stream.
    /// Falls back to the default stream when `stream` is `None`.
    pub fn copy_from_host_on<T: Into<Option<*mut c_void>>>(
        &mut self,
        src: &[u8],
        stream: T,
    ) -> Result<()> {
        if src.len() > self.bytes {
            bail!(
                "host copy of {} bytes exceeds device buffer size {}",
                src.len(),
                self.bytes
            );
        }
        if src.is_empty() {
            return Ok(());
        }
        let stream = stream.into().unwrap_or_else(null_mut);
        check(unsafe {
            raw::baku2_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, src.len(), stream)
        })
    }

    /// Copy host bytes into the buffer at `byte_offset` using an explicit stream.
    pub fn copy_from_host_at_on<T: Into<Option<*mut c_void>>>(
        &mut self,
        byte_offset: usize,
        src: &[u8],
        stream: T,
    ) -> Result<()> {
        if byte_offset
            .checked_add(src.len())
            .map(|end| end > self.bytes)
            .unwrap_or(true)
        {
            bail!(
                "host copy at offset {byte_offset} of {} bytes exceeds device buffer size {}",
                src.len(),
                self.bytes
            );
        }
        if src.is_empty() {
            return Ok(());
        }
        let stream = stream.into().unwrap_or_else(null_mut);
        let dst = unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void };
        check(unsafe { raw::baku2_cuda_memcpy_h2d(dst, src.as_ptr() as *const c_void, src.len(), stream) })
    }

    /// Copy the start of this buffer into host memory.
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        self.copy_to_host_on(dst, null_mut::<c_void>())
    }

    /// Copy the start of this buffer into host memory using an explicit stream.
    pub fn copy_to_host_on<T: Into<Option<*mut c_void>>>(
        &self,
        dst: &mut [u8],
        stream: T,
    ) -> Result<()> {
        if dst.len() > self.bytes {
            bail!(
                "device copy of {} bytes exceeds device buffer size {}",
                dst.len(),
                self.bytes
            );
        }
        if dst.is_empty() {
            return Ok(());
        }
        let stream = stream.into().unwrap_or_else(null_mut);
        check(unsafe {
            raw::baku2_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len(), stream)
        })
    }

    /// Copy device bytes at `byte_offset` into host memory using an explicit
    /// stream (symmetric to [`Self::copy_from_host_at_on`]).
    pub fn copy_to_host_at_on<T: Into<Option<*mut c_void>>>(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: T,
    ) -> Result<()> {
        if byte_offset
            .checked_add(dst.len())
            .map(|end| end > self.bytes)
            .unwrap_or(true)
        {
            bail!(
                "device copy at offset {byte_offset} of {} bytes exceeds device buffer size {}",
                dst.len(),
                self.bytes
            );
        }
        if dst.is_empty() {
            return Ok(());
        }
        let stream = stream.into().unwrap_or_else(null_mut);
        let src = unsafe { (self.ptr as *const u8).add(byte_offset) as *const c_void };
        check(unsafe {
            raw::baku2_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, src, dst.len(), stream)
        })
    }

    /// Zero the entire buffer on the default stream.
    pub fn zero(&mut self) -> Result<()> {
        self.zero_on(null_mut::<c_void>())
    }

    /// Zero the entire buffer on an explicit stream.
    pub fn zero_on<T: Into<Option<*mut c_void>>>(&mut self, stream: T) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        let stream = stream.into().unwrap_or_else(null_mut);
        check(unsafe { raw::baku2_cuda_memset(self.ptr, 0, self.bytes, stream) })
    }

    /// Raw device pointer (mutable for convenience, usable as `const void*`).
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Raw device pointer.
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    /// Device byte offset pointer. The caller must keep the offset in bounds.
    pub fn ptr_at(&self, byte_offset: usize) -> *mut c_void {
        if byte_offset >= self.bytes {
            return self.ptr;
        }
        unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void }
    }

    /// Allocated byte size.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // Errors during drop are intentionally ignored; there is nothing
            // useful the caller can do and reporting would require panicking.
            let _ = unsafe { raw::baku2_cuda_free(self.ptr) };
            self.ptr = null_mut();
        }
    }
}

/// Copy bytes between two device buffers (async on `stream`).
pub fn copy_d2d(
    dst: &mut DeviceBuf,
    dst_byte_offset: usize,
    src: &DeviceBuf,
    src_byte_offset: usize,
    bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    if dst_byte_offset + bytes > dst.bytes || src_byte_offset + bytes > src.bytes {
        bail!("copy_d2d out of bounds");
    }
    if bytes == 0 {
        return Ok(());
    }
    let dst_ptr = unsafe { (dst.ptr as *mut u8).add(dst_byte_offset) as *mut c_void };
    let src_ptr = unsafe { (src.ptr as *const u8).add(src_byte_offset) as *const c_void };
    check(unsafe { raw::baku2_cuda_memcpy_d2d(dst_ptr, src_ptr, bytes, stream.raw()) })
}

/// Owned CUDA stream.
pub struct CudaStream {
    raw: *mut c_void,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw_ptr: *mut c_void = null_mut();
        check(unsafe { raw::baku2_stream_create(&mut raw_ptr) })?;
        Ok(Self { raw: raw_ptr })
    }

    /// Wait for all work enqueued on this stream.
    pub fn sync(&self) -> Result<()> {
        check(unsafe { raw::baku2_stream_sync(self.raw) })
    }

    /// Raw `cudaStream_t` pointer.
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { raw::baku2_stream_destroy(self.raw) };
            self.raw = null_mut();
        }
    }
}

/// Owned cuBLAS handle bound to a stream via [`CublasHandle::set_stream`].
pub struct CublasHandle {
    raw: *mut c_void,
}

unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub fn new() -> Result<Self> {
        let mut raw_ptr: *mut c_void = null_mut();
        check(unsafe { raw::baku2_cublas_create(&mut raw_ptr) })?;
        Ok(Self { raw: raw_ptr })
    }

    pub fn set_stream(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { raw::baku2_cublas_set_stream(self.raw, stream.raw()) })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { raw::baku2_cublas_destroy(self.raw) };
            self.raw = null_mut();
        }
    }
}

/// Owned CUDA Graph executable.
pub struct CudaGraph {
    exec: *mut c_void,
}

unsafe impl Send for CudaGraph {}

impl CudaGraph {
    pub fn new() -> Self {
        Self { exec: null_mut() }
    }

    /// Begin stream capture. Any previously captured executable is destroyed
    /// so the same object can be recaptured.
    pub fn begin_capture(&mut self, stream: &CudaStream) -> Result<()> {
        if !self.exec.is_null() {
            check(unsafe { raw::baku2_graph_destroy(self.exec) })?;
            self.exec = null_mut();
        }
        check(unsafe { raw::baku2_graph_begin_capture(stream.raw()) })
    }

    /// End capture and retain the graph executable.
    pub fn end_capture(&mut self, stream: &CudaStream) -> Result<()> {
        let mut exec: *mut c_void = null_mut();
        check(unsafe { raw::baku2_graph_end_capture(stream.raw(), &mut exec) })?;
        self.exec = exec;
        Ok(())
    }

    /// Launch the captured graph on `stream`.
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        if self.exec.is_null() {
            bail!("CUDA graph has not been captured");
        }
        check(unsafe { raw::baku2_graph_launch(self.exec, stream.raw()) })
    }

    /// Whether a graph executable has been captured.
    pub fn is_captured(&self) -> bool {
        !self.exec.is_null()
    }
}

impl Default for CudaGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            let _ = unsafe { raw::baku2_graph_destroy(self.exec) };
            self.exec = null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Safe kernel-launch wrappers
// ---------------------------------------------------------------------------

fn as_i32(v: usize, what: &str) -> Result<i32> {
    i32::try_from(v).with_context(|| format!("{what} ({v}) does not fit in i32"))
}

/// `y[t, d] = tok_embd[token_ids[t], d]` with Q8_0 token embeddings.
pub fn embed_lookup_q8_0(
    tok_embd_q8_0: &DeviceBuf,
    token_ids_dev: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens = as_i32(n_tokens, "n_tokens")?;
    let n_embd = as_i32(n_embd, "n_embd")?;
    check(unsafe {
        raw::baku2_embed_lookup_q8_0(
            tok_embd_q8_0.as_ptr(),
            token_ids_dev.as_ptr() as *const i32,
            out_f16.as_mut_ptr() as *mut u16,
            n_tokens,
            n_embd,
            stream.raw(),
        )
    })
}

/// FP16 quantized linear: `y[m, n_out] = x[m, k_in] @ W[n_out, k_in]^T`.
pub fn linear_quant_f16(
    cublas_handle: &CublasHandle,
    weight: &DeviceBuf,
    w_dtype: GgmlType,
    x_f16: &DeviceBuf,
    y_f16: &mut DeviceBuf,
    scratch_f16: &mut DeviceBuf,
    m: usize,
    n_out: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let n_i = as_i32(n_out, "n_out")?;
    let k_i = as_i32(k_in, "k_in")?;
    check(unsafe {
        raw::baku2_linear_quant_f16(
            cublas_handle.raw(),
            weight.as_ptr(),
            w_dtype as i32,
            x_f16.as_ptr() as *const u16,
            y_f16.as_mut_ptr() as *mut u16,
            scratch_f16.as_mut_ptr() as *mut u16,
            scratch_f16.bytes(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    })
}

/// FP32-output quantized linear (used for the LM head).
pub fn linear_quant_f32(
    cublas_handle: &CublasHandle,
    weight: &DeviceBuf,
    w_dtype: GgmlType,
    x_f16: &DeviceBuf,
    y_f32: &mut DeviceBuf,
    scratch_f16: &mut DeviceBuf,
    m: usize,
    n_out: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let n_i = as_i32(n_out, "n_out")?;
    let k_i = as_i32(k_in, "k_in")?;
    check(unsafe {
        raw::baku2_linear_quant_f32(
            cublas_handle.raw(),
            weight.as_ptr(),
            w_dtype as i32,
            x_f16.as_ptr() as *const u16,
            y_f32.as_mut_ptr() as *mut f32,
            scratch_f16.as_mut_ptr() as *mut u16,
            scratch_f16.bytes(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    })
}

/// RMS normalisation over the last dimension; pass `weight = None` for the
/// unweighted `embd_norm`.
pub fn rms_norm_f16(
    x: &DeviceBuf,
    weight: Option<&DeviceBuf>,
    out: &mut DeviceBuf,
    n_tokens: usize,
    dim: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens = as_i32(n_tokens, "n_tokens")?;
    let dim = as_i32(dim, "dim")?;
    let weight_ptr = weight
        .map(|w| w.as_ptr() as *const f32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_rms_norm_f16(
            x.as_ptr() as *const u16,
            weight_ptr,
            out.as_mut_ptr() as *mut u16,
            n_tokens,
            dim,
            eps,
            stream.raw(),
        )
    })
}

/// Fused post-norm + residual add + optional next pre-norm.
#[allow(clippy::too_many_arguments)]
pub fn residual_add_rms_norm_f16(
    residual: &DeviceBuf,
    branch: &DeviceBuf,
    post_norm_w: &DeviceBuf,
    post_eps: f32,
    next_norm_w: Option<&DeviceBuf>,
    next_eps: f32,
    updated_residual_out: &mut DeviceBuf,
    normed_out: Option<&mut DeviceBuf>,
    n_tokens: usize,
    dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens = as_i32(n_tokens, "n_tokens")?;
    let dim = as_i32(dim, "dim")?;
    let next_w_ptr = next_norm_w
        .map(|w| w.as_ptr() as *const f32)
        .unwrap_or(null());
    let normed_ptr = normed_out
        .map(|o| o.as_ptr() as *mut u16)
        .unwrap_or(null_mut());
    check(unsafe {
        raw::baku2_residual_add_rms_norm_f16(
            residual.as_ptr() as *const u16,
            branch.as_ptr() as *const u16,
            post_norm_w.as_ptr() as *const f32,
            post_eps,
            next_w_ptr,
            next_eps,
            updated_residual_out.as_mut_ptr() as *mut u16,
            normed_ptr,
            n_tokens,
            dim,
            stream.raw(),
        )
    })
}

/// Fused QK-norm + NORM-RoPE (SWA layers only) + KV-cache write.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_write_f16(
    q: &mut DeviceBuf,
    k: &mut DeviceBuf,
    v: &DeviceBuf,
    q_norm_w: &DeviceBuf,
    k_norm_w: &DeviceBuf,
    positions_dev: &DeviceBuf,
    k_cache_f16: Option<&mut DeviceBuf>,
    v_cache_f16: Option<&mut DeviceBuf>,
    k_cache_q4_1: Option<&mut DeviceBuf>,
    v_cache_q4_1: Option<&mut DeviceBuf>,
    kv_is_q4_1: bool,
    n_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    is_swa: bool,
    swa_window: usize,
    max_ctx: usize,
    rope_theta: f32,
    rms_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let n_head_kv_i = as_i32(n_head_kv, "n_head_kv")?;
    let head_dim_i = as_i32(head_dim, "head_dim")?;
    let swa_window_i = as_i32(swa_window, "swa_window")?;
    let max_ctx_i = as_i32(max_ctx, "max_ctx")?;

    let k_f16_ptr = k_cache_f16
        .map(|b| b.as_ptr() as *mut u16)
        .unwrap_or(null_mut());
    let v_f16_ptr = v_cache_f16
        .map(|b| b.as_ptr() as *mut u16)
        .unwrap_or(null_mut());
    let k_q41_ptr = k_cache_q4_1
        .map(|b| b.as_ptr())
        .unwrap_or(null_mut());
    let v_q41_ptr = v_cache_q4_1
        .map(|b| b.as_ptr())
        .unwrap_or(null_mut());

    check(unsafe {
        raw::baku2_qk_norm_rope_kv_write_f16(
            q.as_mut_ptr() as *mut u16,
            k.as_mut_ptr() as *mut u16,
            v.as_ptr() as *const u16,
            q_norm_w.as_ptr() as *const f32,
            k_norm_w.as_ptr() as *const f32,
            positions_dev.as_ptr() as *const i32,
            k_f16_ptr,
            v_f16_ptr,
            k_q41_ptr,
            v_q41_ptr,
            if kv_is_q4_1 { 1 } else { 0 },
            n_tokens_i,
            n_head_i,
            n_head_kv_i,
            head_dim_i,
            if is_swa { 1 } else { 0 },
            swa_window_i,
            max_ctx_i,
            rope_theta,
            rms_eps,
            stream.raw(),
        )
    })
}

/// Fused `out = attn_out * sigmoid(gate)`.
pub fn gate_sigmoid_mul_f16(
    attn_out: &DeviceBuf,
    gate: &DeviceBuf,
    out: &mut DeviceBuf,
    total_elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    let total = as_i32(total_elems, "total_elems")?;
    check(unsafe {
        raw::baku2_gate_sigmoid_mul_f16(
            attn_out.as_ptr() as *const u16,
            gate.as_ptr() as *const u16,
            out.as_mut_ptr() as *mut u16,
            total,
            stream.raw(),
        )
    })
}

/// Fused SwiGLU: `out = silu(gate) * up`.
pub fn swiglu_f16(
    gate: &DeviceBuf,
    up: &DeviceBuf,
    out: &mut DeviceBuf,
    total_elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    let total = as_i32(total_elems, "total_elems")?;
    check(unsafe {
        raw::baku2_swiglu_f16(
            gate.as_ptr() as *const u16,
            up.as_ptr() as *const u16,
            out.as_mut_ptr() as *mut u16,
            total,
            stream.raw(),
        )
    })
}

/// Apply logit scaling and logit soft-capping in place.
pub fn logit_scale_softcap_f32(
    logits: &mut DeviceBuf,
    n_tokens: usize,
    n_vocab: usize,
    scale: f32,
    softcap: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens = as_i32(n_tokens, "n_tokens")?;
    let n_vocab = as_i32(n_vocab, "n_vocab")?;
    check(unsafe {
        raw::baku2_logit_scale_softcap_f32(
            logits.as_mut_ptr() as *mut f32,
            n_tokens,
            n_vocab,
            scale,
            softcap,
            stream.raw(),
        )
    })
}

/// Causal GQA attention over SWA ring or Global FP16/Q4_1 caches.
#[allow(clippy::too_many_arguments)]
pub fn attention_f16(
    q: &DeviceBuf,
    k_cache_f16: Option<&DeviceBuf>,
    v_cache_f16: Option<&DeviceBuf>,
    k_cache_q4_1: Option<&DeviceBuf>,
    v_cache_q4_1: Option<&DeviceBuf>,
    kv_is_q4_1: bool,
    out: &mut DeviceBuf,
    positions_dev: &DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    is_swa: bool,
    swa_window: usize,
    max_ctx: usize,
    attn_scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let n_head_kv_i = as_i32(n_head_kv, "n_head_kv")?;
    let head_dim_i = as_i32(head_dim, "head_dim")?;
    let swa_window_i = as_i32(swa_window, "swa_window")?;
    let max_ctx_i = as_i32(max_ctx, "max_ctx")?;

    let k_f16_ptr = k_cache_f16
        .map(|b| b.as_ptr() as *const u16)
        .unwrap_or(null());
    let v_f16_ptr = v_cache_f16
        .map(|b| b.as_ptr() as *const u16)
        .unwrap_or(null());
    let k_q41_ptr = k_cache_q4_1
        .map(|b| b.as_ptr() as *const c_void)
        .unwrap_or(null());
    let v_q41_ptr = v_cache_q4_1
        .map(|b| b.as_ptr() as *const c_void)
        .unwrap_or(null());

    check(unsafe {
        raw::baku2_attention_f16(
            q.as_ptr() as *const u16,
            k_f16_ptr,
            v_f16_ptr,
            k_q41_ptr,
            v_q41_ptr,
            if kv_is_q4_1 { 1 } else { 0 },
            out.as_mut_ptr() as *mut u16,
            positions_dev.as_ptr() as *const i32,
            n_tokens_i,
            n_head_i,
            n_head_kv_i,
            head_dim_i,
            if is_swa { 1 } else { 0 },
            swa_window_i,
            max_ctx_i,
            attn_scale,
            stream.raw(),
        )
    })
}

/// Paged-KV variant of [`qk_norm_rope_kv_write_f16`] for multi-slot unified
/// global page pools and per-slot SWA rings.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_write_f16_paged(
    q: &mut DeviceBuf,
    k: &mut DeviceBuf,
    v: &DeviceBuf,
    q_norm_w: &DeviceBuf,
    k_norm_w: &DeviceBuf,
    positions_dev: &DeviceBuf,
    slot_ids_dev: &DeviceBuf,
    page_tables_dev: &DeviceBuf,
    max_pages_per_slot: usize,
    page_size: usize,
    k_cache_f16: Option<&mut DeviceBuf>,
    v_cache_f16: Option<&mut DeviceBuf>,
    k_cache_q4_1: Option<&mut DeviceBuf>,
    v_cache_q4_1: Option<&mut DeviceBuf>,
    kv_is_q4_1: bool,
    n_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    is_swa: bool,
    swa_window: usize,
    swa_ring_cap: usize,
    max_ctx: usize,
    rope_theta: f32,
    rms_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let max_pages_i = as_i32(max_pages_per_slot, "max_pages_per_slot")?;
    let page_size_i = as_i32(page_size, "page_size")?;
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let n_head_kv_i = as_i32(n_head_kv, "n_head_kv")?;
    let head_dim_i = as_i32(head_dim, "head_dim")?;
    let swa_window_i = as_i32(swa_window, "swa_window")?;
    let swa_ring_cap_i = as_i32(swa_ring_cap, "swa_ring_cap")?;
    let max_ctx_i = as_i32(max_ctx, "max_ctx")?;

    let k_f16_ptr = k_cache_f16
        .map(|b| b.as_ptr() as *mut u16)
        .unwrap_or(null_mut());
    let v_f16_ptr = v_cache_f16
        .map(|b| b.as_ptr() as *mut u16)
        .unwrap_or(null_mut());
    let k_q41_ptr = k_cache_q4_1
        .map(|b| b.as_ptr())
        .unwrap_or(null_mut());
    let v_q41_ptr = v_cache_q4_1
        .map(|b| b.as_ptr())
        .unwrap_or(null_mut());

    check(unsafe {
        raw::baku2_qk_norm_rope_kv_write_f16_paged(
            q.as_mut_ptr() as *mut u16,
            k.as_mut_ptr() as *mut u16,
            v.as_ptr() as *const u16,
            q_norm_w.as_ptr() as *const f32,
            k_norm_w.as_ptr() as *const f32,
            positions_dev.as_ptr() as *const i32,
            slot_ids_dev.as_ptr() as *const i32,
            page_tables_dev.as_ptr() as *const i32,
            max_pages_i,
            page_size_i,
            k_f16_ptr,
            v_f16_ptr,
            k_q41_ptr,
            v_q41_ptr,
            if kv_is_q4_1 { 1 } else { 0 },
            n_tokens_i,
            n_head_i,
            n_head_kv_i,
            head_dim_i,
            if is_swa { 1 } else { 0 },
            swa_window_i,
            swa_ring_cap_i,
            max_ctx_i,
            rope_theta,
            rms_eps,
            stream.raw(),
        )
    })
}

/// Paged-KV variant of [`attention_f16`] for multi-slot unified global page
/// pools and per-slot SWA rings.
#[allow(clippy::too_many_arguments)]
pub fn attention_f16_paged(
    q: &DeviceBuf,
    k_cache_f16: Option<&DeviceBuf>,
    v_cache_f16: Option<&DeviceBuf>,
    k_cache_q4_1: Option<&DeviceBuf>,
    v_cache_q4_1: Option<&DeviceBuf>,
    kv_is_q4_1: bool,
    out: &mut DeviceBuf,
    positions_dev: &DeviceBuf,
    slot_ids_dev: &DeviceBuf,
    page_tables_dev: &DeviceBuf,
    max_pages_per_slot: usize,
    page_size: usize,
    n_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    is_swa: bool,
    swa_window: usize,
    swa_ring_cap: usize,
    max_ctx: usize,
    same_slot: bool,
    attn_scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let max_pages_i = as_i32(max_pages_per_slot, "max_pages_per_slot")?;
    let page_size_i = as_i32(page_size, "page_size")?;
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let n_head_kv_i = as_i32(n_head_kv, "n_head_kv")?;
    let head_dim_i = as_i32(head_dim, "head_dim")?;
    let swa_window_i = as_i32(swa_window, "swa_window")?;
    let swa_ring_cap_i = as_i32(swa_ring_cap, "swa_ring_cap")?;
    let max_ctx_i = as_i32(max_ctx, "max_ctx")?;

    let k_f16_ptr = k_cache_f16
        .map(|b| b.as_ptr() as *const u16)
        .unwrap_or(null());
    let v_f16_ptr = v_cache_f16
        .map(|b| b.as_ptr() as *const u16)
        .unwrap_or(null());
    let k_q41_ptr = k_cache_q4_1
        .map(|b| b.as_ptr() as *const c_void)
        .unwrap_or(null());
    let v_q41_ptr = v_cache_q4_1
        .map(|b| b.as_ptr() as *const c_void)
        .unwrap_or(null());

    check(unsafe {
        raw::baku2_attention_f16_paged(
            q.as_ptr() as *const u16,
            k_f16_ptr,
            v_f16_ptr,
            k_q41_ptr,
            v_q41_ptr,
            if kv_is_q4_1 { 1 } else { 0 },
            out.as_mut_ptr() as *mut u16,
            positions_dev.as_ptr() as *const i32,
            slot_ids_dev.as_ptr() as *const i32,
            page_tables_dev.as_ptr() as *const i32,
            max_pages_i,
            page_size_i,
            n_tokens_i,
            n_head_i,
            n_head_kv_i,
            head_dim_i,
            if is_swa { 1 } else { 0 },
            swa_window_i,
            swa_ring_cap_i,
            max_ctx_i,
            if same_slot { 1 } else { 0 },
            attn_scale,
            stream.raw(),
        )
    })
}

/// Fused FFN gate + up quantized linear + SwiGLU:
/// `out_f16[m, n_ff] = silu(x @ w_gate^T) * (x @ w_up^T)`.
#[allow(clippy::too_many_arguments)]
pub fn ffn_gate_up_swiglu_quant_f16(
    cublas_handle: &CublasHandle,
    w_gate: &DeviceBuf,
    gate_dtype: GgmlType,
    w_up: &DeviceBuf,
    up_dtype: GgmlType,
    x_f16: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    gate_tmp_f16: Option<&mut DeviceBuf>,
    up_tmp_f16: Option<&mut DeviceBuf>,
    scratch_f16: &mut DeviceBuf,
    m: usize,
    n_ff: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let n_ff_i = as_i32(n_ff, "n_ff")?;
    let k_in_i = as_i32(k_in, "k_in")?;
    let gate_tmp_ptr = gate_tmp_f16
        .map(|b| b.as_ptr() as *mut u16)
        .unwrap_or(null_mut());
    let up_tmp_ptr = up_tmp_f16
        .map(|b| b.as_ptr() as *mut u16)
        .unwrap_or(null_mut());
    check(unsafe {
        raw::baku2_ffn_gate_up_swiglu_quant_f16(
            cublas_handle.raw(),
            w_gate.as_ptr(),
            gate_dtype as i32,
            w_up.as_ptr(),
            up_dtype as i32,
            x_f16.as_ptr() as *const u16,
            out_f16.as_mut_ptr() as *mut u16,
            gate_tmp_ptr,
            up_tmp_ptr,
            scratch_f16.as_mut_ptr() as *mut u16,
            scratch_f16.bytes(),
            m_i,
            n_ff_i,
            k_in_i,
            stream.raw(),
        )
    })
}

/// GPU argmax over `logits[n_vocab]`; writes the winning token id (i32) into
/// `out_token_dev`.
pub fn argmax_f32(
    logits: &DeviceBuf,
    n_vocab: usize,
    out_token_dev: &mut DeviceBuf,
    stream: &CudaStream,
) -> Result<()> {
    let n_vocab_i = as_i32(n_vocab, "n_vocab")?;
    check(unsafe {
        raw::baku2_argmax_f32(
            logits.as_ptr() as *const f32,
            n_vocab_i,
            out_token_dev.as_mut_ptr() as *mut i32,
            stream.raw(),
        )
    })
}

/// Batched GPU argmax over `logits[n_rows, n_vocab]`; writes row argmax token
/// ids (i32) into `out_ids_dev[0..n_rows]`.
pub fn argmax_batch_f32(
    logits: &DeviceBuf,
    n_rows: usize,
    n_vocab: usize,
    out_ids_dev: &mut DeviceBuf,
    stream: &CudaStream,
) -> Result<()> {
    let n_rows_i = as_i32(n_rows, "n_rows")?;
    let n_vocab_i = as_i32(n_vocab, "n_vocab")?;
    check(unsafe {
        raw::baku2_argmax_batch_f32(
            logits.as_ptr() as *const f32,
            n_rows_i,
            n_vocab_i,
            out_ids_dev.as_mut_ptr() as *mut i32,
            stream.raw(),
        )
    })
}

/// Batched GPU top-k over `logits[n_rows, n_vocab]`; writes the top `k`
/// entries per row in descending logit order (ties: lower token id wins,
/// NaNs ignored) into `out_ids_dev[n_rows, k]` and `out_vals_dev[n_rows, k]`.
#[allow(clippy::too_many_arguments)]
pub fn topk_batch_f32(
    logits: &DeviceBuf,
    n_rows: usize,
    n_vocab: usize,
    k: usize,
    out_ids_dev: &mut DeviceBuf,
    out_vals_dev: &mut DeviceBuf,
    stream: &CudaStream,
) -> Result<()> {
    let n_rows_i = as_i32(n_rows, "n_rows")?;
    let n_vocab_i = as_i32(n_vocab, "n_vocab")?;
    let k_i = as_i32(k, "k")?;
    check(unsafe {
        raw::baku2_topk_batch_f32(
            logits.as_ptr() as *const f32,
            n_rows_i,
            n_vocab_i,
            k_i,
            out_ids_dev.as_mut_ptr() as *mut i32,
            out_vals_dev.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
}

/// Byte size required for a load-time GPU-repacked quantized weight matrix
/// `[n_out, k_in]` converted from `src_dtype` (`Q4K`/`Q6K`). Returns `0` when
/// unsupported (including host-only builds without CUDA).
pub fn repack_quant_bytes(src_dtype: GgmlType, n_out: usize, k_in: usize) -> usize {
    let Ok(n_out_i) = i32::try_from(n_out) else {
        return 0;
    };
    let Ok(k_in_i) = i32::try_from(k_in) else {
        return 0;
    };
    if n_out_i <= 0 || k_in_i <= 0 {
        return 0;
    }
    unsafe { raw::baku2_repack_quant_bytes(src_dtype as i32, n_out_i, k_in_i) }
}

/// Convert raw GGML `Q4K`/`Q6K` weights `[n_out, k_in]` on device into the
/// Tensor-Core-native repacked layout on `stream`.
pub fn repack_quant_weights(
    src_dtype: GgmlType,
    src_dev: &DeviceBuf,
    dst_dev: &mut DeviceBuf,
    n_out: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_out_i = as_i32(n_out, "n_out")?;
    let k_in_i = as_i32(k_in, "k_in")?;
    check(unsafe {
        raw::baku2_repack_quant_weights(
            src_dtype as i32,
            src_dev.as_ptr(),
            dst_dev.as_mut_ptr(),
            n_out_i,
            k_in_i,
            stream.raw(),
        )
    })
}

/// Fused Q/K/V/Gate projection over a stacked `[Q | K | V | Gate]` weight
/// matrix (supports repacked and raw Q4_K layouts).
#[allow(clippy::too_many_arguments)]
pub fn linear_qkvg_quant_f16(
    cublas_handle: &CublasHandle,
    w_qkvg: &DeviceBuf,
    w_dtype: GgmlType,
    x_f16: &DeviceBuf,
    out_q: &mut DeviceBuf,
    out_k: &mut DeviceBuf,
    out_v: &mut DeviceBuf,
    out_gate: &mut DeviceBuf,
    scratch_f16: &mut DeviceBuf,
    m: usize,
    q_dim: usize,
    kv_dim: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let q_dim_i = as_i32(q_dim, "q_dim")?;
    let kv_dim_i = as_i32(kv_dim, "kv_dim")?;
    let k_in_i = as_i32(k_in, "k_in")?;
    check(unsafe {
        raw::baku2_linear_qkvg_quant_f16(
            cublas_handle.raw(),
            w_qkvg.as_ptr(),
            w_dtype as i32,
            x_f16.as_ptr() as *const u16,
            out_q.as_mut_ptr() as *mut u16,
            out_k.as_mut_ptr() as *mut u16,
            out_v.as_mut_ptr() as *mut u16,
            out_gate.as_mut_ptr() as *mut u16,
            scratch_f16.as_mut_ptr() as *mut u16,
            scratch_f16.bytes(),
            m_i,
            q_dim_i,
            kv_dim_i,
            k_in_i,
            stream.raw(),
        )
    })
}
