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

        pub fn cudaMemGetInfo(
            free: *mut usize,
            total: *mut usize,
        ) -> std::os::raw::c_int;

        pub fn cudaEventCreateWithFlags(
            event: *mut *mut c_void,
            flags: u32,
        ) -> std::os::raw::c_int;
        pub fn cudaEventDestroy(event: *mut c_void) -> std::os::raw::c_int;
        pub fn cudaEventRecord(
            event: *mut c_void,
            stream: *mut c_void,
        ) -> std::os::raw::c_int;
        pub fn cudaEventSynchronize(event: *mut c_void) -> std::os::raw::c_int;
        pub fn cudaEventElapsedTime(
            ms: *mut f32,
            start: *mut c_void,
            end: *mut c_void,
        ) -> std::os::raw::c_int;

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

    #[cfg(has_cuda)]
    extern "C" {
        pub fn baku2_host_alloc_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn baku2_host_free_pinned(ptr: *mut c_void) -> i32;

        pub fn baku2_hy41_add_f16(
            a_f16: *const c_void,
            b_f16: *const c_void,
            out_f16: *mut c_void,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_merge_routed_f32_to_f16(
            cpu_f32: *const f32,
            hot_f16: *mut c_void,
            n_elems: i32,
            add_to_hot: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_split_qkvg_f16(
            qkvg_f16: *const c_void,
            q_a_f16: *mut c_void,
            kv_f16: *mut c_void,
            gate_f16: *mut c_void,
            n_tokens: i32,
            q_dim: i32,
            kv_dim: i32,
            gate_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_cast_f16_to_f32(
            src_f16: *const c_void,
            dst_f32: *mut f32,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_cast_f32_to_f16(
            src_f32: *const f32,
            dst_f16: *mut c_void,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_bf16_linear_f32(
            weight_bf16: *const c_void,
            x_f16: *const c_void,
            y_f32: *mut f32,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_f32_linear_f32(
            weight_f32: *const f32,
            x_f16: *const c_void,
            y_f32: *mut f32,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_embd_to_streams_f32(
            embd_weight: *const c_void,
            embd_dtype: i32,
            token_ids_dev: *const i32,
            out_streams_f32: *mut f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_ihc_pre_norm(
            x_streams_f32: *const f32,
            hc_fn_f32: *const f32,
            hc_scale_f32: *const f32,
            hc_base_f32: *const f32,
            norm_w_f32: *const f32,
            out_norm_f16: *mut c_void,
            out_post_f32: *mut f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            rms_eps: f32,
            hc_eps: f32,
            hc_mag: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_ihc_post_add(
            x_streams_f32: *mut f32,
            branch_f16: *const c_void,
            post_norm_w_f32: *const f32,
            post_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_add_ihc_post_add(
            x_streams: *mut f32,
            branch_a_f16: *const c_void,
            branch_b_f16: *const c_void,
            post_norm_w: *const f32,
            post_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            hc: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_ihc_head_norm(
            x_streams_f32: *const f32,
            hc_head_fn_f32: *const f32,
            hc_head_scale_f32: *const f32,
            hc_head_base_f32: *const f32,
            output_norm_w_f32: *const f32,
            out_f16: *mut c_void,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            rms_eps: f32,
            hc_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_engram_norm_rows(
            rows_f32: *const f32,
            valid_f32: *const f32,
            lookup_norm_f32: *const f32,
            out_flat_f16: *mut c_void,
            n_tokens: i32,
            n_cols: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_engram_gate_add(
            x_streams_f32: *mut f32,
            kv_f16: *const c_void,
            kv_b_f32: *const f32,
            engram_gate_f32: *const f32,
            pre_gamma_f32: *const f32,
            hc_scale_f32: *const f32,
            valid_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            n_cols: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_mla_q_absorb_rope(
            q_raw_f16: *const c_void,
            wk_b: *const c_void,
            wk_b_dtype: i32,
            positions_dev: *const i32,
            q_full_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            qk_nope_dim: i32,
            qk_rope_dim: i32,
            kv_lora_rank: i32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_mla_kv_norm_rope_write(
            kv_cmpr_pe_f16: *const c_void,
            kv_norm_w_f32: *const f32,
            positions_dev: *const i32,
            kv_cache_f16: *mut c_void,
            n_tokens: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            is_swa: i32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_mla_attention_f16(
            q_full_f16: *const c_void,
            kv_cache_f16: *const c_void,
            attn_sinks_f32: *const f32,
            positions_dev: *const i32,
            selected_pools_dev: *const i32,
            out_latent_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            attn_scale: f32,
            is_swa: i32,
            swa_window: i32,
            cache_cap: i32,
            kpool: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_mla_v_absorb(
            attn_latent_f16: *const c_void,
            wv_b: *const c_void,
            wv_b_dtype: i32,
            out_v_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            kv_lora_rank: i32,
            v_head_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_indexer_prep(
            iq_raw_f16: *const c_void,
            ik_raw_f16: *const c_void,
            k_norm_w_f32: *const f32,
            comp_val_w_f32: *const f32,
            comp_gate_w_f32: *const f32,
            positions_dev: *const i32,
            iq_rot_f32: *mut f32,
            lid_cache_f16: *mut c_void,
            n_tokens: i32,
            n_idx_head: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_indexer_build_pools(
            lid_cache_f16: *const c_void,
            comp_ape_f32: *const f32,
            comp_norm_w_f32: *const f32,
            pool_k_cache_f16: *mut c_void,
            pool_start: i32,
            pool_end: i32,
            kpool: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_indexer_select_pools(
            iq_rot_f32: *const f32,
            pool_k_cache_f16: *const c_void,
            weights_f32: *const f32,
            positions_dev: *const i32,
            selected_pools_dev: *mut i32,
            scratch_scores_f32: *mut f32,
            n_tokens: i32,
            n_idx_head: i32,
            n_idx_dim: i32,
            kpool: i32,
            n_complete_pools: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_moe_router(
            cur_f16: *const c_void,
            gate_inp_f32: *const f32,
            exp_probs_b_f32: *const f32,
            out_ids_dev: *mut i32,
            out_weights_dev: *mut f32,
            n_tokens: i32,
            n_embd: i32,
            n_expert: i32,
            top_k: i32,
            weights_norm: i32,
            weights_scale: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_moe_experts_gpu(
            routed_in_f16: *const c_void,
            expert_ids_dev: *const i32,
            expert_weights_dev: *const f32,
            gate_exps: *const c_void,
            gate_dtype: i32,
            up_exps: *const c_void,
            up_dtype: i32,
            down_exps: *const c_void,
            down_dtype: i32,
            out_f16: *mut c_void,
            scratch_f32: *mut f32,
            n_tokens: i32,
            top_k: i32,
            n_expert: i32,
            n_latent: i32,
            n_ff_exp: i32,
            swiglu_limit: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_moe_experts_gpu_cached(
            routed_in_f16: *const c_void,
            slot_ids_dev: *const i32,
            expert_weights_dev: *const f32,
            gate_cache: *const c_void,
            gate_dtype: i32,
            up_cache: *const c_void,
            up_dtype: i32,
            down_cache: *const c_void,
            down_dtype: i32,
            out_f16: *mut c_void,
            scratch_f32: *mut f32,
            n_tokens: i32,
            top_k: i32,
            n_cache_slots: i32,
            n_latent: i32,
            n_ff_exp: i32,
            swiglu_limit: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_embd_lookup_f16(
            embd_weight: *const c_void,
            embd_dtype: i32,
            token_ids_dev: *const i32,
            out_f16: *mut c_void,
            n_tokens: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_bf16_linear_f16(
            weight_bf16: *const c_void,
            x_f16: *const c_void,
            y_f16: *mut c_void,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dfly_concat_rmsnorm_f16(
            a_f16: *const c_void,
            a_norm_w_f32: *const f32,
            b_f16: *const c_void,
            b_norm_w_f32: *const f32,
            out_concat_f16: *mut c_void,
            n_embd: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dfly_build_fused_block_f16(
            seed_emb_f16: *const c_void,
            mask_emb_f16: *const c_void,
            fused_f16: *const c_void,
            gate_f32: *const f32,
            gate1_f32: *const f32,
            gate2_f32: *const f32,
            out_block_f16: *mut c_void,
            q_rows: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dfly_mla_attn_reuse_f16(
            q_full_f16: *const c_void,
            target_kv_cache_f16: *const c_void,
            draft_kv_block_f16: *const c_void,
            attn_sinks_f32: *const f32,
            selected_pools_dev: *const i32,
            out_latent_f16: *mut c_void,
            q_rows: i32,
            anchor_pos: i32,
            n_head: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            attn_scale: f32,
            target_cap: i32,
            kpool: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dfly_kv_norm_rope_direct_f16(
            kv_cmpr_pe_f16: *const c_void,
            kv_norm_w_f32: *const f32,
            positions_dev: *const i32,
            draft_kv_f16: *mut c_void,
            n_tokens: i32,
            kv_lora_rank: i32,
            qk_rope_head_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dfly_mla_attn_reuse_f16_v2(
            q_full_f16: *const c_void,
            target_kv_cache_f16: *const c_void,
            draft_kv_f16: *const c_void,
            attn_sinks_f32: *const f32,
            selected_pools_dev: *const i32,
            positions_dev: *const i32,
            out_latent_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            kv_lora_rank: i32,
            qk_rope_head_dim: i32,
            attn_scale: f32,
            cache_cap: i32,
            kpool: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dfly_residual_post_norm_f16(
            x_f16: *mut c_void,
            branch_f16: *const c_void,
            post_norm_w_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dfly_logit_add_and_conf(
            logits_f32: *mut f32,
            out_proj_bf16: *const c_void,
            low_f32: *const f32,
            slot_scale: f32,
            slot_h_f16: *const c_void,
            conf_w_f32: *const f32,
            conf_bias: f32,
            out_conf_prob_dev: *mut f32,
            n_vocab: i32,
            n_embd: i32,
            rank: i32,
            conf_with_lc: i32,
            stream: *mut c_void,
        ) -> i32;

        // ------------------------------------------------------------------
        // Hy4.1-flash IMROPE (interleaved M-RoPE) MLA / IndexPool kernels
        // ------------------------------------------------------------------
        pub fn baku2_hy41_mla_q_absorb_mrope(
            q_raw_f16: *const c_void,
            wk_b: *const c_void,
            wk_b_dtype: i32,
            mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            q_full_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            qk_nope_dim: i32,
            qk_rope_dim: i32,
            kv_lora_rank: i32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_mla_kv_norm_mrope_write(
            kv_cmpr_pe_f16: *const c_void,
            kv_norm_w_f32: *const f32,
            positions_dev: *const i32,
            mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            kv_cache_f16: *mut c_void,
            n_tokens: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            is_swa: i32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_indexer_prep_mrope(
            iq_raw_f16: *const c_void,
            ik_raw_f16: *const c_void,
            k_norm_w_f32: *const f32,
            comp_val_w_f32: *const f32,
            comp_gate_w_f32: *const f32,
            positions_dev: *const i32,
            mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            iq_rot_f32: *mut f32,
            lid_cache_f16: *mut c_void,
            n_tokens: i32,
            n_idx_head: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_hy41_indexer_build_pools_mrope(
            lid_cache_f16: *const c_void,
            comp_ape_f32: *const f32,
            comp_norm_w_f32: *const f32,
            pool_mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            pool_k_cache_f16: *mut c_void,
            pool_start: i32,
            pool_end: i32,
            kpool: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32;

        // ------------------------------------------------------------------
        // Hy4.1-flash SigLIP2 vision encoder kernels
        // ------------------------------------------------------------------
        pub fn baku2_vision_gemm_f16(
            a_f16: *const c_void,
            b_f16: *const c_void,
            bias_f32: *const f32,
            c_f16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            add_residual: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_add_f16(
            dst_f16: *mut c_void,
            src_f16: *const c_void,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_layernorm_f16(
            x_f16: *const c_void,
            w_f32: *const f32,
            b_f32: *const f32,
            out_f16: *mut c_void,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_rmsnorm_f16(
            x_f16: *const c_void,
            w_f32: *const f32,
            out_f16: *mut c_void,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_gelu_f16(
            x_f16: *mut c_void,
            n_elems: i64,
            exact_erf: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_attn_f16(
            q_f16: *const c_void,
            k_f16: *const c_void,
            v_f16: *const c_void,
            out_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            head_dim: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_spatial_merge_2x2_f16(
            in_f16: *const c_void,
            out_f16: *mut c_void,
            ph: i32,
            pw: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_append_newline_f16(
            in_f16: *const c_void,
            newline_f32: *const f32,
            out_f16: *mut c_void,
            oh: i32,
            ow: i32,
            out_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_rope_2d_f16(
            qk_f16: *mut c_void,
            pos_w: *const i32,
            pos_h: *const i32,
            n_tokens: i32,
            n_head: i32,
            head_dim: i32,
            theta: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_gather_rows_f16(
            src_f16: *const c_void,
            idx: *const i32,
            dst_f16: *mut c_void,
            n_rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_vision_dequant_q8_0_to_f16(
            src_q8_0: *const c_void,
            dst_f16: *mut c_void,
            n_elems: i64,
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

    #[cfg(not(has_cuda))]
    mod hy41_stubs {
        #![allow(dead_code)]
        use std::ffi::c_void;

        const NO_CUDA: i32 = -1000;

        #[allow(unused_variables)]
        pub unsafe fn baku2_host_alloc_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32 {
            if !ptr.is_null() {
                *ptr = std::ptr::null_mut();
            }
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_host_free_pinned(ptr: *mut c_void) -> i32 {
            0
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_add_f16(
            a_f16: *const c_void,
            b_f16: *const c_void,
            out_f16: *mut c_void,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_merge_routed_f32_to_f16(
            cpu_f32: *const f32,
            hot_f16: *mut c_void,
            n_elems: i32,
            add_to_hot: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_split_qkvg_f16(
            qkvg_f16: *const c_void,
            q_a_f16: *mut c_void,
            kv_f16: *mut c_void,
            gate_f16: *mut c_void,
            n_tokens: i32,
            q_dim: i32,
            kv_dim: i32,
            gate_dim: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_cast_f16_to_f32(
            src_f16: *const c_void,
            dst_f32: *mut f32,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_cast_f32_to_f16(
            src_f32: *const f32,
            dst_f16: *mut c_void,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_bf16_linear_f32(
            weight_bf16: *const c_void,
            x_f16: *const c_void,
            y_f32: *mut f32,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_f32_linear_f32(
            weight_f32: *const f32,
            x_f16: *const c_void,
            y_f32: *mut f32,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_embd_to_streams_f32(
            embd_weight: *const c_void,
            embd_dtype: i32,
            token_ids_dev: *const i32,
            out_streams_f32: *mut f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_ihc_pre_norm(
            x_streams_f32: *const f32,
            hc_fn_f32: *const f32,
            hc_scale_f32: *const f32,
            hc_base_f32: *const f32,
            norm_w_f32: *const f32,
            out_norm_f16: *mut c_void,
            out_post_f32: *mut f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            rms_eps: f32,
            hc_eps: f32,
            hc_mag: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_ihc_post_add(
            x_streams_f32: *mut f32,
            branch_f16: *const c_void,
            post_norm_w_f32: *const f32,
            post_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_add_ihc_post_add(
            x_streams: *mut f32,
            branch_a_f16: *const c_void,
            branch_b_f16: *const c_void,
            post_norm_w: *const f32,
            post_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            hc: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_ihc_head_norm(
            x_streams_f32: *const f32,
            hc_head_fn_f32: *const f32,
            hc_head_scale_f32: *const f32,
            hc_head_base_f32: *const f32,
            output_norm_w_f32: *const f32,
            out_f16: *mut c_void,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            rms_eps: f32,
            hc_eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_engram_norm_rows(
            rows_f32: *const f32,
            valid_f32: *const f32,
            lookup_norm_f32: *const f32,
            out_flat_f16: *mut c_void,
            n_tokens: i32,
            n_cols: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_engram_gate_add(
            x_streams_f32: *mut f32,
            kv_f16: *const c_void,
            kv_b_f32: *const f32,
            engram_gate_f32: *const f32,
            pre_gamma_f32: *const f32,
            hc_scale_f32: *const f32,
            valid_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            hc_mult: i32,
            n_cols: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_mla_q_absorb_rope(
            q_raw_f16: *const c_void,
            wk_b: *const c_void,
            wk_b_dtype: i32,
            positions_dev: *const i32,
            q_full_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            qk_nope_dim: i32,
            qk_rope_dim: i32,
            kv_lora_rank: i32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_mla_kv_norm_rope_write(
            kv_cmpr_pe_f16: *const c_void,
            kv_norm_w_f32: *const f32,
            positions_dev: *const i32,
            kv_cache_f16: *mut c_void,
            n_tokens: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            is_swa: i32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_mla_attention_f16(
            q_full_f16: *const c_void,
            kv_cache_f16: *const c_void,
            attn_sinks_f32: *const f32,
            positions_dev: *const i32,
            selected_pools_dev: *const i32,
            out_latent_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            attn_scale: f32,
            is_swa: i32,
            swa_window: i32,
            cache_cap: i32,
            kpool: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_mla_v_absorb(
            attn_latent_f16: *const c_void,
            wv_b: *const c_void,
            wv_b_dtype: i32,
            out_v_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            kv_lora_rank: i32,
            v_head_dim: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_indexer_prep(
            iq_raw_f16: *const c_void,
            ik_raw_f16: *const c_void,
            k_norm_w_f32: *const f32,
            comp_val_w_f32: *const f32,
            comp_gate_w_f32: *const f32,
            positions_dev: *const i32,
            iq_rot_f32: *mut f32,
            lid_cache_f16: *mut c_void,
            n_tokens: i32,
            n_idx_head: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_indexer_build_pools(
            lid_cache_f16: *const c_void,
            comp_ape_f32: *const f32,
            comp_norm_w_f32: *const f32,
            pool_k_cache_f16: *mut c_void,
            pool_start: i32,
            pool_end: i32,
            kpool: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_indexer_select_pools(
            iq_rot_f32: *const f32,
            pool_k_cache_f16: *const c_void,
            weights_f32: *const f32,
            positions_dev: *const i32,
            selected_pools_dev: *mut i32,
            scratch_scores_f32: *mut f32,
            n_tokens: i32,
            n_idx_head: i32,
            n_idx_dim: i32,
            kpool: i32,
            n_complete_pools: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_moe_router(
            cur_f16: *const c_void,
            gate_inp_f32: *const f32,
            exp_probs_b_f32: *const f32,
            out_ids_dev: *mut i32,
            out_weights_dev: *mut f32,
            n_tokens: i32,
            n_embd: i32,
            n_expert: i32,
            top_k: i32,
            weights_norm: i32,
            weights_scale: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_moe_experts_gpu(
            routed_in_f16: *const c_void,
            expert_ids_dev: *const i32,
            expert_weights_dev: *const f32,
            gate_exps: *const c_void,
            gate_dtype: i32,
            up_exps: *const c_void,
            up_dtype: i32,
            down_exps: *const c_void,
            down_dtype: i32,
            out_f16: *mut c_void,
            scratch_f32: *mut f32,
            n_tokens: i32,
            top_k: i32,
            n_expert: i32,
            n_latent: i32,
            n_ff_exp: i32,
            swiglu_limit: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_moe_experts_gpu_cached(
            routed_in_f16: *const c_void,
            slot_ids_dev: *const i32,
            expert_weights_dev: *const f32,
            gate_cache: *const c_void,
            gate_dtype: i32,
            up_cache: *const c_void,
            up_dtype: i32,
            down_cache: *const c_void,
            down_dtype: i32,
            out_f16: *mut c_void,
            scratch_f32: *mut f32,
            n_tokens: i32,
            top_k: i32,
            n_cache_slots: i32,
            n_latent: i32,
            n_ff_exp: i32,
            swiglu_limit: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_embd_lookup_f16(
            embd_weight: *const c_void,
            embd_dtype: i32,
            token_ids_dev: *const i32,
            out_f16: *mut c_void,
            n_tokens: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_bf16_linear_f16(
            weight_bf16: *const c_void,
            x_f16: *const c_void,
            y_f16: *mut c_void,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_dfly_concat_rmsnorm_f16(
            a_f16: *const c_void,
            a_norm_w_f32: *const f32,
            b_f16: *const c_void,
            b_norm_w_f32: *const f32,
            out_concat_f16: *mut c_void,
            n_embd: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_dfly_build_fused_block_f16(
            seed_emb_f16: *const c_void,
            mask_emb_f16: *const c_void,
            fused_f16: *const c_void,
            gate_f32: *const f32,
            gate1_f32: *const f32,
            gate2_f32: *const f32,
            out_block_f16: *mut c_void,
            q_rows: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_dfly_mla_attn_reuse_f16(
            q_full_f16: *const c_void,
            target_kv_cache_f16: *const c_void,
            draft_kv_block_f16: *const c_void,
            attn_sinks_f32: *const f32,
            selected_pools_dev: *const i32,
            out_latent_f16: *mut c_void,
            q_rows: i32,
            anchor_pos: i32,
            n_head: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            attn_scale: f32,
            target_cap: i32,
            kpool: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_dfly_kv_norm_rope_direct_f16(
            kv_cmpr_pe_f16: *const c_void,
            kv_norm_w_f32: *const f32,
            positions_dev: *const i32,
            draft_kv_f16: *mut c_void,
            n_tokens: i32,
            kv_lora_rank: i32,
            qk_rope_head_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_dfly_mla_attn_reuse_f16_v2(
            q_full_f16: *const c_void,
            target_kv_cache_f16: *const c_void,
            draft_kv_f16: *const c_void,
            attn_sinks_f32: *const f32,
            selected_pools_dev: *const i32,
            positions_dev: *const i32,
            out_latent_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            kv_lora_rank: i32,
            qk_rope_head_dim: i32,
            attn_scale: f32,
            cache_cap: i32,
            kpool: i32,
            n_sel_pools: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_dfly_residual_post_norm_f16(
            x_f16: *mut c_void,
            branch_f16: *const c_void,
            post_norm_w_f32: *const f32,
            n_tokens: i32,
            n_embd: i32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_dfly_logit_add_and_conf(
            logits_f32: *mut f32,
            out_proj_bf16: *const c_void,
            low_f32: *const f32,
            slot_scale: f32,
            slot_h_f16: *const c_void,
            conf_w_f32: *const f32,
            conf_bias: f32,
            out_conf_prob_dev: *mut f32,
            n_vocab: i32,
            n_embd: i32,
            rank: i32,
            conf_with_lc: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_mla_q_absorb_mrope(
            q_raw_f16: *const c_void,
            wk_b: *const c_void,
            wk_b_dtype: i32,
            mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            q_full_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            qk_nope_dim: i32,
            qk_rope_dim: i32,
            kv_lora_rank: i32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_mla_kv_norm_mrope_write(
            kv_cmpr_pe_f16: *const c_void,
            kv_norm_w_f32: *const f32,
            positions_dev: *const i32,
            mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            kv_cache_f16: *mut c_void,
            n_tokens: i32,
            kv_lora_rank: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            is_swa: i32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_indexer_prep_mrope(
            iq_raw_f16: *const c_void,
            ik_raw_f16: *const c_void,
            k_norm_w_f32: *const f32,
            comp_val_w_f32: *const f32,
            comp_gate_w_f32: *const f32,
            positions_dev: *const i32,
            mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            iq_rot_f32: *mut f32,
            lid_cache_f16: *mut c_void,
            n_tokens: i32,
            n_idx_head: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            cache_cap: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_hy41_indexer_build_pools_mrope(
            lid_cache_f16: *const c_void,
            comp_ape_f32: *const f32,
            comp_norm_w_f32: *const f32,
            pool_mrope_pos_dev: *const i32,
            sec0: i32,
            sec1: i32,
            sec2: i32,
            pool_k_cache_f16: *mut c_void,
            pool_start: i32,
            pool_end: i32,
            kpool: i32,
            n_idx_dim: i32,
            qk_rope_dim: i32,
            rms_eps: f32,
            rope_theta: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_gemm_f16(
            a_f16: *const c_void,
            b_f16: *const c_void,
            bias_f32: *const f32,
            c_f16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            add_residual: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_add_f16(
            dst_f16: *mut c_void,
            src_f16: *const c_void,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_layernorm_f16(
            x_f16: *const c_void,
            w_f32: *const f32,
            b_f32: *const f32,
            out_f16: *mut c_void,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_rmsnorm_f16(
            x_f16: *const c_void,
            w_f32: *const f32,
            out_f16: *mut c_void,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_gelu_f16(
            x_f16: *mut c_void,
            n_elems: i64,
            exact_erf: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_attn_f16(
            q_f16: *const c_void,
            k_f16: *const c_void,
            v_f16: *const c_void,
            out_f16: *mut c_void,
            n_tokens: i32,
            n_head: i32,
            head_dim: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_spatial_merge_2x2_f16(
            in_f16: *const c_void,
            out_f16: *mut c_void,
            ph: i32,
            pw: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_append_newline_f16(
            in_f16: *const c_void,
            newline_f32: *const f32,
            out_f16: *mut c_void,
            oh: i32,
            ow: i32,
            out_dim: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_rope_2d_f16(
            qk_f16: *mut c_void,
            pos_w: *const i32,
            pos_h: *const i32,
            n_tokens: i32,
            n_head: i32,
            head_dim: i32,
            theta: f32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_gather_rows_f16(
            src_f16: *const c_void,
            idx: *const i32,
            dst_f16: *mut c_void,
            n_rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
        #[allow(unused_variables)]
        pub unsafe fn baku2_vision_dequant_q8_0_to_f16(
            src_q8_0: *const c_void,
            dst_f16: *mut c_void,
            n_elems: i64,
            stream: *mut c_void,
        ) -> i32 {
            NO_CUDA
        }
    }

    #[cfg(not(has_cuda))]
    pub use hy41_stubs::*;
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

/// Query free and total device memory in bytes via `cudaMemGetInfo`.
/// Without CUDA support compiled in, returns `Ok((0, 0))`.
pub fn cuda_mem_info() -> Result<(usize, usize)> {
    #[cfg(has_cuda)]
    {
        let mut free = 0usize;
        let mut total = 0usize;
        check(unsafe { raw::cudaMemGetInfo(&mut free, &mut total) })?;
        Ok((free, total))
    }
    #[cfg(not(has_cuda))]
    {
        Ok((0, 0))
    }
}

/// Owned device allocation. Freed automatically through `baku2_cuda_free`.
///
/// A `DeviceBuf` created with [`DeviceBuf::alias_slice`] is a non-owning view
/// into another allocation and does not free the underlying memory on drop.
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
    owned: bool,
}

/// Required byte alignment for aliased device sub-buffers. CUDA allocations
/// are at least 256-byte aligned; 4-byte aligned offsets keep every view
/// valid for the `f32`/`i32`/`f16` element accesses used by the FFI kernels
/// (the MoE pack layout additionally aligns its sections to 16 bytes).
const DEVICE_ALIAS_ALIGN: usize = 4;

fn validate_alias_range(total_bytes: usize, offset_bytes: usize, len_bytes: usize) -> Result<()> {
    if offset_bytes % DEVICE_ALIAS_ALIGN != 0 {
        bail!(
            "device alias offset {offset_bytes} is not {DEVICE_ALIAS_ALIGN}-byte aligned"
        );
    }
    if offset_bytes
        .checked_add(len_bytes)
        .map(|end| end > total_bytes)
        .unwrap_or(true)
    {
        bail!(
            "device alias range at offset {offset_bytes} of {len_bytes} bytes exceeds buffer size {total_bytes}"
        );
    }
    Ok(())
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
                owned: true,
            });
        }
        let mut ptr: *mut c_void = null_mut();
        check(unsafe { raw::baku2_cuda_malloc(&mut ptr, bytes) })?;
        if ptr.is_null() {
            bail!("baku2_cuda_malloc returned null for {bytes} bytes");
        }
        Ok(Self {
            ptr,
            bytes,
            owned: true,
        })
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

    /// Whether this handle owns (and will free on drop) its allocation.
    pub fn is_owned(&self) -> bool {
        self.owned
    }

    /// Create a non-owning view over `[offset_bytes .. offset_bytes + len_bytes)`
    /// of this device buffer.
    ///
    /// The offset must be 4-byte aligned and the range must lie within the
    /// buffer. The view can be passed to any API taking `&DeviceBuf` /
    /// `&mut DeviceBuf`; dropping it never frees the underlying allocation.
    ///
    /// # Safety
    /// The returned view must not outlive the buffer it aliases, and the
    /// owning buffer must not be reallocated or dropped while the view (or a
    /// CUDA Graph node captured from it) still refers to the memory.
    pub unsafe fn alias_slice(&self, offset_bytes: usize, len_bytes: usize) -> Result<Self> {
        validate_alias_range(self.bytes, offset_bytes, len_bytes)?;
        if !self.ptr.is_null() && (self.ptr as usize) % DEVICE_ALIAS_ALIGN != 0 {
            bail!("device buffer base pointer is not {DEVICE_ALIAS_ALIGN}-byte aligned");
        }
        let ptr = if self.ptr.is_null() || len_bytes == 0 {
            null_mut()
        } else {
            (self.ptr as *mut u8).add(offset_bytes) as *mut c_void
        };
        Ok(Self {
            ptr,
            bytes: len_bytes,
            owned: false,
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.owned && !self.ptr.is_null() {
            // Errors during drop are intentionally ignored; there is nothing
            // useful the caller can do and reporting would require panicking.
            let _ = unsafe { raw::baku2_cuda_free(self.ptr) };
        }
        self.ptr = null_mut();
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

/// Owned CUDA event for fine-grained GPU/CPU synchronization without stalling
/// an entire stream.
#[cfg(has_cuda)]
pub struct CudaEvent {
    event: *mut c_void,
}

#[cfg(has_cuda)]
unsafe impl Send for CudaEvent {}

#[cfg(has_cuda)]
impl CudaEvent {
    /// `cudaEventDisableTiming`: minimum-latency event without timing overhead.
    const DISABLE_TIMING: u32 = 0x02;

    /// Create a new disabled-timing CUDA event.
    pub fn new() -> Result<Self> {
        let mut event: *mut c_void = null_mut();
        check(unsafe {
            raw::cudaEventCreateWithFlags(&mut event, Self::DISABLE_TIMING)
        })?;
        Ok(Self { event })
    }

    /// Create a timing-enabled CUDA event (flags `0`) for profiling with
    /// [`Self::elapsed_ms`].
    pub fn new_timed() -> Result<Self> {
        let mut event: *mut c_void = null_mut();
        check(unsafe { raw::cudaEventCreateWithFlags(&mut event, 0) })?;
        Ok(Self { event })
    }

    /// Elapsed milliseconds from this (start) event to `end`.
    ///
    /// Both events must already have completed (for example after
    /// `stream.sync()`), otherwise the CUDA runtime reports an error.
    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
        let mut ms = 0.0f32;
        check(unsafe { raw::cudaEventElapsedTime(&mut ms, self.event, end.event) })?;
        Ok(ms)
    }

    /// Record this event on `stream` at the current point in the stream.
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { raw::cudaEventRecord(self.event, stream.raw()) })
    }

    /// Wait until the most recent recorded event has completed.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { raw::cudaEventSynchronize(self.event) })
    }
}

#[cfg(has_cuda)]
impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.event.is_null() {
            let _ = unsafe { raw::cudaEventDestroy(self.event) };
            self.event = null_mut();
        }
    }
}

/// Host-only no-op stand-in for [`CudaEvent`] when built without CUDA.
#[cfg(not(has_cuda))]
pub struct CudaEvent {
    _private: (),
}

#[cfg(not(has_cuda))]
impl CudaEvent {
    pub fn new() -> Result<Self> {
        Ok(Self { _private: () })
    }

    pub fn new_timed() -> Result<Self> {
        Ok(Self { _private: () })
    }

    pub fn elapsed_ms(&self, _end: &CudaEvent) -> Result<f32> {
        Ok(0.0)
    }

    pub fn record(&self, _stream: &CudaStream) -> Result<()> {
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(())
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

// ---------------------------------------------------------------------------
// Hy4.1-flash host pinned buffers and kernel-launch wrappers
// ---------------------------------------------------------------------------

/// Page-locked (pinned) host staging buffer used for fast GPU<->CPU MoE handoff.
///
/// Under `#[cfg(has_cuda)]` the memory is allocated with
/// `baku2_host_alloc_pinned` and released on drop; on host-only builds it is a
/// plain zeroed `Vec<u8>` so the exact same code paths compile and unit tests
/// can exercise the orchestration logic.
pub struct PinnedHostBuf {
    #[cfg(has_cuda)]
    ptr: *mut c_void,
    #[cfg(not(has_cuda))]
    data: Vec<u8>,
    bytes: usize,
}

unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    /// Allocate a zeroed pinned host buffer of `bytes` bytes.
    pub fn new(bytes: usize) -> Result<Self> {
        #[cfg(has_cuda)]
        {
            if bytes == 0 {
                return Ok(Self {
                    ptr: null_mut(),
                    bytes: 0,
                });
            }
            let mut ptr: *mut c_void = null_mut();
            check(unsafe { raw::baku2_host_alloc_pinned(&mut ptr, bytes) })?;
            if ptr.is_null() {
                bail!("baku2_host_alloc_pinned returned null for {bytes} bytes");
            }
            unsafe {
                std::ptr::write_bytes(ptr as *mut u8, 0, bytes);
            }
            Ok(Self { ptr, bytes })
        }
        #[cfg(not(has_cuda))]
        {
            Ok(Self {
                data: vec![0u8; bytes],
                bytes,
            })
        }
    }

    /// Pointer to the underlying host bytes.
    pub fn as_ptr(&self) -> *const u8 {
        #[cfg(has_cuda)]
        {
            self.ptr as *const u8
        }
        #[cfg(not(has_cuda))]
        {
            self.data.as_ptr()
        }
    }

    /// Mutable pointer to the underlying host bytes.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        #[cfg(has_cuda)]
        {
            self.ptr as *mut u8
        }
        #[cfg(not(has_cuda))]
        {
            self.data.as_mut_ptr()
        }
    }

    /// Borrow the host bytes as a slice.
    pub fn as_slice(&self) -> &[u8] {
        if self.bytes == 0 {
            return &[];
        }
        // SAFETY: `self` owns `bytes` valid bytes of pinned host memory.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.bytes) }
    }

    /// Mutably borrow the host bytes as a slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.bytes == 0 {
            return &mut [];
        }
        // SAFETY: `self` owns `bytes` valid bytes of pinned host memory and the
        // mutable borrow guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.bytes) }
    }

    /// Allocated byte size.
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// Zero the entire buffer.
    pub fn zero(&mut self) {
        if self.bytes > 0 {
            unsafe {
                std::ptr::write_bytes(self.as_mut_ptr(), 0, self.bytes);
            }
        }
    }

    /// Reinterpret the buffer as `f32` elements.
    pub fn as_f32_slice(&self) -> &[f32] {
        assert!(self.bytes % 4 == 0, "buffer size is not a multiple of 4");
        // SAFETY: pointer is valid, properly aligned for pinned/cuda allocation,
        // and length is bounded by the allocation.
        unsafe { std::slice::from_raw_parts(self.as_ptr() as *const f32, self.bytes / 4) }
    }

    /// Reinterpret the buffer as mutable `f32` elements.
    pub fn as_f32_mut_slice(&mut self) -> &mut [f32] {
        assert!(self.bytes % 4 == 0, "buffer size is not a multiple of 4");
        // SAFETY: see above; exclusive borrow guarantees aliasing safety.
        unsafe {
            std::slice::from_raw_parts_mut(self.as_mut_ptr() as *mut f32, self.bytes / 4)
        }
    }

    /// Reinterpret the buffer as `i32` elements.
    pub fn as_i32_slice(&self) -> &[i32] {
        assert!(self.bytes % 4 == 0, "buffer size is not a multiple of 4");
        unsafe { std::slice::from_raw_parts(self.as_ptr() as *const i32, self.bytes / 4) }
    }

    /// Reinterpret the buffer as mutable `i32` elements.
    pub fn as_i32_mut_slice(&mut self) -> &mut [i32] {
        assert!(self.bytes % 4 == 0, "buffer size is not a multiple of 4");
        unsafe {
            std::slice::from_raw_parts_mut(self.as_mut_ptr() as *mut i32, self.bytes / 4)
        }
    }

    /// Enqueue an asynchronous device-to-host copy from `src` (at byte offset
    /// `src_byte_offset`) into this buffer on `stream`.
    pub fn copy_from_device_on(
        &mut self,
        src: &DeviceBuf,
        src_byte_offset: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.copy_from_device_range_on(src, src_byte_offset, 0, self.bytes, stream)
    }

    /// Enqueue an asynchronous device-to-host copy of `bytes` bytes from
    /// `src` at `src_byte_offset` into this buffer at `dst_byte_offset`.
    pub fn copy_from_device_range_on(
        &mut self,
        src: &DeviceBuf,
        src_byte_offset: usize,
        dst_byte_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if src_byte_offset
            .checked_add(bytes)
            .map(|end| end > src.bytes)
            .unwrap_or(true)
        {
            bail!(
                "pinned D2H copy of {bytes} bytes at device offset {src_byte_offset} exceeds buffer size {}",
                src.bytes
            );
        }
        if dst_byte_offset
            .checked_add(bytes)
            .map(|end| end > self.bytes)
            .unwrap_or(true)
        {
            bail!(
                "pinned D2H copy of {bytes} bytes at host offset {dst_byte_offset} exceeds buffer size {}",
                self.bytes
            );
        }
        let src_ptr = unsafe { (src.ptr as *const u8).add(src_byte_offset) as *const c_void };
        let dst_ptr = unsafe { self.as_mut_ptr().add(dst_byte_offset) as *mut c_void };
        check(unsafe { raw::baku2_cuda_memcpy_d2h(dst_ptr, src_ptr, bytes, stream.raw()) })
    }

    /// Enqueue an asynchronous host-to-device copy from this buffer into `dst`
    /// (at byte offset `dst_byte_offset`) on `stream`.
    pub fn copy_to_device_on(
        &self,
        dst: &mut DeviceBuf,
        dst_byte_offset: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.copy_to_device_range_on(dst, dst_byte_offset, 0, self.bytes, stream)
    }

    /// Enqueue an asynchronous host-to-device copy of `bytes` bytes from this
    /// buffer at `src_byte_offset` into `dst` at `dst_byte_offset`.
    pub fn copy_to_device_range_on(
        &self,
        dst: &mut DeviceBuf,
        dst_byte_offset: usize,
        src_byte_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst_byte_offset
            .checked_add(bytes)
            .map(|end| end > dst.bytes)
            .unwrap_or(true)
        {
            bail!(
                "pinned H2D copy of {bytes} bytes at device offset {dst_byte_offset} exceeds buffer size {}",
                dst.bytes
            );
        }
        if src_byte_offset
            .checked_add(bytes)
            .map(|end| end > self.bytes)
            .unwrap_or(true)
        {
            bail!(
                "pinned H2D copy of {bytes} bytes at host offset {src_byte_offset} exceeds buffer size {}",
                self.bytes
            );
        }
        let dst_ptr = unsafe { (dst.ptr as *mut u8).add(dst_byte_offset) as *mut c_void };
        let src_ptr = unsafe { self.as_ptr().add(src_byte_offset) as *const c_void };
        check(unsafe { raw::baku2_cuda_memcpy_h2d(dst_ptr, src_ptr, bytes, stream.raw()) })
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        #[cfg(has_cuda)]
        {
            if !self.ptr.is_null() {
                let _ = unsafe { raw::baku2_host_free_pinned(self.ptr) };
                self.ptr = null_mut();
            }
        }
    }
}

fn as_i64(v: usize, what: &str) -> Result<i64> {
    i64::try_from(v).with_context(|| format!("{what} ({v}) does not fit in i64"))
}

/// Elementwise FP16 add: `out = a + b`.
pub fn hy41_add_f16(
    a: &DeviceBuf,
    b: &DeviceBuf,
    out: &mut DeviceBuf,
    n_elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n = as_i64(n_elems, "n_elems")?;
    check(unsafe {
        raw::baku2_hy41_add_f16(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            n,
            stream.raw(),
        )
    })
}

/// Merge CPU-produced FP32 routed-expert output into a GPU FP16 buffer.
/// `add_to_hot` selects accumulate-into-hot vs overwrite.
pub fn hy41_merge_routed_f32_to_f16(
    cpu_f32: &DeviceBuf,
    hot_f16: &mut DeviceBuf,
    n_elems: usize,
    add_to_hot: bool,
    stream: &CudaStream,
) -> Result<()> {
    let n = as_i32(n_elems, "n_elems")?;
    check(unsafe {
        raw::baku2_hy41_merge_routed_f32_to_f16(
            cpu_f32.as_ptr() as *const f32,
            hot_f16.as_mut_ptr(),
            n,
            if add_to_hot { 1 } else { 0 },
            stream.raw(),
        )
    })
}

/// Split fused FP16 rows `[n_tokens, q_dim + kv_dim + gate_dim]` into three
/// contiguous FP16 buffers.
#[allow(clippy::too_many_arguments)]
pub fn hy41_split_qkvg_f16(
    qkvg_f16: &DeviceBuf,
    q_a_f16: &mut DeviceBuf,
    kv_f16: &mut DeviceBuf,
    gate_f16: &mut DeviceBuf,
    n_tokens: usize,
    q_dim: usize,
    kv_dim: usize,
    gate_dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let q_i = as_i32(q_dim, "q_dim")?;
    let kv_i = as_i32(kv_dim, "kv_dim")?;
    let gate_i = as_i32(gate_dim, "gate_dim")?;
    check(unsafe {
        raw::baku2_hy41_split_qkvg_f16(
            qkvg_f16.as_ptr(),
            q_a_f16.as_mut_ptr(),
            kv_f16.as_mut_ptr(),
            gate_f16.as_mut_ptr(),
            n_tokens_i,
            q_i,
            kv_i,
            gate_i,
            stream.raw(),
        )
    })
}

/// Cast FP16 elements to FP32.
pub fn hy41_cast_f16_to_f32(
    src: &DeviceBuf,
    dst: &mut DeviceBuf,
    n_elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n = as_i64(n_elems, "n_elems")?;
    check(unsafe {
        raw::baku2_hy41_cast_f16_to_f32(
            src.as_ptr(),
            dst.as_mut_ptr() as *mut f32,
            n,
            stream.raw(),
        )
    })
}

/// Cast FP32 elements to FP16.
pub fn hy41_cast_f32_to_f16(
    src: &DeviceBuf,
    dst: &mut DeviceBuf,
    n_elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n = as_i64(n_elems, "n_elems")?;
    check(unsafe {
        raw::baku2_hy41_cast_f32_to_f16(
            src.as_ptr() as *const f32,
            dst.as_mut_ptr(),
            n,
            stream.raw(),
        )
    })
}

/// BF16 weight FP32-output linear: `y[m, n_out] = x_f16[m, k_in] @ W_bf16[n_out, k_in]^T`.
#[allow(clippy::too_many_arguments)]
pub fn hy41_bf16_linear_f32(
    weight: &DeviceBuf,
    x_f16: &DeviceBuf,
    y_f32: &mut DeviceBuf,
    m: usize,
    n_out: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let n_i = as_i32(n_out, "n_out")?;
    let k_i = as_i32(k_in, "k_in")?;
    check(unsafe {
        raw::baku2_hy41_bf16_linear_f32(
            weight.as_ptr(),
            x_f16.as_ptr(),
            y_f32.as_mut_ptr() as *mut f32,
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    })
}

/// F32 weight FP32-output linear: `y[m, n_out] = x_f16[m, k_in] @ W_f32[n_out, k_in]^T`.
#[allow(clippy::too_many_arguments)]
pub fn hy41_f32_linear_f32(
    weight: &DeviceBuf,
    x_f16: &DeviceBuf,
    y_f32: &mut DeviceBuf,
    m: usize,
    n_out: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let n_i = as_i32(n_out, "n_out")?;
    let k_i = as_i32(k_in, "k_in")?;
    check(unsafe {
        raw::baku2_hy41_f32_linear_f32(
            weight.as_ptr() as *const f32,
            x_f16.as_ptr(),
            y_f32.as_mut_ptr() as *mut f32,
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    })
}

/// Embedding lookup replicated across `hc_mult` iHC streams (FP32).
#[allow(clippy::too_many_arguments)]
pub fn hy41_embd_to_streams_f32(
    embd_weight: &DeviceBuf,
    embd_dtype: GgmlType,
    token_ids_dev: &DeviceBuf,
    out_streams_f32: &mut DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    hc_mult: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let hc_i = as_i32(hc_mult, "hc_mult")?;
    check(unsafe {
        raw::baku2_hy41_embd_to_streams_f32(
            embd_weight.as_ptr(),
            embd_dtype as i32,
            token_ids_dev.as_ptr() as *const i32,
            out_streams_f32.as_mut_ptr() as *mut f32,
            n_tokens_i,
            n_embd_i,
            hc_i,
            stream.raw(),
        )
    })
}

/// Fused iHC pre-reduce + RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn hy41_ihc_pre_norm(
    x_streams_f32: &DeviceBuf,
    hc_fn_f32: &DeviceBuf,
    hc_scale_f32: &DeviceBuf,
    hc_base_f32: &DeviceBuf,
    norm_w_f32: &DeviceBuf,
    out_norm_f16: &mut DeviceBuf,
    out_post_f32: &mut DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    hc_mult: usize,
    rms_eps: f32,
    hc_eps: f32,
    hc_mag: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let hc_i = as_i32(hc_mult, "hc_mult")?;
    check(unsafe {
        raw::baku2_hy41_ihc_pre_norm(
            x_streams_f32.as_ptr() as *const f32,
            hc_fn_f32.as_ptr() as *const f32,
            hc_scale_f32.as_ptr() as *const f32,
            hc_base_f32.as_ptr() as *const f32,
            norm_w_f32.as_ptr() as *const f32,
            out_norm_f16.as_mut_ptr(),
            out_post_f32.as_mut_ptr() as *mut f32,
            n_tokens_i,
            n_embd_i,
            hc_i,
            rms_eps,
            hc_eps,
            hc_mag,
            stream.raw(),
        )
    })
}

/// Fused optional post-RMSNorm + iHC identity post-add.
#[allow(clippy::too_many_arguments)]
pub fn hy41_ihc_post_add(
    x_streams_f32: &mut DeviceBuf,
    branch_f16: &DeviceBuf,
    post_norm_w_f32: &DeviceBuf,
    post_f32: &DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    hc_mult: usize,
    rms_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let hc_i = as_i32(hc_mult, "hc_mult")?;
    check(unsafe {
        raw::baku2_hy41_ihc_post_add(
            x_streams_f32.as_mut_ptr() as *mut f32,
            branch_f16.as_ptr(),
            post_norm_w_f32.as_ptr() as *const f32,
            post_f32.as_ptr() as *const f32,
            n_tokens_i,
            n_embd_i,
            hc_i,
            rms_eps,
            stream.raw(),
        )
    })
}

/// Fused branch add + iHC identity post-add (equivalent to `hy41_add_f16`
/// followed by `hy41_ihc_post_add`, without an intermediate FP16 buffer).
#[allow(clippy::too_many_arguments)]
pub fn hy41_add_ihc_post_add(
    x_streams: &mut DeviceBuf,
    branch_a_f16: &DeviceBuf,
    branch_b_f16: &DeviceBuf,
    post_norm_w: &DeviceBuf,
    post_f32: &DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    hc: usize,
    rms_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let hc_i = as_i32(hc, "hc")?;
    check(unsafe {
        raw::baku2_hy41_add_ihc_post_add(
            x_streams.as_mut_ptr() as *mut f32,
            branch_a_f16.as_ptr(),
            branch_b_f16.as_ptr(),
            post_norm_w.as_ptr() as *const f32,
            post_f32.as_ptr() as *const f32,
            n_tokens_i,
            n_embd_i,
            hc_i,
            rms_eps,
            stream.raw(),
        )
    })
}

/// Fused final iHC head reduce + output_norm for `n_tokens` starting at
/// `token_offset` within `x_streams_f32`.
#[allow(clippy::too_many_arguments)]
pub fn hy41_ihc_head_norm(
    x_streams_f32: &DeviceBuf,
    token_offset: usize,
    hc_head_fn_f32: &DeviceBuf,
    hc_head_scale_f32: &DeviceBuf,
    hc_head_base_f32: &DeviceBuf,
    output_norm_w_f32: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    hc_mult: usize,
    rms_eps: f32,
    hc_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let hc_i = as_i32(hc_mult, "hc_mult")?;
    let elem_offset = token_offset
        .checked_mul(hc_mult)
        .and_then(|v| v.checked_mul(n_embd))
        .ok_or_else(|| anyhow::anyhow!("x_streams offset overflow"))?;
    let x_ptr = unsafe { (x_streams_f32.as_ptr() as *const f32).add(elem_offset) };
    check(unsafe {
        raw::baku2_hy41_ihc_head_norm(
            x_ptr,
            hc_head_fn_f32.as_ptr() as *const f32,
            hc_head_scale_f32.as_ptr() as *const f32,
            hc_head_base_f32.as_ptr() as *const f32,
            output_norm_w_f32.as_ptr() as *const f32,
            out_f16.as_mut_ptr(),
            n_tokens_i,
            n_embd_i,
            hc_i,
            rms_eps,
            hc_eps,
            stream.raw(),
        )
    })
}

/// Per-head Engram row RMSNorm + lookup_norm + valid mask -> flat FP16.
#[allow(clippy::too_many_arguments)]
pub fn hy41_engram_norm_rows(
    rows_f32: &DeviceBuf,
    valid_f32: &DeviceBuf,
    lookup_norm_f32: &DeviceBuf,
    out_flat_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_cols: usize,
    head_dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_cols_i = as_i32(n_cols, "n_cols")?;
    let head_dim_i = as_i32(head_dim, "head_dim")?;
    check(unsafe {
        raw::baku2_hy41_engram_norm_rows(
            rows_f32.as_ptr() as *const f32,
            valid_f32.as_ptr() as *const f32,
            lookup_norm_f32.as_ptr() as *const f32,
            out_flat_f16.as_mut_ptr(),
            n_tokens_i,
            n_cols_i,
            head_dim_i,
            stream.raw(),
        )
    })
}

/// Fused Engram bias + cosine gate + value norm + stream delta add.
#[allow(clippy::too_many_arguments)]
pub fn hy41_engram_gate_add(
    x_streams_f32: &mut DeviceBuf,
    kv_f16: &DeviceBuf,
    kv_b_f32: &DeviceBuf,
    engram_gate_f32: &DeviceBuf,
    pre_gamma_f32: &DeviceBuf,
    hc_scale_f32: &DeviceBuf,
    valid_f32: &DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    hc_mult: usize,
    n_cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let hc_i = as_i32(hc_mult, "hc_mult")?;
    let n_cols_i = as_i32(n_cols, "n_cols")?;
    check(unsafe {
        raw::baku2_hy41_engram_gate_add(
            x_streams_f32.as_mut_ptr() as *mut f32,
            kv_f16.as_ptr(),
            kv_b_f32.as_ptr() as *const f32,
            engram_gate_f32.as_ptr() as *const f32,
            pre_gamma_f32.as_ptr() as *const f32,
            hc_scale_f32.as_ptr() as *const f32,
            valid_f32.as_ptr() as *const f32,
            n_tokens_i,
            n_embd_i,
            hc_i,
            n_cols_i,
            stream.raw(),
        )
    })
}

/// Absorb `wk_b` into `q_nope` + interleaved NORM RoPE on `q_pe`.
#[allow(clippy::too_many_arguments)]
pub fn hy41_mla_q_absorb_rope(
    q_raw_f16: &DeviceBuf,
    wk_b: &DeviceBuf,
    wk_b_dtype: GgmlType,
    positions_dev: &DeviceBuf,
    q_full_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    qk_nope_dim: usize,
    qk_rope_dim: usize,
    kv_lora_rank: usize,
    rope_theta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let nope_i = as_i32(qk_nope_dim, "qk_nope_dim")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    check(unsafe {
        raw::baku2_hy41_mla_q_absorb_rope(
            q_raw_f16.as_ptr(),
            wk_b.as_ptr(),
            wk_b_dtype as i32,
            positions_dev.as_ptr() as *const i32,
            q_full_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            nope_i,
            rope_i,
            kv_i,
            rope_theta,
            stream.raw(),
        )
    })
}

/// RMSNorm `kv_cmpr` + interleaved NORM RoPE on `k_pe` + write into KV cache.
#[allow(clippy::too_many_arguments)]
pub fn hy41_mla_kv_norm_rope_write(
    kv_cmpr_pe_f16: &DeviceBuf,
    kv_norm_w_f32: &DeviceBuf,
    positions_dev: &DeviceBuf,
    kv_cache_f16: &mut DeviceBuf,
    n_tokens: usize,
    kv_lora_rank: usize,
    qk_rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    is_swa: bool,
    cache_cap: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let cap_i = as_i32(cache_cap, "cache_cap")?;
    check(unsafe {
        raw::baku2_hy41_mla_kv_norm_rope_write(
            kv_cmpr_pe_f16.as_ptr(),
            kv_norm_w_f32.as_ptr() as *const f32,
            positions_dev.as_ptr() as *const i32,
            kv_cache_f16.as_mut_ptr(),
            n_tokens_i,
            kv_i,
            rope_i,
            rms_eps,
            rope_theta,
            if is_swa { 1 } else { 0 },
            cap_i,
            stream.raw(),
        )
    })
}

/// Absorbed MLA attention with learnable sinks and optional sparse pool selection.
#[allow(clippy::too_many_arguments)]
pub fn hy41_mla_attention_f16(
    q_full_f16: &DeviceBuf,
    kv_cache_f16: &DeviceBuf,
    attn_sinks_f32: Option<&DeviceBuf>,
    positions_dev: &DeviceBuf,
    selected_pools_dev: Option<&DeviceBuf>,
    out_latent_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    kv_lora_rank: usize,
    qk_rope_dim: usize,
    attn_scale: f32,
    is_swa: bool,
    swa_window: usize,
    cache_cap: usize,
    kpool: usize,
    n_sel_pools: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let swa_i = as_i32(swa_window, "swa_window")?;
    let cap_i = as_i32(cache_cap, "cache_cap")?;
    let kpool_i = as_i32(kpool, "kpool")?;
    let nsel_i = as_i32(n_sel_pools, "n_sel_pools")?;
    let sinks_ptr = attn_sinks_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    let sel_ptr = selected_pools_dev
        .map(|b| b.as_ptr() as *const i32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_hy41_mla_attention_f16(
            q_full_f16.as_ptr(),
            kv_cache_f16.as_ptr(),
            sinks_ptr,
            positions_dev.as_ptr() as *const i32,
            sel_ptr,
            out_latent_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            kv_i,
            rope_i,
            attn_scale,
            if is_swa { 1 } else { 0 },
            swa_i,
            cap_i,
            kpool_i,
            nsel_i,
            stream.raw(),
        )
    })
}

/// Absorb `wv_b` into attention latent output.
#[allow(clippy::too_many_arguments)]
pub fn hy41_mla_v_absorb(
    attn_latent_f16: &DeviceBuf,
    wv_b: &DeviceBuf,
    wv_b_dtype: GgmlType,
    out_v_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    kv_lora_rank: usize,
    v_head_dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    let v_i = as_i32(v_head_dim, "v_head_dim")?;
    check(unsafe {
        raw::baku2_hy41_mla_v_absorb(
            attn_latent_f16.as_ptr(),
            wv_b.as_ptr(),
            wv_b_dtype as i32,
            out_v_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            kv_i,
            v_i,
            stream.raw(),
        )
    })
}

/// IndexPool step 1: indexer prep + lid cache write.
#[allow(clippy::too_many_arguments)]
pub fn hy41_indexer_prep(
    iq_raw_f16: &DeviceBuf,
    ik_raw_f16: &DeviceBuf,
    k_norm_w_f32: &DeviceBuf,
    comp_val_w_f32: &DeviceBuf,
    comp_gate_w_f32: &DeviceBuf,
    positions_dev: &DeviceBuf,
    iq_rot_f32: &mut DeviceBuf,
    lid_cache_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_idx_head: usize,
    n_idx_dim: usize,
    qk_rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    cache_cap: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_idx_head, "n_idx_head")?;
    let dim_i = as_i32(n_idx_dim, "n_idx_dim")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let cap_i = as_i32(cache_cap, "cache_cap")?;
    check(unsafe {
        raw::baku2_hy41_indexer_prep(
            iq_raw_f16.as_ptr(),
            ik_raw_f16.as_ptr(),
            k_norm_w_f32.as_ptr() as *const f32,
            comp_val_w_f32.as_ptr() as *const f32,
            comp_gate_w_f32.as_ptr() as *const f32,
            positions_dev.as_ptr() as *const i32,
            iq_rot_f32.as_mut_ptr() as *mut f32,
            lid_cache_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            dim_i,
            rope_i,
            rms_eps,
            rope_theta,
            cap_i,
            stream.raw(),
        )
    })
}

/// IndexPool step 2: build pooled keys for pools `[pool_start, pool_end)`.
#[allow(clippy::too_many_arguments)]
pub fn hy41_indexer_build_pools(
    lid_cache_f16: &DeviceBuf,
    comp_ape_f32: &DeviceBuf,
    comp_norm_w_f32: &DeviceBuf,
    pool_k_cache_f16: &mut DeviceBuf,
    pool_start: usize,
    pool_end: usize,
    kpool: usize,
    n_idx_dim: usize,
    qk_rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let start_i = as_i32(pool_start, "pool_start")?;
    let end_i = as_i32(pool_end, "pool_end")?;
    let kpool_i = as_i32(kpool, "kpool")?;
    let dim_i = as_i32(n_idx_dim, "n_idx_dim")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    check(unsafe {
        raw::baku2_hy41_indexer_build_pools(
            lid_cache_f16.as_ptr(),
            comp_ape_f32.as_ptr() as *const f32,
            comp_norm_w_f32.as_ptr() as *const f32,
            pool_k_cache_f16.as_mut_ptr(),
            start_i,
            end_i,
            kpool_i,
            dim_i,
            rope_i,
            rms_eps,
            rope_theta,
            stream.raw(),
        )
    })
}

/// Absorb `wk_b` into `q_nope` + interleaved M-RoPE on `q_pe`.
///
/// `mrope_pos_dev` is `[n_tokens, 3]` int32 `(pt, py, px)`; `sections` is
/// `[sec0, sec1, sec2]` from `Hy41Config::rope_sections[..3]`.
#[allow(clippy::too_many_arguments)]
pub fn hy41_mla_q_absorb_mrope(
    q_raw_f16: &DeviceBuf,
    wk_b: &DeviceBuf,
    wk_b_dtype: GgmlType,
    mrope_pos_dev: &DeviceBuf,
    sections: [i32; 3],
    q_full_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    qk_nope_dim: usize,
    qk_rope_dim: usize,
    kv_lora_rank: usize,
    rope_theta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let nope_i = as_i32(qk_nope_dim, "qk_nope_dim")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    check(unsafe {
        raw::baku2_hy41_mla_q_absorb_mrope(
            q_raw_f16.as_ptr(),
            wk_b.as_ptr(),
            wk_b_dtype as i32,
            mrope_pos_dev.as_ptr() as *const i32,
            sections[0],
            sections[1],
            sections[2],
            q_full_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            nope_i,
            rope_i,
            kv_i,
            rope_theta,
            stream.raw(),
        )
    })
}

/// RMSNorm `kv_cmpr` + interleaved M-RoPE on `k_pe` + write into KV cache.
///
/// Cache slot indexing uses `kv_positions_dev`; rotary angles use
/// `mrope_pos_dev` (`[n_tokens, 3]`).
#[allow(clippy::too_many_arguments)]
pub fn hy41_mla_kv_norm_mrope_write(
    kv_cmpr_pe_f16: &DeviceBuf,
    kv_norm_w_f32: &DeviceBuf,
    kv_positions_dev: &DeviceBuf,
    mrope_pos_dev: &DeviceBuf,
    sections: [i32; 3],
    kv_cache_f16: &mut DeviceBuf,
    n_tokens: usize,
    kv_lora_rank: usize,
    qk_rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    is_swa: bool,
    cache_cap: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let cap_i = as_i32(cache_cap, "cache_cap")?;
    check(unsafe {
        raw::baku2_hy41_mla_kv_norm_mrope_write(
            kv_cmpr_pe_f16.as_ptr(),
            kv_norm_w_f32.as_ptr() as *const f32,
            kv_positions_dev.as_ptr() as *const i32,
            mrope_pos_dev.as_ptr() as *const i32,
            sections[0],
            sections[1],
            sections[2],
            kv_cache_f16.as_mut_ptr(),
            n_tokens_i,
            kv_i,
            rope_i,
            rms_eps,
            rope_theta,
            if is_swa { 1 } else { 0 },
            cap_i,
            stream.raw(),
        )
    })
}

/// IndexPool step 1 with interleaved M-RoPE: indexer prep + lid cache write.
#[allow(clippy::too_many_arguments)]
pub fn hy41_indexer_prep_mrope(
    iq_raw_f16: &DeviceBuf,
    ik_raw_f16: &DeviceBuf,
    k_norm_w_f32: &DeviceBuf,
    comp_val_w_f32: &DeviceBuf,
    comp_gate_w_f32: &DeviceBuf,
    kv_positions_dev: &DeviceBuf,
    mrope_pos_dev: &DeviceBuf,
    sections: [i32; 3],
    iq_rot_f32: &mut DeviceBuf,
    lid_cache_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_idx_head: usize,
    n_idx_dim: usize,
    qk_rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    cache_cap: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_idx_head, "n_idx_head")?;
    let dim_i = as_i32(n_idx_dim, "n_idx_dim")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let cap_i = as_i32(cache_cap, "cache_cap")?;
    check(unsafe {
        raw::baku2_hy41_indexer_prep_mrope(
            iq_raw_f16.as_ptr(),
            ik_raw_f16.as_ptr(),
            k_norm_w_f32.as_ptr() as *const f32,
            comp_val_w_f32.as_ptr() as *const f32,
            comp_gate_w_f32.as_ptr() as *const f32,
            kv_positions_dev.as_ptr() as *const i32,
            mrope_pos_dev.as_ptr() as *const i32,
            sections[0],
            sections[1],
            sections[2],
            iq_rot_f32.as_mut_ptr() as *mut f32,
            lid_cache_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            dim_i,
            rope_i,
            rms_eps,
            rope_theta,
            cap_i,
            stream.raw(),
        )
    })
}

/// IndexPool step 2 with interleaved M-RoPE: build pooled keys for pools
/// `[pool_start, pool_end)`.
///
/// `pool_mrope_pos_dev` is indexed by global pool index `g` (`[g*3 + {0,1,2}]`).
#[allow(clippy::too_many_arguments)]
pub fn hy41_indexer_build_pools_mrope(
    lid_cache_f16: &DeviceBuf,
    comp_ape_f32: &DeviceBuf,
    comp_norm_w_f32: &DeviceBuf,
    pool_mrope_pos_dev: &DeviceBuf,
    sections: [i32; 3],
    pool_k_cache_f16: &mut DeviceBuf,
    pool_start: usize,
    pool_end: usize,
    kpool: usize,
    n_idx_dim: usize,
    qk_rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let start_i = as_i32(pool_start, "pool_start")?;
    let end_i = as_i32(pool_end, "pool_end")?;
    let kpool_i = as_i32(kpool, "kpool")?;
    let dim_i = as_i32(n_idx_dim, "n_idx_dim")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    check(unsafe {
        raw::baku2_hy41_indexer_build_pools_mrope(
            lid_cache_f16.as_ptr(),
            comp_ape_f32.as_ptr() as *const f32,
            comp_norm_w_f32.as_ptr() as *const f32,
            pool_mrope_pos_dev.as_ptr() as *const i32,
            sections[0],
            sections[1],
            sections[2],
            pool_k_cache_f16.as_mut_ptr(),
            start_i,
            end_i,
            kpool_i,
            dim_i,
            rope_i,
            rms_eps,
            rope_theta,
            stream.raw(),
        )
    })
}

/// Row-major FP16 GEMM: `C[m, n] = (add_residual ? C : 0) + A[m, k] @ B[n, k]^T + bias`.
#[allow(clippy::too_many_arguments)]
pub fn vision_gemm_f16(
    a_f16: &DeviceBuf,
    b_f16: &DeviceBuf,
    bias_f32: Option<&DeviceBuf>,
    c_f16: &mut DeviceBuf,
    m: usize,
    n: usize,
    k: usize,
    add_residual: bool,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let n_i = as_i32(n, "n")?;
    let k_i = as_i32(k, "k")?;
    let bias_ptr = bias_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_vision_gemm_f16(
            a_f16.as_ptr(),
            b_f16.as_ptr(),
            bias_ptr,
            c_f16.as_mut_ptr(),
            m_i,
            n_i,
            k_i,
            if add_residual { 1 } else { 0 },
            stream.raw(),
        )
    })
}

/// In-place FP16 elementwise add: `dst += src`.
pub fn vision_add_f16(
    dst_f16: &mut DeviceBuf,
    src_f16: &DeviceBuf,
    n_elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n = as_i64(n_elems, "n_elems")?;
    check(unsafe {
        raw::baku2_vision_add_f16(
            dst_f16.as_mut_ptr(),
            src_f16.as_ptr(),
            n,
            stream.raw(),
        )
    })
}

/// Row-wise FP16 LayerNorm with FP32 weight/bias.
#[allow(clippy::too_many_arguments)]
pub fn vision_layernorm_f16(
    x_f16: &DeviceBuf,
    w_f32: &DeviceBuf,
    b_f32: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    n_rows: usize,
    dim: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let rows_i = as_i32(n_rows, "n_rows")?;
    let dim_i = as_i32(dim, "dim")?;
    check(unsafe {
        raw::baku2_vision_layernorm_f16(
            x_f16.as_ptr(),
            w_f32.as_ptr() as *const f32,
            b_f32.as_ptr() as *const f32,
            out_f16.as_mut_ptr(),
            rows_i,
            dim_i,
            eps,
            stream.raw(),
        )
    })
}

/// Row-wise FP16 RMSNorm with FP32 weight.
#[allow(clippy::too_many_arguments)]
pub fn vision_rmsnorm_f16(
    x_f16: &DeviceBuf,
    w_f32: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    n_rows: usize,
    dim: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let rows_i = as_i32(n_rows, "n_rows")?;
    let dim_i = as_i32(dim, "dim")?;
    check(unsafe {
        raw::baku2_vision_rmsnorm_f16(
            x_f16.as_ptr(),
            w_f32.as_ptr() as *const f32,
            out_f16.as_mut_ptr(),
            rows_i,
            dim_i,
            eps,
            stream.raw(),
        )
    })
}

/// In-place FP16 GELU (`exact_erf = false` -> tanh approximation).
pub fn vision_gelu_f16(
    x_f16: &mut DeviceBuf,
    n_elems: usize,
    exact_erf: bool,
    stream: &CudaStream,
) -> Result<()> {
    let n = as_i64(n_elems, "n_elems")?;
    check(unsafe {
        raw::baku2_vision_gelu_f16(
            x_f16.as_mut_ptr(),
            n,
            if exact_erf { 1 } else { 0 },
            stream.raw(),
        )
    })
}

/// Bidirectional multi-head attention over `[n_tokens, n_head * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn vision_attn_f16(
    q_f16: &DeviceBuf,
    k_f16: &DeviceBuf,
    v_f16: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    head_dim: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let head_dim_i = as_i32(head_dim, "head_dim")?;
    check(unsafe {
        raw::baku2_vision_attn_f16(
            q_f16.as_ptr(),
            k_f16.as_ptr(),
            v_f16.as_ptr(),
            out_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            head_dim_i,
            scale,
            stream.raw(),
        )
    })
}

/// 2x2 spatial merge: `[ph*pw, dim]` -> `[oh*ow, dim*4]`.
pub fn vision_spatial_merge_2x2_f16(
    in_f16: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    ph: usize,
    pw: usize,
    dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ph_i = as_i32(ph, "ph")?;
    let pw_i = as_i32(pw, "pw")?;
    let dim_i = as_i32(dim, "dim")?;
    check(unsafe {
        raw::baku2_vision_spatial_merge_2x2_f16(
            in_f16.as_ptr(),
            out_f16.as_mut_ptr(),
            ph_i,
            pw_i,
            dim_i,
            stream.raw(),
        )
    })
}

/// Append a per-row `newline` token: `[oh, ow, out_dim]` -> `[oh, ow + 1, out_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn vision_append_newline_f16(
    in_f16: &DeviceBuf,
    newline_f32: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    oh: usize,
    ow: usize,
    out_dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let oh_i = as_i32(oh, "oh")?;
    let ow_i = as_i32(ow, "ow")?;
    let out_dim_i = as_i32(out_dim, "out_dim")?;
    check(unsafe {
        raw::baku2_vision_append_newline_f16(
            in_f16.as_ptr(),
            newline_f32.as_ptr() as *const f32,
            out_f16.as_mut_ptr(),
            oh_i,
            ow_i,
            out_dim_i,
            stream.raw(),
        )
    })
}

/// In-place 2D NORM RoPE on `[n_tokens, n_head, head_dim]` FP16.
#[allow(clippy::too_many_arguments)]
pub fn vision_rope_2d_f16(
    qk_f16: &mut DeviceBuf,
    pos_w: &DeviceBuf,
    pos_h: &DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    head_dim: usize,
    theta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let head_dim_i = as_i32(head_dim, "head_dim")?;
    check(unsafe {
        raw::baku2_vision_rope_2d_f16(
            qk_f16.as_mut_ptr(),
            pos_w.as_ptr() as *const i32,
            pos_h.as_ptr() as *const i32,
            n_tokens_i,
            n_head_i,
            head_dim_i,
            theta,
            stream.raw(),
        )
    })
}

/// Row gather: `dst_f16[r, :] = src_f16[idx[r], :]`.
pub fn vision_gather_rows_f16(
    src_f16: &DeviceBuf,
    idx: &DeviceBuf,
    dst_f16: &mut DeviceBuf,
    n_rows: usize,
    dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_rows_i = as_i32(n_rows, "n_rows")?;
    let dim_i = as_i32(dim, "dim")?;
    check(unsafe {
        raw::baku2_vision_gather_rows_f16(
            src_f16.as_ptr(),
            idx.as_ptr() as *const i32,
            dst_f16.as_mut_ptr(),
            n_rows_i,
            dim_i,
            stream.raw(),
        )
    })
}

/// Dequantize GGML `Q8_0` (`34 B / 32` elems) to contiguous IEEE FP16.
pub fn vision_dequant_q8_0_to_f16(
    src_q8_0: &DeviceBuf,
    dst_f16: &mut DeviceBuf,
    n_elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    check(unsafe {
        raw::baku2_vision_dequant_q8_0_to_f16(
            src_q8_0.as_ptr(),
            dst_f16.as_mut_ptr(),
            n_elems as i64,
            stream.raw(),
        )
    })
}

/// IndexPool step 3: lightning indexer scoring + pool selection.
///
/// Row/offset parameters allow chunking a prefill batch against a reusable
/// scratch buffer when `max_ctx / kpool` is large.
#[allow(clippy::too_many_arguments)]
pub fn hy41_indexer_select_pools(
    iq_rot_f32: &DeviceBuf,
    iq_row_offset: usize,
    pool_k_cache_f16: &DeviceBuf,
    weights_f32: &DeviceBuf,
    weights_row_offset: usize,
    positions_dev: &DeviceBuf,
    positions_offset: usize,
    selected_pools_dev: &mut DeviceBuf,
    selected_row_offset: usize,
    scratch_scores_f32: &mut DeviceBuf,
    n_tokens: usize,
    n_idx_head: usize,
    n_idx_dim: usize,
    kpool: usize,
    n_complete_pools: usize,
    n_sel_pools: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let head_i = as_i32(n_idx_head, "n_idx_head")?;
    let dim_i = as_i32(n_idx_dim, "n_idx_dim")?;
    let kpool_i = as_i32(kpool, "kpool")?;
    let npools_i = as_i32(n_complete_pools, "n_complete_pools")?;
    let nsel_i = as_i32(n_sel_pools, "n_sel_pools")?;
    let iq_ptr = unsafe {
        (iq_rot_f32.as_ptr() as *const f32).add(
            iq_row_offset
                .checked_mul(n_idx_head)
                .and_then(|v| v.checked_mul(n_idx_dim))
                .ok_or_else(|| anyhow::anyhow!("iq_rot offset overflow"))?,
        )
    };
    let w_ptr = unsafe {
        (weights_f32.as_ptr() as *const f32).add(
            weights_row_offset
                .checked_mul(n_idx_head)
                .ok_or_else(|| anyhow::anyhow!("weights offset overflow"))?,
        )
    };
    let pos_ptr = unsafe { (positions_dev.as_ptr() as *const i32).add(positions_offset) };
    let sel_ptr = unsafe {
        (selected_pools_dev.as_ptr() as *mut i32).add(
            selected_row_offset
                .checked_mul(n_sel_pools)
                .ok_or_else(|| anyhow::anyhow!("selected_pools offset overflow"))?,
        )
    };
    check(unsafe {
        raw::baku2_hy41_indexer_select_pools(
            iq_ptr,
            pool_k_cache_f16.as_ptr(),
            w_ptr,
            pos_ptr,
            sel_ptr,
            scratch_scores_f32.as_mut_ptr() as *mut f32,
            n_tokens_i,
            head_i,
            dim_i,
            kpool_i,
            npools_i,
            nsel_i,
            stream.raw(),
        )
    })
}

/// Sigmoid router with optional selection bias + top-k + norm + scale.
#[allow(clippy::too_many_arguments)]
pub fn hy41_moe_router(
    cur_f16: &DeviceBuf,
    gate_inp_f32: &DeviceBuf,
    exp_probs_b_f32: Option<&DeviceBuf>,
    out_ids_dev: &mut DeviceBuf,
    out_weights_dev: &mut DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    n_expert: usize,
    top_k: usize,
    weights_norm: bool,
    weights_scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let n_expert_i = as_i32(n_expert, "n_expert")?;
    let top_k_i = as_i32(top_k, "top_k")?;
    let bias_ptr = exp_probs_b_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_hy41_moe_router(
            cur_f16.as_ptr(),
            gate_inp_f32.as_ptr() as *const f32,
            bias_ptr,
            out_ids_dev.as_mut_ptr() as *mut i32,
            out_weights_dev.as_mut_ptr() as *mut f32,
            n_tokens_i,
            n_embd_i,
            n_expert_i,
            top_k_i,
            if weights_norm { 1 } else { 0 },
            weights_scale,
            stream.raw(),
        )
    })
}

/// GPU-resident routed MoE experts forward with exact ggml_swiglu_clamp.
#[allow(clippy::too_many_arguments)]
pub fn hy41_moe_experts_gpu(
    routed_in_f16: &DeviceBuf,
    expert_ids_dev: &DeviceBuf,
    expert_weights_dev: &DeviceBuf,
    gate_exps: &DeviceBuf,
    gate_dtype: GgmlType,
    up_exps: &DeviceBuf,
    up_dtype: GgmlType,
    down_exps: &DeviceBuf,
    down_dtype: GgmlType,
    out_f16: &mut DeviceBuf,
    scratch_f32: &mut DeviceBuf,
    n_tokens: usize,
    top_k: usize,
    n_expert: usize,
    n_latent: usize,
    n_ff_exp: usize,
    swiglu_limit: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let top_k_i = as_i32(top_k, "top_k")?;
    let n_expert_i = as_i32(n_expert, "n_expert")?;
    let n_latent_i = as_i32(n_latent, "n_latent")?;
    let n_ff_i = as_i32(n_ff_exp, "n_ff_exp")?;
    check(unsafe {
        raw::baku2_hy41_moe_experts_gpu(
            routed_in_f16.as_ptr(),
            expert_ids_dev.as_ptr() as *const i32,
            expert_weights_dev.as_ptr() as *const f32,
            gate_exps.as_ptr(),
            gate_dtype as i32,
            up_exps.as_ptr(),
            up_dtype as i32,
            down_exps.as_ptr(),
            down_dtype as i32,
            out_f16.as_mut_ptr(),
            scratch_f32.as_mut_ptr() as *mut f32,
            n_tokens_i,
            top_k_i,
            n_expert_i,
            n_latent_i,
            n_ff_i,
            swiglu_limit,
            stream.raw(),
        )
    })
}

/// GPU Hot-Expert Cache routed MoE forward: identical to
/// [`hy41_moe_experts_gpu`] except entries with `slot_ids_dev[t, k] < 0` are
/// skipped so GPU computes only cached hot experts while CPU computes cold
/// experts concurrently.
#[allow(clippy::too_many_arguments)]
pub fn hy41_moe_experts_gpu_cached(
    routed_in_f16: &DeviceBuf,
    slot_ids_dev: &DeviceBuf,
    expert_weights_dev: &DeviceBuf,
    gate_cache: &DeviceBuf,
    gate_dtype: GgmlType,
    up_cache: &DeviceBuf,
    up_dtype: GgmlType,
    down_cache: &DeviceBuf,
    down_dtype: GgmlType,
    out_f16: &mut DeviceBuf,
    scratch_f32: &mut DeviceBuf,
    n_tokens: usize,
    top_k: usize,
    n_cache_slots: usize,
    n_latent: usize,
    n_ff_exp: usize,
    swiglu_limit: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let top_k_i = as_i32(top_k, "top_k")?;
    let n_slots_i = as_i32(n_cache_slots, "n_cache_slots")?;
    let n_latent_i = as_i32(n_latent, "n_latent")?;
    let n_ff_i = as_i32(n_ff_exp, "n_ff_exp")?;
    check(unsafe {
        raw::baku2_hy41_moe_experts_gpu_cached(
            routed_in_f16.as_ptr(),
            slot_ids_dev.as_ptr() as *const i32,
            expert_weights_dev.as_ptr() as *const f32,
            gate_cache.as_ptr(),
            gate_dtype as i32,
            up_cache.as_ptr(),
            up_dtype as i32,
            down_cache.as_ptr(),
            down_dtype as i32,
            out_f16.as_mut_ptr(),
            scratch_f32.as_mut_ptr() as *mut f32,
            n_tokens_i,
            top_k_i,
            n_slots_i,
            n_latent_i,
            n_ff_i,
            swiglu_limit,
            stream.raw(),
        )
    })
}

/// Embedding lookup from target `tok_embd` (Q8_0/F16/BF16/F32) -> FP16
/// `[n_tokens, n_embd]`.
pub fn hy41_embd_lookup_f16(
    embd_weight: &DeviceBuf,
    embd_dtype: GgmlType,
    token_ids_dev: &DeviceBuf,
    out_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_embd: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    check(unsafe {
        raw::baku2_hy41_embd_lookup_f16(
            embd_weight.as_ptr(),
            embd_dtype as i32,
            token_ids_dev.as_ptr() as *const i32,
            out_f16.as_mut_ptr(),
            n_tokens_i,
            n_embd_i,
            stream.raw(),
        )
    })
}

/// BF16 linear -> FP16 output: `y_f16[m, n_out] = x_f16[m, k_in] @ W_bf16[n_out, k_in]^T`.
pub fn hy41_bf16_linear_f16(
    weight_bf16: &DeviceBuf,
    x_f16: &DeviceBuf,
    y_f16: &mut DeviceBuf,
    m: usize,
    n_out: usize,
    k_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let m_i = as_i32(m, "m")?;
    let n_out_i = as_i32(n_out, "n_out")?;
    let k_in_i = as_i32(k_in, "k_in")?;
    check(unsafe {
        raw::baku2_hy41_bf16_linear_f16(
            weight_bf16.as_ptr(),
            x_f16.as_ptr(),
            y_f16.as_mut_ptr(),
            m_i,
            n_out_i,
            k_in_i,
            stream.raw(),
        )
    })
}

fn dev_ptr_at(buf: &DeviceBuf, byte_offset: usize, what: &str) -> Result<*mut c_void> {
    if byte_offset >= buf.bytes() && !(byte_offset == 0 && buf.bytes() == 0) {
        bail!(
            "{what}: byte offset {byte_offset} out of bounds for {} bytes",
            buf.bytes()
        );
    }
    Ok(if byte_offset == 0 {
        buf.as_ptr()
    } else {
        buf.ptr_at(byte_offset)
    })
}

fn dev_const_ptr_at(buf: &DeviceBuf, byte_offset: usize, what: &str) -> Result<*const c_void> {
    Ok(dev_ptr_at(buf, byte_offset, what)? as *const c_void)
}

/// DFly2.1 MTP fusion step 1: concat RMSNorm(a) and RMSNorm(b) into
/// `out_concat_f16 [2 * n_embd]`.
#[allow(clippy::too_many_arguments)]
pub fn dfly_concat_rmsnorm_f16(
    a_f16: &DeviceBuf,
    a_byte_offset: usize,
    a_norm_w_f32: &DeviceBuf,
    b_f16: &DeviceBuf,
    b_byte_offset: usize,
    b_norm_w_f32: &DeviceBuf,
    out_concat_f16: &mut DeviceBuf,
    n_embd: usize,
    rms_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let a_ptr = dev_const_ptr_at(a_f16, a_byte_offset, "concat_rmsnorm a")?;
    let b_ptr = dev_const_ptr_at(b_f16, b_byte_offset, "concat_rmsnorm b")?;
    check(unsafe {
        raw::baku2_dfly_concat_rmsnorm_f16(
            a_ptr,
            a_norm_w_f32.as_ptr() as *const f32,
            b_ptr,
            b_norm_w_f32.as_ptr() as *const f32,
            out_concat_f16.as_mut_ptr(),
            n_embd_i,
            rms_eps,
            stream.raw(),
        )
    })
}

/// DFly2.1 MTP fusion step 2: build the draft block from seed/mask embeddings,
/// fused state, and gates.
#[allow(clippy::too_many_arguments)]
pub fn dfly_build_fused_block_f16(
    seed_emb_f16: &DeviceBuf,
    mask_emb_f16: &DeviceBuf,
    fused_f16: &DeviceBuf,
    gate_f32: &DeviceBuf,
    gate1_f32: Option<&DeviceBuf>,
    gate2_f32: Option<&DeviceBuf>,
    out_block_f16: &mut DeviceBuf,
    q_rows: usize,
    n_embd: usize,
    stream: &CudaStream,
) -> Result<()> {
    let q_rows_i = as_i32(q_rows, "q_rows")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let g1 = gate1_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    let g2 = gate2_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_dfly_build_fused_block_f16(
            seed_emb_f16.as_ptr(),
            mask_emb_f16.as_ptr(),
            fused_f16.as_ptr(),
            gate_f32.as_ptr() as *const f32,
            g1,
            g2,
            out_block_f16.as_mut_ptr(),
            q_rows_i,
            n_embd_i,
            stream.raw(),
        )
    })
}

/// DFly2.1 causal absorbed MLA attention reusing target KV cache without
/// mutating it.
#[allow(clippy::too_many_arguments)]
pub fn dfly_mla_attn_reuse_f16(
    q_full_f16: &DeviceBuf,
    target_kv_cache_f16: &DeviceBuf,
    draft_kv_block_f16: &DeviceBuf,
    attn_sinks_f32: Option<&DeviceBuf>,
    selected_pools_dev: Option<&DeviceBuf>,
    out_latent_f16: &mut DeviceBuf,
    q_rows: usize,
    anchor_pos: usize,
    n_head: usize,
    kv_lora_rank: usize,
    qk_rope_dim: usize,
    attn_scale: f32,
    target_cap: usize,
    kpool: usize,
    n_sel_pools: usize,
    stream: &CudaStream,
) -> Result<()> {
    let q_rows_i = as_i32(q_rows, "q_rows")?;
    let anchor_i = as_i32(anchor_pos, "anchor_pos")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    let rope_i = as_i32(qk_rope_dim, "qk_rope_dim")?;
    let cap_i = as_i32(target_cap, "target_cap")?;
    let kpool_i = as_i32(kpool, "kpool")?;
    let nsel_i = as_i32(n_sel_pools, "n_sel_pools")?;
    let sinks_ptr = attn_sinks_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    let sel_ptr = selected_pools_dev
        .map(|b| b.as_ptr() as *const i32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_dfly_mla_attn_reuse_f16(
            q_full_f16.as_ptr(),
            target_kv_cache_f16.as_ptr(),
            draft_kv_block_f16.as_ptr(),
            sinks_ptr,
            sel_ptr,
            out_latent_f16.as_mut_ptr(),
            q_rows_i,
            anchor_i,
            n_head_i,
            kv_i,
            rope_i,
            attn_scale,
            cap_i,
            kpool_i,
            nsel_i,
            stream.raw(),
        )
    })
}

/// DFly2.1 direct KV RMSNorm + NeoX RoPE write into draft KV rows.
#[allow(clippy::too_many_arguments)]
pub fn dfly_kv_norm_rope_direct_f16(
    kv_cmpr_pe_f16: &DeviceBuf,
    kv_norm_w_f32: &DeviceBuf,
    positions_dev: &DeviceBuf,
    draft_kv_f16: &mut DeviceBuf,
    n_tokens: usize,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    let rope_i = as_i32(qk_rope_head_dim, "qk_rope_head_dim")?;
    check(unsafe {
        raw::baku2_dfly_kv_norm_rope_direct_f16(
            kv_cmpr_pe_f16.as_ptr(),
            kv_norm_w_f32.as_ptr() as *const f32,
            positions_dev.as_ptr() as *const i32,
            draft_kv_f16.as_mut_ptr(),
            n_tokens_i,
            kv_i,
            rope_i,
            rms_eps,
            rope_theta,
            stream.raw(),
        )
    })
}

/// DFly2.1 CUDA-Graph-safe MLA attention reusing target KV cache.
#[allow(clippy::too_many_arguments)]
pub fn dfly_mla_attn_reuse_f16_v2(
    q_full_f16: &DeviceBuf,
    target_kv_cache_f16: &DeviceBuf,
    draft_kv_f16: &DeviceBuf,
    attn_sinks_f32: Option<&DeviceBuf>,
    selected_pools_dev: Option<&DeviceBuf>,
    positions_dev: &DeviceBuf,
    out_latent_f16: &mut DeviceBuf,
    n_tokens: usize,
    n_head: usize,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    attn_scale: f32,
    cache_cap: usize,
    kpool: usize,
    n_sel_pools: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_head_i = as_i32(n_head, "n_head")?;
    let kv_i = as_i32(kv_lora_rank, "kv_lora_rank")?;
    let rope_i = as_i32(qk_rope_head_dim, "qk_rope_head_dim")?;
    let cap_i = as_i32(cache_cap, "cache_cap")?;
    let kpool_i = as_i32(kpool, "kpool")?;
    let nsel_i = as_i32(n_sel_pools, "n_sel_pools")?;
    let sinks_ptr = attn_sinks_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    let sel_ptr = selected_pools_dev
        .map(|b| b.as_ptr() as *const i32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_dfly_mla_attn_reuse_f16_v2(
            q_full_f16.as_ptr(),
            target_kv_cache_f16.as_ptr(),
            draft_kv_f16.as_ptr(),
            sinks_ptr,
            sel_ptr,
            positions_dev.as_ptr() as *const i32,
            out_latent_f16.as_mut_ptr(),
            n_tokens_i,
            n_head_i,
            kv_i,
            rope_i,
            attn_scale,
            cap_i,
            kpool_i,
            nsel_i,
            stream.raw(),
        )
    })
}

/// DFly2.1 residual add in-place with optional post-RMSNorm.
pub fn dfly_residual_post_norm_f16(
    x_f16: &mut DeviceBuf,
    branch_f16: &DeviceBuf,
    post_norm_w_f32: Option<&DeviceBuf>,
    n_tokens: usize,
    n_embd: usize,
    rms_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_tokens_i = as_i32(n_tokens, "n_tokens")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let post_ptr = post_norm_w_f32
        .map(|b| b.as_ptr() as *const f32)
        .unwrap_or(null());
    check(unsafe {
        raw::baku2_dfly_residual_post_norm_f16(
            x_f16.as_mut_ptr(),
            branch_f16.as_ptr(),
            post_ptr,
            n_tokens_i,
            n_embd_i,
            rms_eps,
            stream.raw(),
        )
    })
}

/// DFly2.1 logit correction add + confidence head probability.
#[allow(clippy::too_many_arguments)]
pub fn dfly_logit_add_and_conf(
    logits_f32: &mut DeviceBuf,
    logits_byte_offset: usize,
    out_proj_bf16: &DeviceBuf,
    low_f32: &DeviceBuf,
    slot_scale: f32,
    slot_h_f16: &DeviceBuf,
    slot_h_byte_offset: usize,
    conf_w_f32: &DeviceBuf,
    conf_bias: f32,
    out_conf_prob_dev: &mut DeviceBuf,
    n_vocab: usize,
    n_embd: usize,
    rank: usize,
    conf_with_lc: bool,
    stream: &CudaStream,
) -> Result<()> {
    let n_vocab_i = as_i32(n_vocab, "n_vocab")?;
    let n_embd_i = as_i32(n_embd, "n_embd")?;
    let rank_i = as_i32(rank, "rank")?;
    let slot_h_ptr = dev_const_ptr_at(slot_h_f16, slot_h_byte_offset, "slot_h")?;
    let logits_ptr = dev_ptr_at(logits_f32, logits_byte_offset, "logits")? as *mut f32;
    check(unsafe {
        raw::baku2_dfly_logit_add_and_conf(
            logits_ptr,
            out_proj_bf16.as_ptr(),
            low_f32.as_ptr() as *const f32,
            slot_scale,
            slot_h_ptr,
            conf_w_f32.as_ptr() as *const f32,
            conf_bias,
            out_conf_prob_dev.as_mut_ptr() as *mut f32,
            n_vocab_i,
            n_embd_i,
            rank_i,
            if conf_with_lc { 1 } else { 0 },
            stream.raw(),
        )
    })
}

/// Argmax over one row (`byte_offset` into `logits`) of a row-major FP32
/// logits buffer, writing the winning token id (i32) into `out_token_dev`.
pub fn argmax_f32_at(
    logits: &DeviceBuf,
    byte_offset: usize,
    n_vocab: usize,
    out_token_dev: &mut DeviceBuf,
    stream: &CudaStream,
) -> Result<()> {
    let n_vocab_i = as_i32(n_vocab, "n_vocab")?;
    let ptr = dev_const_ptr_at(logits, byte_offset, "argmax logits")? as *const f32;
    check(unsafe {
        raw::baku2_argmax_f32(
            ptr,
            n_vocab_i,
            out_token_dev.as_mut_ptr() as *mut i32,
            stream.raw(),
        )
    })
}
