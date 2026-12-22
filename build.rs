use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    if env::var("BAKU2_NO_CUDA").map(|v| v == "1").unwrap_or(false) {
        return None;
    }
    if let Ok(explicit) = env::var("NVCC") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let p = PathBuf::from(cuda_path).join("bin").join("nvcc");
        if p.exists() {
            return Some(p);
        }
    }
    let default_path = Path::new("/usr/local/cuda/bin/nvcc");
    if default_path.exists() {
        return Some(default_path.to_path_buf());
    }
    if let Ok(output) = Command::new("nvcc").arg("--version").output() {
        if output.status.success() {
            return Some(PathBuf::from("nvcc"));
        }
    }
    None
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_cuda)");

    let kernel_files = [
        "kernels/baku2_cuda.h",
        "kernels/dflash2_cuda.h",
        "kernels/ggml_quants.cuh",
        "kernels/runtime.cu",
        "kernels/quant_gemm.cu",
        "kernels/quant_repack.cu",
        "kernels/ops.cu",
        "kernels/attention.cu",
        "kernels/dflash2.cu",
    ];
    for f in kernel_files {
        println!("cargo:rerun-if-changed={f}");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let Some(nvcc) = find_nvcc() else {
        // No CUDA compiler (e.g., macOS development host): skip CUDA compilation.
        return;
    };

    let cu_sources = ["runtime", "quant_gemm", "quant_repack", "ops", "attention", "dflash2"];
    let mut objects = Vec::new();

    for name in cu_sources {
        let src = format!("kernels/{name}.cu");
        let obj = out_dir.join(format!("{name}.o"));
        let status = Command::new(&nvcc)
            .arg("-arch=sm_86")
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("--extra-device-vectorization")
            .arg("-std=c++17")
            .arg("-Xcompiler")
            .arg("-fPIC")
            .arg("-Ikernels")
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke nvcc for {src}: {e}"));
        if !status.success() {
            panic!("nvcc failed to compile {src}");
        }
        objects.push(obj);
    }

    let archive = out_dir.join("libbaku2_cuda.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive);
    for obj in &objects {
        ar.arg(obj);
    }
    let status = ar
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke ar: {e}"));
    if !status.success() {
        panic!("ar failed to create {}", archive.display());
    }

    println!("cargo:rustc-cfg=has_cuda");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=baku2_cuda");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
