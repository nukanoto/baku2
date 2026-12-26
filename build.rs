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

fn find_cxx(target_os: &str) -> String {
    if let Ok(explicit) = env::var("CXX") {
        if !explicit.trim().is_empty() {
            return explicit;
        }
    }
    if target_os == "macos" || target_os == "ios" {
        if Path::new("/usr/bin/clang++").exists() {
            return "/usr/bin/clang++".to_string();
        }
    }
    for candidate in ["c++", "g++", "clang++"] {
        if Command::new(candidate).arg("--version").output().is_ok() {
            return candidate.to_string();
        }
    }
    "c++".to_string()
}

fn build_cpu_moe(out_dir: &Path) {
    println!("cargo:rerun-if-env-changed=BAKU2_CPU_FLAGS");
    println!("cargo:rerun-if-env-changed=BAKU2_NO_NATIVE_CPU");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rustc-check-cfg=cfg(has_cpu_moe)");
    println!("cargo:rerun-if-changed=kernels/cpu_moe.h");
    println!("cargo:rerun-if-changed=kernels/cpu_moe.cpp");
    println!("cargo:rerun-if-changed=kernels/iq_tables.h");

    if !Path::new("kernels/cpu_moe.cpp").exists() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let mut extra_flags: Vec<String> = Vec::new();
    if let Ok(flags) = env::var("BAKU2_CPU_FLAGS") {
        for f in flags.split_whitespace() {
            extra_flags.push(f.to_string());
        }
    } else if target_os == "linux"
        && target_arch == "x86_64"
        && env::var("BAKU2_NO_NATIVE_CPU")
            .map(|v| v != "1")
            .unwrap_or(true)
    {
        extra_flags.push("-march=native".to_string());
        extra_flags.push("-funroll-loops".to_string());
    }

    let cxx = find_cxx(&target_os);
    let obj = out_dir.join("cpu_moe.o");
    let mut cmd = Command::new(&cxx);
    cmd.arg("-O3")
        .arg("-std=c++17")
        .arg("-fPIC")
        .arg("-pthread")
        .arg("-Ikernels");
    for f in &extra_flags {
        cmd.arg(f);
    }
    cmd.arg("-c").arg("kernels/cpu_moe.cpp").arg("-o").arg(&obj);
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {cxx} for kernels/cpu_moe.cpp: {e}"));
    if !status.success() {
        panic!("{cxx} failed to compile kernels/cpu_moe.cpp");
    }

    let archive = out_dir.join("libbaku2_cpu.a");
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&archive)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke ar: {e}"));
    if !status.success() {
        panic!("ar failed to create {}", archive.display());
    }

    println!("cargo:rustc-cfg=has_cpu_moe");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=baku2_cpu");
    if target_os == "macos" || target_os == "ios" {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_cuda)");

    let kernel_files = [
        "kernels/baku2_cuda.h",
        "kernels/dflash2_cuda.h",
        "kernels/hy41_cuda.h",
        "kernels/vision_cuda.h",
        "kernels/iq_tables.h",
        "kernels/ggml_quants.cuh",
        "kernels/runtime.cu",
        "kernels/quant_gemm.cu",
        "kernels/quant_repack.cu",
        "kernels/ops.cu",
        "kernels/attention.cu",
        "kernels/dflash2.cu",
        "kernels/hy41.cu",
        "kernels/vision.cu",
    ];
    for f in kernel_files {
        println!("cargo:rerun-if-changed={f}");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));

    // CPU AVX-512 MoE engine is compiled independently of CUDA availability
    // (BAKU2_NO_CUDA=1 must still build kernels/cpu_moe.cpp when present).
    build_cpu_moe(&out_dir);

    let Some(nvcc) = find_nvcc() else {
        // No CUDA compiler (e.g., macOS development host): skip CUDA compilation.
        return;
    };

    let cu_sources = [
        "runtime",
        "quant_gemm",
        "quant_repack",
        "ops",
        "attention",
        "dflash2",
        "hy41",
        "vision",
    ];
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
