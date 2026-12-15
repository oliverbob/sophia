//! Build `engine-kernels` (CUDA/C++) via CMake and link it statically,
//! including a static CUDA runtime so the engine binary needs no
//! `LD_LIBRARY_PATH` for cudart.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../engine-kernels/src");
    println!("cargo:rerun-if-changed=../engine-kernels/include");
    println!("cargo:rerun-if-changed=../engine-kernels/CMakeLists.txt");

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let kernels = manifest.join("..").join("engine-kernels");
    let target_dir = std::env::var("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest.join("..").join("target"));
    let build = target_dir.join("engine-kernels-cmake");

    let configure = Command::new("cmake")
        .arg("-S")
        .arg(&kernels)
        .arg("-B")
        .arg(&build)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .status()
        .expect("cmake configure: is cmake on PATH?");
    assert!(configure.success(), "cmake configure failed");

    let compile = Command::new("cmake")
        .args(["--build"])
        .arg(&build)
        .args(["-j"])
        .status()
        .expect("cmake build");
    assert!(compile.success(), "cmake build failed");

    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-lib=static=engine_kernels");

    // Static CUDA runtime. Toolkits ship `libcudart_static.a`; rustc's
    // `static=cudart` wants `libcudart.a`, so expose a link-name symlink
    // next to our own archive (build dir is ours to manage).
    let cuda_lib = cuda_static_lib_dir().expect("CUDA toolkit lib dir (set CUDA_PATH)");
    let alias = build.join("libcudart.a");
    if !alias.exists() {
        std::fs::remove_file(&alias).ok();
        std::os::unix::fs::symlink(cuda_lib.join("libcudart_static.a"), &alias)
            .or_else(|_| std::fs::copy(cuda_lib.join("libcudart_static.a"), &alias).map(|_| ()))
            .expect("symlink/copy libcudart_static.a");
    }
    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-lib=static=cudart");
    // cudart_static dependencies.
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=pthread");
    println!("cargo:rustc-link-lib=dylib=m");
    // CUDA device-stub host code is C++; needs the C++ runtime.
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

/// Locate the directory holding `libcudart_static.a`.
fn cuda_static_lib_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for var in ["CUDA_PATH", "CUDA_TOOLKIT_ROOT", "CUDA_TOOLKIT_ROOT_DIR"] {
        if let Ok(v) = std::env::var(var) {
            candidates.push(PathBuf::from(v));
        }
    }
    if let Some(nvcc) = which("nvcc") {
        if let Some(root) = nvcc.parent().and_then(|p| p.parent()) {
            candidates.push(root.to_path_buf());
        }
    }
    candidates.push(PathBuf::from("/usr/local/cuda"));

    for root in candidates {
        let mut dirs = vec![root.join("lib64"), root.join("lib")];
        if let Ok(entries) = std::fs::read_dir(root.join("targets")) {
            for e in entries.flatten() {
                dirs.push(e.path().join("lib"));
            }
        }
        for dir in dirs {
            if dir.join("libcudart_static.a").exists() {
                return Some(dir);
            }
        }
    }
    None
}

fn which(bin: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(bin))
        .find(|p| p.is_file())
}