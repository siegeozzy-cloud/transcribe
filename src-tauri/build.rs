fn main() {
    // macOS: whisper.cpp's Metal code uses `@available(...)` checks, which call
    // `__isPlatformVersionAtLeast` from clang's runtime library (libclang_rt.osx.a). Rust links
    // with -nodefaultlibs, so that library is missing on some Xcode versions (e.g. GitHub's
    // runners) and linking fails with "Undefined symbols: ___isPlatformVersionAtLeast".
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        link_clang_runtime();
    }
    tauri_build::build()
}

fn link_clang_runtime() {
    let out = std::process::Command::new("clang")
        .arg("--print-resource-dir")
        .output();
    let Ok(out) = out else { return };
    let dir = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib/darwin");
    if dir.join("libclang_rt.osx.a").exists() {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    } else {
        println!("cargo:warning=libclang_rt.osx.a not found in {}", dir.display());
    }
}
