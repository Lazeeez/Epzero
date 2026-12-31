use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=EPZERO_LIB_DIR");
    if let Ok(dir) = env::var("EPZERO_LIB_DIR") {
        println!("cargo:rustc-link-search=native={dir}");
        #[cfg(target_os = "linux")]
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    println!("cargo:rustc-link-lib=dylib=epzero_c");
}
