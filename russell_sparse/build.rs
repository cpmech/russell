//! This build script compiles the C interfaces to the sparse solvers and emits
//! the corresponding link directives.
//!
//! The interface files are small C shims that wrap the external solver libraries
//! (UMFPACK and MUMPS) so that `russell_sparse` can call them through `extern "C"`.
//!
//! UMFPACK is optional and enabled with the `umfpack` feature. When it is
//! enabled, the build looks for a local installation first and only then for the
//! system one:
//!
//! * `$RUSSELL_LOCAL_PREFIX/include/umfpack` and `$RUSSELL_LOCAL_PREFIX/lib/umfpack`
//!   are used when `RUSSELL_LOCAL_PREFIX` is set and both directories exist;
//! * otherwise pkg-config (Unix) or `MSYS2_PREFIX` (Windows) is used, and a hard
//!   error is raised if the system library is missing too.
//!
//! A local installation therefore takes precedence over the system one. The two
//! sources exclude each other within a build: pkg-config is not consulted when
//! the local install was found, and the local prefix is not searched on the
//! system fallback path. They typically differ in version but share the
//! `libumfpack.so.6` soname, so a mix would not even be visible at run time.
//!
//! MUMPS is independent (`mumps` feature), always comes from
//! `RUSSELL_LOCAL_PREFIX`, and may be enabled with or without UMFPACK. Its
//! layout is fixed:
//!
//! ```text
//! $RUSSELL_LOCAL_PREFIX/include/umfpack     $RUSSELL_LOCAL_PREFIX/lib/umfpack
//! $RUSSELL_LOCAL_PREFIX/include/mumps       $RUSSELL_LOCAL_PREFIX/lib/mumps
//! ```
//!
//! Windows and Unix compile the *same* source list ([`shim_files`]); only the
//! include roots and the library names differ -- shared libraries on Unix, and
//! the statically linked `_cpmech` MUMPS on Windows.
//!
//! On Unix, the `mumps` feature also requires the thread-safe MUMPS: a two-line C
//! program that calls `mumps_is_thread_safe` is compiled, linked and run against
//! the same library the shims use. Any failure -- the write, the compile, the
//! link (a missing symbol is an `undefined reference`) or the run -- stops the
//! build with the message that names the fork and the script that installs it.
//! There is no fallback: `src/solver_mumps.rs` calls MUMPS directly on the
//! caller's thread, and the library is what serializes and dispatches the calls.
//! A successful probe completes silently; only a failure stops the build.

// Cargo forbids optional build-dependencies, so keep `pkg_config` referenced when
// `umfpack` is disabled or on Windows.
#[cfg(not(all(feature = "umfpack", not(target_os = "windows"))))]
use pkg_config as _;

#[cfg(any(feature = "umfpack", feature = "mumps"))]
use std::path::PathBuf;

/// The C shim files compiled for the enabled solvers.
///
/// UMFPACK joins with its feature (opt-in); MUMPS with its own. Keeping
/// this in one place is what stops the Windows and Unix builds from drifting
/// apart.
fn shim_files() -> Vec<&'static str> {
    #[cfg_attr(not(any(feature = "umfpack", feature = "mumps")), allow(unused_mut))]
    let mut files = Vec::new();
    #[cfg(feature = "umfpack")]
    files.extend(["c_code/interface_complex_umfpack.c", "c_code/interface_umfpack.c"]);
    #[cfg(feature = "mumps")]
    files.extend(["c_code/interface_complex_mumps.c", "c_code/interface_mumps.c"]);
    files
}

fn main() {
    // The prefix decides which installation is linked, so changing it must rebuild.
    println!("cargo:rerun-if-env-changed=RUSSELL_LOCAL_PREFIX");
    println!("cargo:rerun-if-env-changed=MSYS2_PREFIX");
    println!("cargo:rerun-if-env-changed=VCPKG_ROOT");
    println!("cargo:rerun-if-env-changed=VCPKG_INSTALLATION_ROOT");
    println!("cargo:rerun-if-env-changed=RUSSELL_VCPKG_TRIPLET");
    println!("cargo:rerun-if-env-changed=VCPKG_DEFAULT_TRIPLET");
    println!("cargo:rerun-if-changed=c_code/constants.h");
    for file in shim_files() {
        println!("cargo:rerun-if-changed={file}");
    }

    // Mirror the dense-crate notice: with neither external solver enabled the
    // pure-Rust iterative backend is the only solver, and that choice should be visible in the
    // build log.
    #[cfg(not(any(feature = "umfpack", feature = "mumps")))]
    println!("cargo:warning=russell_sparse: using the pure-Rust iterative sparse solver (no external library)");

    #[cfg(target_os = "windows")]
    windows::compile();

    #[cfg(not(target_os = "windows"))]
    unix::compile();
}

// ----------------------------------------------------------------------------
// Local installs: $RUSSELL_LOCAL_PREFIX/{include,lib}/<solver>
// ----------------------------------------------------------------------------

/// Reads `RUSSELL_LOCAL_PREFIX`, returning `None` when unset or empty.
///
/// For UMFPACK an unset prefix simply means "use the system library"; MUMPS
/// requires the variable (see [`local_prefix`]).
#[cfg(any(feature = "umfpack", feature = "mumps"))]
fn local_prefix_opt() -> Option<PathBuf> {
    let raw = std::env::var("RUSSELL_LOCAL_PREFIX").ok()?;
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() { None } else { Some(PathBuf::from(trimmed)) }
}

/// Reads `RUSSELL_LOCAL_PREFIX`, stopping the build when it is unset.
///
/// MUMPS is compiled locally only, so the variable is required with `mumps`.
#[cfg(feature = "mumps")]
fn local_prefix() -> PathBuf {
    match local_prefix_opt() {
        Some(prefix) => prefix,
        None => panic!(
            "russell_sparse: RUSSELL_LOCAL_PREFIX is not set, and MUMPS was requested. Export it as the \
             root of the local install, laid out as\n\
             \x20 $RUSSELL_LOCAL_PREFIX/include/mumps   $RUSSELL_LOCAL_PREFIX/lib/mumps"
        ),
    }
}

/// Resolves `$RUSSELL_LOCAL_PREFIX/{include,lib}/<solver>`, checking the header
/// the shim includes is there.
///
/// A wrong prefix fails here, naming the file it looked for, rather than later in
/// the C compiler or, worse, at link time against some other installation.
#[cfg(feature = "mumps")]
fn local_dirs(solver: &str, header: &str) -> (PathBuf, PathBuf) {
    let prefix = local_prefix();
    let include = prefix.join("include").join(solver);
    let lib = prefix.join("lib").join(solver);
    let header_path = include.join(header);
    if !header_path.is_file() {
        panic!(
            "russell_sparse: {header} not found at {}\n\
             The local install must be laid out as $RUSSELL_LOCAL_PREFIX/include/{solver} and \
             $RUSSELL_LOCAL_PREFIX/lib/{solver}; RUSSELL_LOCAL_PREFIX is currently {}.",
            header_path.display(),
            prefix.display()
        );
    }
    (include, lib)
}

/// Tries the local UMFPACK installation, returning `None` when it is not there.
///
/// The header is what selects the installation: a prefix that exists but does
/// not contain UMFPACK must fall through to the system library, not fail.
#[cfg(feature = "umfpack")]
fn try_local_dirs(solver: &str, header: &str) -> Option<(PathBuf, PathBuf)> {
    let prefix = local_prefix_opt()?;
    let include = prefix.join("include").join(solver);
    let lib = prefix.join("lib").join(solver);
    if include.join(header).is_file() && lib.is_dir() {
        Some((include, lib))
    } else {
        None
    }
}

/// Tries the vcpkg installation of UMFPACK, returning `None` when there is none.
///
/// vcpkg is the standard way for the MSVC toolchain to get UMFPACK. The root is
/// `VCPKG_ROOT`, or `VCPKG_INSTALLATION_ROOT` (which the GitHub Windows runners
/// export); the triplet comes from `RUSSELL_VCPKG_TRIPLET`, then
/// `VCPKG_DEFAULT_TRIPLET`, then the target architecture's dynamic triplet.
///
/// Only the dynamic triplet is accepted. Its `umfpack.lib` import library is all
/// the link needs; a static install renames the libraries (`umfpack_static.lib`)
/// and would also require the BLAS and its runtime to be linked by hand.
#[cfg(all(target_os = "windows", feature = "umfpack"))]
fn try_vcpkg_dirs(header: &str) -> Option<(PathBuf, PathBuf, String)> {
    let triplet = std::env::var("RUSSELL_VCPKG_TRIPLET")
        .or_else(|_| std::env::var("VCPKG_DEFAULT_TRIPLET"))
        .unwrap_or_else(|_| match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
            Ok("aarch64") => "arm64-windows".to_string(),
            Ok("x86") | Ok("i686") => "x86-windows".to_string(),
            _ => "x64-windows".to_string(),
        });
    // Every candidate is tried, not just the first that is set: a machine can
    // have VCPKG_ROOT pointing at the vcpkg bundled with Visual Studio while the
    // install lives in another clone, which is exactly what the GitHub Windows
    // runners do.
    for var in ["VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT"] {
        let Ok(root) = std::env::var(var) else {
            continue;
        };
        let installed = PathBuf::from(root).join("installed").join(&triplet);
        let include = installed.join("include").join("suitesparse");
        let lib = installed.join("lib");
        if include.join(header).is_file() && lib.join("umfpack.lib").is_file() {
            return Some((include, lib, triplet));
        }
    }
    None
}

/// Tells the crate which UMFPACK was linked, for `get_library_versions`.
#[cfg(feature = "umfpack")]
fn emit_umfpack_source(source: &str) {
    println!("cargo:rustc-env=RUSSELL_SPARSE_UMFPACK={source}");
}

// ----------------------------------------------------------------------------
// Windows (MSVC and MSYS2)
// ----------------------------------------------------------------------------

/// Windows, where two toolchains are supported and the UMFPACK sources differ
/// between them:
///
/// * a local install under `RUSSELL_LOCAL_PREFIX` (either toolchain);
/// * a vcpkg install (`VCPKG_ROOT` or `VCPKG_INSTALLATION_ROOT` plus a triplet),
///   which is how MSVC gets UMFPACK;
/// * MSYS2 (`MSYS2_PREFIX`), which is how the GNU toolchain does.
///
/// MUMPS is only available with the GNU toolchain: its Windows build is made of
/// MinGW objects and gfortran, which MSVC cannot link.
#[cfg(target_os = "windows")]
mod windows {
    use super::shim_files;
    #[cfg(feature = "umfpack")]
    use std::path::PathBuf;

    /// Compiles and links the shims.
    pub fn compile() {
        let files = shim_files();
        if files.is_empty() {
            return;
        }
        let mut build = cc::Build::new();
        for file in files {
            build.file(file);
        }

        // UMFPACK: the local install first, then vcpkg, then MSYS2.
        #[cfg(feature = "umfpack")]
        {
            let found = find_umfpack();
            build.include(&found.include);
            super::emit_link_search(&found.lib);
            super::emit_rpath(&found.lib);
            super::emit_umfpack_source(&found.label);
        }

        // MUMPS, compiled locally with the `_cpmech` suffix: headers and shared
        // libraries here, static ones at link time. The Windows build is MinGW
        // objects plus gfortran, so only the GNU toolchain can link it.
        #[cfg(feature = "mumps")]
        {
            assert!(
                super::target_env() != "msvc",
                "russell_sparse: MUMPS on Windows needs the GNU toolchain (MSYS2); build with \
                 `x86_64-pc-windows-gnu`, or disable the `mumps` feature"
            );
            let (include, lib) = super::local_dirs("mumps", "dmumps_c.h");
            build.include(&include);
            super::emit_link_search(&lib);
            super::emit_rpath(&lib);
        }

        build.compile("c_code");

        // UMFPACK comes after the shims that call it. The MSYS2 library is an
        // import archive, and GNU ld pulls an archive member only for a symbol
        // that is already undefined, so `-lumfpack` emitted before `-lc_code`
        // resolves nothing and every `umfpack_*` reference is reported missing.
        #[cfg(feature = "umfpack")]
        println!("cargo:rustc-link-lib=dylib=umfpack");

        // The same ordering applies to MUMPS, whose Windows libraries are static
        // archives: they have to follow the shims that call them.
        #[cfg(feature = "mumps")]
        {
            println!("cargo:rustc-link-lib=static=dmumps_cpmech");
            println!("cargo:rustc-link-lib=static=zmumps_cpmech");
            println!("cargo:rustc-link-lib=static=mumps_common_cpmech");
            println!("cargo:rustc-link-lib=static=mpiseq_cpmech");
            println!("cargo:rustc-link-lib=static=pord_cpmech");
            // MSYS2 ships an import library for METIS, not a static one.
            println!("cargo:rustc-link-lib=dylib=metis");
            // The Windows MUMPS libraries are static, so their BLAS calls (and
            // the Fortran runtime) have to be linked here; the Linux shared
            // objects carry them in DT_NEEDED instead.
            println!("cargo:rustc-link-lib=dylib=openblas");
            println!("cargo:rustc-link-lib=dylib=gfortran");
            println!("cargo:rustc-link-lib=dylib=gomp");
        }
    }

    /// Where the UMFPACK headers and import library were found.
    #[cfg(feature = "umfpack")]
    struct Umfpack {
        include: PathBuf,
        lib: PathBuf,
        label: String,
    }

    /// Selects the UMFPACK source: local prefix, then vcpkg, then MSYS2.
    #[cfg(feature = "umfpack")]
    fn find_umfpack() -> Umfpack {
        if let Some((include, lib)) = super::try_local_dirs("umfpack", "umfpack.h") {
            return Umfpack {
                include,
                lib: lib.clone(),
                label: format!("local ({})", lib.display()),
            };
        }
        if super::local_prefix_opt().is_some() {
            println!(
                "cargo:warning=russell_sparse: RUSSELL_LOCAL_PREFIX is set but does not contain \
                 UMFPACK; looking for a vcpkg or MSYS2 install"
            );
        }
        if let Some((include, lib, triplet)) = super::try_vcpkg_dirs("umfpack.h") {
            return Umfpack {
                include,
                lib,
                label: format!("vcpkg ({triplet})"),
            };
        }
        if super::target_env() == "msvc" {
            panic!(
                "russell_sparse: UMFPACK was not found for MSVC.\n\
                 Install it with vcpkg (`vcpkg install suitesparse-umfpack[core]:x64-windows`) and set \
                 VCPKG_ROOT (or VCPKG_INSTALLATION_ROOT), or set RUSSELL_LOCAL_PREFIX to an install laid \
                 out as $RUSSELL_LOCAL_PREFIX/include/umfpack and $RUSSELL_LOCAL_PREFIX/lib/umfpack. \
                 Alternatively, leave the `umfpack` feature disabled to build without UMFPACK."
            );
        }
        let raw = match std::env::var("MSYS2_PREFIX") {
            Ok(raw) => raw,
            Err(_) => panic!(
                "russell_sparse: UMFPACK was not found.\n\
                 Set MSYS2_PREFIX to the MSYS2 root that carries the SuiteSparse package, set \
                 VCPKG_ROOT for a vcpkg install, set RUSSELL_LOCAL_PREFIX to a local install, or leave \
                 the `umfpack` feature disabled."
            ),
        };
        let prefix = PathBuf::from(raw);
        Umfpack {
            include: prefix.join("include").join("suitesparse"),
            lib: prefix.join("lib"),
            label: "system (MSYS2)".to_string(),
        }
    }
}

/// The target ABI on Windows: `"msvc"` or `"gnu"`.
#[cfg(target_os = "windows")]
fn target_env() -> String {
    std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default()
}

// ----------------------------------------------------------------------------
// Unix (Linux/macOS)
// ----------------------------------------------------------------------------

/// Unix (Linux/macOS), where the system libraries are shared and located through
/// pkg-config, and the local ones through `RUSSELL_LOCAL_PREFIX`.
#[cfg(not(target_os = "windows"))]
mod unix {
    use super::shim_files;

    /// Include directories of a package-manager or Homebrew SuiteSparse, used only
    /// when pkg-config cannot answer.
    #[cfg(feature = "umfpack")]
    const SYSTEM_INCLUDE_DIRS: &[&str] = &["/opt/homebrew/include/suitesparse", "/usr/include/suitesparse"];

    /// Library directories of a package-manager or Homebrew SuiteSparse (see
    /// [`SYSTEM_INCLUDE_DIRS`]).
    #[cfg(feature = "umfpack")]
    const SYSTEM_LIB_DIRS: &[&str] = &["/opt/homebrew/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib", "/usr/lib64"];

    /// Compiles and links the shims.
    pub fn compile() {
        let files = shim_files();
        if files.is_empty() {
            return;
        }
        let mut build = cc::Build::new();
        for file in files {
            build.file(file);
        }

        #[cfg(feature = "umfpack")]
        umfpack(&mut build);

        #[cfg(feature = "mumps")]
        mumps_local(&mut build);

        build.compile("c_code");
    }

    /// UMFPACK: the local installation first, then the system one.
    #[cfg(feature = "umfpack")]
    fn umfpack(build: &mut cc::Build) {
        if let Some((include, lib)) = super::try_local_dirs("umfpack", "umfpack.h") {
            build.include(&include);
            super::emit_link_search(&lib);
            super::emit_rpath(&lib);
            println!("cargo:rustc-link-lib=dylib=umfpack");
            super::emit_umfpack_source(&format!("local ({})", lib.display()));
            return;
        }
        if super::local_prefix_opt().is_some() {
            println!(
                "cargo:warning=russell_sparse: RUSSELL_LOCAL_PREFIX is set but does not contain UMFPACK; \
                 falling back to the system library"
            );
        }
        umfpack_system(build);
    }

    /// UMFPACK from the package manager: pkg-config when it answers, the directory
    /// list above otherwise, and a hard failure if neither does.
    #[cfg(feature = "umfpack")]
    fn umfpack_system(build: &mut cc::Build) {
        if let Some(lib) = probe_umfpack() {
            for include in &lib.include_paths {
                build.include(include);
            }
            super::emit_umfpack_source("system (pkg-config)");
            return;
        }

        let include_dirs = existing_dirs(SYSTEM_INCLUDE_DIRS);
        let lib_dirs = existing_dirs(SYSTEM_LIB_DIRS);
        let header_found = include_dirs.iter().any(|dir| std::path::Path::new(dir).join("umfpack.h").is_file());
        if !header_found || lib_dirs.is_empty() {
            panic!(
                "russell_sparse: UMFPACK was not found.\n\
                 Install it with `sudo apt install libsuitesparse-dev` (Debian/Ubuntu) or \
                 `sudo pacman -S suitesparse` (Arch), or set RUSSELL_LOCAL_PREFIX to a local install \
                 laid out as $RUSSELL_LOCAL_PREFIX/include/umfpack and \
                 $RUSSELL_LOCAL_PREFIX/lib/umfpack. Alternatively, leave the `umfpack` feature \
                 disabled to build without UMFPACK."
            );
        }
        build.includes(&include_dirs);
        for dir in &lib_dirs {
            super::emit_link_search(std::path::Path::new(dir));
        }
        println!("cargo:rustc-link-lib=dylib=umfpack");
        super::emit_umfpack_source(&format!("system ({})", include_dirs.join(", ")));
    }

    /// MUMPS from `$RUSSELL_LOCAL_PREFIX`, shared, so its dependencies are already
    /// satisfied by the libraries' own `DT_NEEDED` entries.
    #[cfg(feature = "mumps")]
    fn mumps_local(build: &mut cc::Build) {
        let (include, lib) = super::local_dirs("mumps", "dmumps_c.h");
        build.include(&include);
        super::emit_link_search(&lib);
        super::emit_rpath(&lib);
        super::probe_thread_safe(&lib);
        println!("cargo:rustc-link-lib=dylib=dmumps_cpmech");
        println!("cargo:rustc-link-lib=dylib=zmumps_cpmech");
    }

    /// Asks `pkg-config` for UMFPACK, which pulls in AMD, CHOLMOD and friends via
    /// `Requires.private`.
    ///
    /// Both spellings are tried because SuiteSparse is inconsistent about it:
    /// Debian, Arch and upstream's own `make install` write `UMFPACK.pc`, while
    /// some setups use lowercase. Returns `None` if pkg-config is missing or does
    /// not know UMFPACK under either name.
    #[cfg(feature = "umfpack")]
    fn probe_umfpack() -> Option<pkg_config::Library> {
        for name in ["UMFPACK", "umfpack"] {
            match pkg_config::Config::new().probe(name) {
                Ok(lib) => return Some(lib),
                // The library isn't known under this name; try the other spelling.
                Err(pkg_config::Error::ProbeFailure { .. }) | Err(pkg_config::Error::Failure { .. }) => continue,
                // pkg-config is missing, or cross-compiling without a sysroot:
                // retrying with a different name would not help, and falling back
                // silently would hide a broken toolchain.
                Err(error) => {
                    println!(
                        "cargo:warning=russell_sparse: pkg-config failed ({error}); \
                         falling back to the built-in directory list for UMFPACK"
                    );
                    break;
                }
            }
        }
        None
    }

    /// Keeps only the directories that actually exist.
    ///
    /// Apart from reducing command-line noise, this avoids entries such as
    /// `/usr/lib` shadowing what a Nix devShell provides.
    #[cfg(feature = "umfpack")]
    fn existing_dirs(dirs: &[&str]) -> Vec<String> {
        dirs.iter()
            .filter(|dir| std::path::Path::new(dir).is_dir())
            .map(|dir| dir.to_string())
            .collect()
    }
}

// ----------------------------------------------------------------------------
// Capability probe: the linked MUMPS must be the thread-safe build
// ----------------------------------------------------------------------------

/// Stops the build unless the linked MUMPS exports `mumps_is_thread_safe`.
///
/// The answer comes from a probe and from nothing else: a two-line C program calling the
/// symbol is compiled against the same headers and library directory as the shims, linked
/// with the same C compiler, and run. A MUMPS without the symbol fails at the *link*, with
/// `undefined reference to mumps_is_thread_safe`, so the probe's outcome is also the
/// installation's answer; there is no need to inspect the shared objects or to re-read what
/// `pkg-config` says.
///
/// This is a requirement, not a capability: `src/solver_mumps.rs` calls MUMPS directly on
/// the caller's thread, which is sound only because the library dispatches internally. A
/// stock installation therefore stops the build rather than silently keeping a worker here.
///
/// The failure is reported in two flavors, because they mean different things: the linker's
/// own `undefined reference to mumps_is_thread_safe` is an installation problem (the message
/// names the fork and the script), while any other failure of the probe is a local build
/// problem and is reported with the compiler's or the program's output.
#[cfg(all(feature = "mumps", not(target_os = "windows")))]
fn probe_thread_safe(lib: &std::path::Path) {
    match run_thread_safety_probe(lib) {
        // The probe succeeded: the library meets the requirement, and there is nothing to report.
        Ok(()) => {}
        Err(output) if output.contains("mumps_is_thread_safe") => panic!(
            "russell_sparse requires the thread-safe MUMPS: the linked MUMPS has no \
             mumps_is_thread_safe.\n\n{output}\n\
             Build and install it with zscripts/arch-compile-mumps.bash (or the debian/macos \
             variant), which fetches the fork's `main` branch."
        ),
        Err(output) => panic!(
            "russell_sparse: the probe that looks for mumps_is_thread_safe could not be \
             compiled, linked or run, so the MUMPS installation was not accepted.\n\n{output}"
        ),
    }
}

/// Compiles, links and runs the probe; the error carries the output of the failing step.
///
/// The probe links `libmumps_common_cpmech` directly, and GNU ld then also insists that every
/// symbol left undefined *inside* that library be resolvable on this command line -- under the
/// OpenBLAS build those are `dgemm_` and friends, which the probe never calls. The probe only
/// asks whether the symbol is exported, so `--allow-shlib-undefined` restricts the check to the
/// probe's own reference; a library without `mumps_is_thread_safe` still fails, and the linker
/// says so by name. macOS checks the other way round (executable symbols only) and has no such
/// flag, so it is passed on ELF targets only.
#[cfg(all(feature = "mumps", not(target_os = "windows")))]
fn run_thread_safety_probe(lib: &std::path::Path) -> Result<(), String> {
    const PROBE_SOURCE: &str = "\
extern int mumps_is_thread_safe(void);
int main(void) { return mumps_is_thread_safe() == 1 ? 0 : 1; }
";

    let out_dir = std::env::var_os("OUT_DIR")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| "OUT_DIR is not set, so the probe cannot be written".to_string())?;
    let source = out_dir.join("mumps_probe.c");
    let executable = out_dir.join("mumps_probe");
    std::fs::write(&source, PROBE_SOURCE).map_err(|error| format!("could not write {}: {error}", source.display()))?;

    // The same compiler that builds the shims: `cc` already resolved it (CC, target
    // and sysroot included), and its extra arguments have to travel with the call.
    let compiler = cc::Build::new().get_compiler();
    let lib_arg = lib.display().to_string();
    let mut link = std::process::Command::new(compiler.path());
    link.args(compiler.args())
        .arg("-o")
        .arg(&executable)
        .arg(&source)
        .arg(format!("-L{lib_arg}"))
        .arg("-lmumps_common_cpmech")
        .arg(format!("-Wl,-rpath,{lib_arg}"))
        .arg("-lpthread")
        .arg("-lm");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        link.arg("-Wl,--allow-shlib-undefined");
    }
    let linked = link.output().map_err(|error| format!("could not run the C compiler: {error}"))?;
    if !linked.status.success() {
        return Err(probe_output(&linked));
    }

    let ran = std::process::Command::new(&executable)
        .env("LD_LIBRARY_PATH", &lib_arg)
        .output()
        .map_err(|error| format!("could not run {}: {error}", executable.display()))?;
    if !ran.status.success() {
        return Err(probe_output(&ran));
    }
    Ok(())
}

/// Renders a failed command's output for the build error.
#[cfg(all(feature = "mumps", not(target_os = "windows")))]
fn probe_output(output: &std::process::Output) -> String {
    let mut text = String::new();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    text.push_str(&String::from_utf8_lossy(&output.stdout));
    if text.trim().is_empty() {
        text = format!("the command failed with {}", output.status);
    }
    text
}

/// Emits a link search directory.
#[cfg(any(feature = "umfpack", feature = "mumps"))]
fn emit_link_search(dir: &std::path::Path) {
    println!("cargo:rustc-link-search=native={}", dir.display());
}

/// Records the directory in the run path of this package's own binaries, tests and
/// examples.
///
/// A local SuiteSparse and the package-manager one share the `libumfpack.so.6`
/// soname, so without this the dynamic loader picks whichever copy happens to be in
/// its cache -- which on a machine with both installed is not necessarily the one
/// that was linked. The flags are scoped to this package's targets, so downstream
/// crates are unaffected: they get the requirement documented instead (the library
/// directory must be reachable at run time).
#[cfg(any(feature = "umfpack", feature = "mumps"))]
fn emit_rpath(dir: &std::path::Path) {
    // MSVC's link.exe has no rpath and rejects -Wl arguments. Windows resolves
    // the DLLs through PATH there, which the installation instructions say.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        return;
    }
    let flag = format!("-Wl,-rpath,{}", dir.display());
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    // Cargo rejects the instruction for a target kind the package does not have, so
    // only the kinds that exist are announced; the plain instruction covers the
    // library's own unit-test binary, which the per-kind ones do not reach.
    println!("cargo:rustc-link-arg={flag}");
    for (kind, subdir) in [("bins", "src/bin"), ("tests", "tests"), ("examples", "examples"), ("benches", "benches")] {
        if manifest.join(subdir).is_dir() {
            println!("cargo:rustc-link-arg-{kind}={flag}");
        }
    }
}
