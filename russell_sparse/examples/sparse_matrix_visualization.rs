//! Example: Pure-Rust PNG visualization of sparse matrix sparsity patterns
//!
//! Uses [`CscMatrix::render_png`] to render:
//!
//! * `/tmp/russell_sparse/readme_sparsity_bfwb62.png` — the bundled 62×62 symmetric
//!   Matrix Market file `bfwb62.mtx`
//! * `/tmp/russell_sparse/doc_example_sparsity_5x5.png` — the 5×5 unsymmetric sample matrix
//!
//! ```bash
//! cargo run --release -p russell_sparse --example sparse_matrix_visualization
//! ```

use russell_sparse::{CscMatrix, MMsym, Samples, StrError, read_matrix_market};

const OUT_DIR: &str = "/tmp/russell_sparse";

fn main() -> Result<(), StrError> {
    // 1. Sparsity pattern of bfwb62.mtx (62×62 symmetric electromagnetics waveguide matrix)
    let mtx_path = format!("{}/data/matrix_market/bfwb62.mtx", env!("CARGO_MANIFEST_DIR"));
    let (coo_opt, _) = read_matrix_market(&mtx_path, MMsym::LeaveAsLower)?;
    let coo = coo_opt.ok_or("expected real Matrix Market file")?;
    let csc = CscMatrix::from_coo(&coo)?;
    let bfwb_path = format!("{}/readme_sparsity_bfwb62.png", OUT_DIR);
    csc.render_png(&bfwb_path, 1e-15)?;
    println!("Saved {}", bfwb_path);

    // 2. Sparsity pattern of the 5×5 unsymmetric sample matrix
    let (_, csc5, _, _) = Samples::umfpack_unsymmetric_5x5();
    let doc_path = format!("{}/doc_example_sparsity_5x5.png", OUT_DIR);
    csc5.render_png(&doc_path, 1e-15)?;
    println!("Saved {}", doc_path);

    Ok(())
}
