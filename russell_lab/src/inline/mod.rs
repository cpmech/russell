//! Zero-allocation, value-returning `#[inline]` mathematics for tight numerical loops
//!
//! Unlike [`crate::small`], which follows BLAS-style out-parameter signatures
//! (`&mut out, alpha, &a, &b, beta, n`) over generic [`crate::SmallMatrix`]/[`crate::SmallVector`],
//! this module provides concise, value-returning `f64` kernels on fixed-size stack arrays
//! (`[f64; D]`, `[f64; 3]`, `[[f64; 2]; 2]`, `[[f64; 3]; 3]`), together with re-exports of the
//! cardinal/regularized scalar functions from [`crate::math`].
//!
//! This module is **not** glob-re-exported at the crate root so short names such as `dot3`,
//! `cross3`, and `mat3_mul` never collide with user code. Import explicitly via
//! `use russell_lab::inline::{...};`.

mod mat2;
mod mat3;
mod vec;

pub use crate::math::{cosc2, expm1c, sinc, sinhc, tanhc, tanhc_and_deriv_over_z, tanhc_deriv_over_z};
pub use mat2::*;
pub use mat3::*;
pub use vec::*;
