#![warn(missing_docs)]

//! Russell - Rust Scientific Library
//!
//! `russell_tensor`: Tensor analysis, calculus, and functions for continuum mechanics
//!
//! **The default build needs no external library:** `russell_lab` ships pure-Rust
//! BLAS/LAPACK kernels, so the crate builds on every platform, WebAssembly
//! included. The optional `open_blas` and `intel_mkl` features link an accelerator
//! instead; see the
//! [Installation Instructions on the GitHub Repository](https://github.com/cpmech/russell)
//! for the platform-specific steps.
//!
//! # Introduction
//!
//! This library implements structures and functions for tensor analysis and calculus, with a focus on applications in engineering and [Continuum Mechanics](https://en.wikipedia.org/wiki/Continuum_mechanics). The essential functionality for the targeted applications includes first-order, second-order, third-order, and fourth-order tensors, scalar "invariants," and derivatives.
//!
//! # Capabilities
//!
//! * [Tensor1] — First-order tensors (vectors) in R³. Includes operations such as the dot and cross products
//! * [Tensor2] — Second-order tensors in R³×R³. Allows symmetric specialization. Includes functions such as the determinant, inverse, norm, and invariants (principal, deviatoric, Lode, octahedral, ...)
//! * [Tensor3] — Third-order tensors R³×R³×R³. Allows minor-symmetric specialization. Includes functions such as the permutation (Levi-Civita) tensor
//! * [Tensor4] — Fourth-order tensors R³×R³×R³×R³. Allows minor-symmetric specialization. Includes functions to generate isotropic tensors.
//! * [EigenValuesT2], [eigen_projectors], [eigen_projectors_sorted], [spectral_hessian_t2] — Eigenvalues, rank-one orthonormal eigenprojectors, and fourth-order spectral Hessians for symmetric second-order tensors.
//! * Isotropic tensor functions — Evaluates general ([isotropic_fn_t2]) and finite-strain ([t2_exp], [t2_exp_scaled], [t2_ln], [t2_sqrt], [t2_pow]) isotropic functions of symmetric second-order tensors together with their exact fourth-order Fréchet derivatives ([deriv_isotropic_fn_t2], [deriv_t2_exp], [deriv_t2_ln], [deriv_t2_sqrt], [deriv_t2_pow]).
//! * [LinElasticity] — The linear elasticity equations for small-strain problems (Generalized Hooke's law)
//! * [analysis::PiezoDatabase] — A database of piezoelectric materials (dielectric permittivity, piezoelectric, and stiffness tensors) loaded from JSON.
//! * Polar decomposition — Computes the polar decomposition `F = R U = V R` of a general [Tensor2] using the classic Eigen/SVD algorithms, the iterative Brannon algorithm, or the quaternion-based Higham & Noferini algorithm (see [PolarAlgo], [polar_decomp_mx], and the stack-array helper [polar_rotation_3d]).
//! * Constants — Includes identity, transposition, and projector tensors, as well as the [TensorOp] ([ADD]/[SET]) operation selectors.
//! * Operations between tensors — Includes addition, single and double contractions (dot and ddot), and dyadic products. Most operations support both overwriting ([TensorOp::Set] / [SET]) and accumulation ([TensorOp::Add] / [ADD]) semantics.
//! * Derivatives — Implements first and second derivatives of invariants and tensor functions (e.g., the inverse and squared tensors)
//! * Display — The tensors implement the `Display` trait (with configurable precision) and provide a `scientific` method returning a scientific-notation string for printing or logging.
//!
//! # Kelvin-Mandel notation
//!
//! Internally, tensors are stored in the Kelvin-Mandel basis (Kelvin-Mandel notation).
//!
//! In the Kelvin-Mandel basis, a second-order tensor is mapped to a column matrix (vector), a third-order tensor is mapped to a rectangular matrix, and a fourth-order tensor is mapped to a square matrix. The `√2` factors make the mapping isometric; thus the tensor norm is preserved and standard matrix/vector operations can be used directly.
//!
//! The dimension — the const generic `N` of [Tensor2]/[Tensor4], and `M`/`N` of
//! [Tensor3] — selects the representation:
//!
//! * `9` — all components (general): 9×1 / 9×3 / 3×9 / 9×9
//! * `6` — symmetric [Tensor2] / minor-symmetric [Tensor3]/[Tensor4]: 6×1 / 6×3 / 3×6 / 6×6
//! * `4` — symmetric [Tensor2] / minor-symmetric [Tensor3]/[Tensor4] (generalized plane): 4×1 / 4×3 / 3×4 / 4×4
//!
//! The dimensions above correspond to [Tensor2] (vector), [Tensor3] (Case A / Case B rectangular matrix), and [Tensor4] (square matrix), respectively.
//!
//! # Reduced dimension and truncation (chop) strategy
//!
//! The `N = 4` case is the four-dimensional subspace `{00, 11, 22, 01}` of
//! symmetric tensors---the out-of-plane **normal** component `T₂₂` is kept,
//! while only the out-of-plane **shears** are set to zero
//! (`T₁₂ = T₀₂ = 0`, Kelvin-Mandel components 4 and 5).
//!
//! The tensor operators considered here (e.g., [ssd_fn], [qsd_fn], and the second
//! derivatives of the invariants) are polynomial in the components, and for an
//! input in this subspace they are *block diagonal* with respect to the
//! `{0,1,2,3}` and `{4,5}` partitions: every off-diagonal block is proportional
//! to the (zero) out-of-plane shears. Consequently, restricting both the input and
//! the output to `N` components is **exact — not an approximation**: the reduced
//! `N × N` operator is precisely the corresponding block of the full `6 × 6`
//! operator.
//!
//! A [Tensor3] is stored as a rectangular Kelvin-Mandel matrix with dimensions `(M, N)`
//! set by const generics. Two cases are considered, where `DIM` (the leading dimension)
//! is one of 4, 6, or 9:
//!
//! * **Case A** `(DIM, 3)` — `M = DIM`, `N = 3`: the Tensor3 acts on a [Tensor1] (vector)
//!   yielding a [Tensor2] (`T = H · u`)
//! * **Case B** `(3, DIM)` — `M = 3`, `N = DIM`: the Tensor3 acts on a [Tensor2] yielding
//!   a [Tensor1] (vector) (`v = M : S`)
//!
//! # Standard vs Kelvin-Mandel components
//!
//! The tensor accessors follow a naming convention that distinguishes the **standard** (Cartesian) components `Tᵢⱼ` / `Hᵢⱼₖ` / `Dᵢⱼₖₗ` from the **Kelvin-Mandel** components stored internally:
//!
//! * Accessors dealing with **standard components** carry the `std` qualifier
//!   in their names:
//!   * [Tensor2] — [Tensor2::set_std_matrix], [Tensor2::from_std_matrix],
//!     [Tensor2::from_std_sym_array], [Tensor2::from_std_gen_array],
//!     [Tensor2::get_std], [Tensor2::as_std_matrix], [Tensor2::to_std_matrix],
//!     [Tensor2::as_std_matrix_array], [Tensor2::to_std_matrix_array],
//!     [Tensor2::as_std_matrix_2d], [Tensor2::sym_skew], [Tensor2::sym_set_std], [Tensor2::sym_add_std]
//!   * [Tensor3] — [Tensor3::from_std_array], [Tensor3::from_std_matrix],
//!     [Tensor3::get_std], [Tensor3::as_std_array], [Tensor3::to_std_array],
//!     [Tensor3::as_std_matrix], [Tensor3::to_std_matrix], [Tensor3::sym_set_std]
//!   * [Tensor4] — [Tensor4::from_std_array], [Tensor4::from_std_matrix],
//!     [Tensor4::get_std], [Tensor4::as_std_array], [Tensor4::to_std_array],
//!     [Tensor4::as_std_matrix], [Tensor4::to_std_matrix], [Tensor4::sym_set_std]
//! * Accessors dealing directly with the **Kelvin-Mandel components** carry no qualifier:
//!   * [Tensor2] — [Tensor2::get], [Tensor2::set],
//!     [Tensor2::set_tensor], [Tensor2::update], [Tensor2::clear]
//!   * [Tensor3] — [Tensor3::get], [Tensor3::set], [Tensor3::set_tensor], [Tensor3::update]
//!   * [Tensor4] — [Tensor4::get], [Tensor4::set], [Tensor4::set_tensor], [Tensor4::update]
//!
//! **Note:** [Tensor1] stores the three **standard** components directly (there is no Kelvin-Mandel mapping for first-order tensors); access them with [Tensor1::get] and [Tensor1::set].
//!
//! # Optional features
//!
//! The following optional (Rust) features are available:
//!
//! * `open_blas` — use OpenBLAS for the dense kernels (needs its development headers)
//! * `intel_mkl` — use Intel oneAPI MKL for the dense kernels; takes precedence over `open_blas` when both are enabled
//!
//! Without either feature the build uses the native pure-Rust kernels.
//!
//! # Examples
//!
//! ```
//! use russell_tensor::*;
//!
//! fn main() -> Result<(), StrError> {
//!     // Allocate a symmetric second-order tensor given the standard components
//!     let a = Tensor2::<6>::from_std_matrix(&[
//!         [1.0, 2.0, 3.0],
//!         [2.0, 2.0, 4.0],
//!         [3.0, 4.0, 3.0],
//!     ])?;
//!
//!     // Compute the principal invariants
//!     let ii1 = a.invariant_ii1();
//!     let ii2 = a.invariant_ii2();
//!     let ii3 = a.invariant_ii3();
//!
//!     println!("I1 = {:.6}", ii1);
//!     println!("I2 = {:.6}", ii2);
//!     println!("I3 = {:.6}", ii3);
//!     Ok(())
//! }
//! ```
//!
//! ## Finite-strain isotropic tensor functions
//!
//! ```
//! use russell_tensor::{
//!     SET, StrError, Tensor2, Tensor4, deriv_t2_exp, deriv_t2_ln, t2_approx_eq, t2_ln, t2_matmul,
//!     t2_sqrt, t4_approx_eq, t4_ddot_t4,
//! };
//!
//! fn main() -> Result<(), StrError> {
//!     // Simple shear F = I + γ e₁ ⊗ e₂, right Cauchy-Green C = Fᵀ F, stretch U = √C
//!     let ff = Tensor2::<9>::from_std_matrix(&[
//!         [1.0, 1.5, 0.0],
//!         [0.0, 1.0, 0.0],
//!         [0.0, 0.0, 1.0],
//!     ])?;
//!     let mut cc = Tensor2::<6>::new();
//!     let mut uu = Tensor2::<6>::new();
//!     t2_matmul(&mut cc, 1.0, &ff, true, &ff, false)?;
//!     t2_sqrt(&mut uu, &cc)?;
//!
//!     // Hencky strain E_H = ln(U) = ½ ln(C) and exact fourth-order Fréchet derivative
//!     let mut ee_h = Tensor2::<6>::new();
//!     let mut ln_cc = Tensor2::<6>::new();
//!     let mut dln = Tensor4::<6>::new();
//!     t2_ln(&mut ee_h, &uu)?;
//!     deriv_t2_ln(&mut ln_cc, &mut dln, SET, 1.0, &cc)?;
//!
//!     let mut cc_back = Tensor2::<6>::new();
//!     let mut dexp = Tensor4::<6>::new();
//!     deriv_t2_exp(&mut cc_back, &mut dexp, SET, 1.0, &ln_cc)?;
//!     t2_approx_eq(&cc_back, &cc, 1e-13);
//!
//!     let mut eye = Tensor4::<6>::new();
//!     t4_ddot_t4(&mut eye, SET, 1.0, &dexp, &dln);
//!     t4_approx_eq(&eye, &Tensor4::<6>::constant_pp_sym(), 1e-13);
//!     Ok(())
//! }
//! ```
//!
//! See also `examples/finite_strain_measures.rs` and `data/figures/finite_strain_measures.svg`.

/// Defines the error type as a static string
pub type StrError = &'static str;

pub mod analysis;
mod check;
mod constants;
mod derivatives_t2;
mod derivatives_t4;
mod eigen_auxiliary;
mod eigen_projectors;
mod eigen_values;
mod isotropic_functions;
mod kelvin_mandel;
mod lin_elasticity;
mod operators;
mod polar_brannon;
mod polar_classic;
mod polar_decomp;
mod polar_higham;
mod samples_tensor2;
mod samples_tensor3;
mod samples_tensor4;
mod tensor1;
mod tensor2;
mod tensor3;
mod tensor4;

#[cfg(test)]
mod testing;

pub use check::*;
pub use constants::*;
pub use derivatives_t2::*;
pub use derivatives_t4::*;
pub use eigen_auxiliary::*;
pub use eigen_projectors::*;
pub use eigen_values::*;
pub use isotropic_functions::*;
pub use kelvin_mandel::*;
pub use lin_elasticity::*;
pub use operators::*;
pub use polar_decomp::*;
pub use samples_tensor2::*;
pub use samples_tensor3::*;
pub use samples_tensor4::*;
pub use tensor1::*;
pub use tensor2::*;
pub use tensor3::*;
pub use tensor4::*;

// run code from README file
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctest;
