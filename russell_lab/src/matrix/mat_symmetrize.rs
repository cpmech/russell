use super::Matrix;
use crate::StrError;

/// Symmetrizes a square dense matrix in place: `a := (a + aᵀ) / 2`
///
/// # Errors
///
/// Returns an error if `a` is not square (`nrow != ncol`).
///
/// # Examples
///
/// ```
/// use russell_lab::{Matrix, StrError, mat_symmetrize};
///
/// fn main() -> Result<(), StrError> {
///     let mut a = Matrix::from(&[
///         [1.0, 2.0],
///         [4.0, 5.0],
///     ]);
///     mat_symmetrize(&mut a)?;
///     assert_eq!(a.get(0, 1), 3.0);
///     assert_eq!(a.get(1, 0), 3.0);
///     Ok(())
/// }
/// ```
pub fn mat_symmetrize(a: &mut Matrix) -> Result<(), StrError> {
    let (m, n) = a.dims();
    if m != n {
        return Err("matrix must be square");
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = 0.5 * (a.get(i, j) + a.get(j, i));
            a.set(i, j, sym);
            a.set(j, i, sym);
        }
    }
    Ok(())
}

/// Validates finiteness and relative symmetry of a square dense matrix, then symmetrizes it in place
///
/// Rejects non-square matrices, non-finite entries, negative/non-finite `tol_rel`, or any off-diagonal
/// pair violating `|a_ij - a_ji| <= tol_rel * max(1.0, max_abs)`. Otherwise enforces exact symmetry
/// `a_ij = a_ji = 0.5 * (a_ij + a_ji)`.
///
/// # Errors
///
/// Returns an error if `a` is not square, `tol_rel` is negative or non-finite, any entry is non-finite,
/// or asymmetry exceeds `tol_rel * max(1.0, max_abs)`.
///
/// # Examples
///
/// ```
/// use russell_lab::{Matrix, StrError, mat_validate_and_symmetrize};
///
/// fn main() -> Result<(), StrError> {
///     let mut a = Matrix::from(&[
///         [10.0, 2.0],
///         [2.0 + 1e-12, 5.0],
///     ]);
///     mat_validate_and_symmetrize(&mut a, 1e-10)?;
///     assert_eq!(a.get(0, 1), a.get(1, 0));
///     Ok(())
/// }
/// ```
pub fn mat_validate_and_symmetrize(a: &mut Matrix, tol_rel: f64) -> Result<(), StrError> {
    let (m, n) = a.dims();
    if m != n {
        return Err("matrix must be square");
    }
    if !tol_rel.is_finite() || tol_rel < 0.0 {
        return Err("relative tolerance must be finite and non-negative");
    }
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let val = a.get(i, j).abs();
            if !val.is_finite() {
                return Err("matrix contains non-finite values");
            }
            if val > max_abs {
                max_abs = val;
            }
        }
    }
    let tol = tol_rel * f64::max(1.0, max_abs);
    for i in 0..n {
        for j in (i + 1)..n {
            let a_ij = a.get(i, j);
            let a_ji = a.get(j, i);
            if (a_ij - a_ji).abs() > tol {
                return Err("matrix is not symmetric within tolerance");
            }
            let sym = 0.5 * (a_ij + a_ji);
            a.set(i, j, sym);
            a.set(j, i, sym);
        }
    }
    Ok(())
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat_symmetrize_works_and_checks_square() {
        let mut rect = Matrix::new(2, 3);
        assert_eq!(mat_symmetrize(&mut rect).err(), Some("matrix must be square"));

        let mut empty = Matrix::new(0, 0);
        mat_symmetrize(&mut empty).unwrap();

        let mut a = Matrix::from(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [9.0, 8.0, 7.0]]);
        mat_symmetrize(&mut a).unwrap();
        assert_eq!(a.get(0, 0), 1.0);
        assert_eq!(a.get(0, 1), 3.0);
        assert_eq!(a.get(1, 0), 3.0);
        assert_eq!(a.get(0, 2), 6.0);
        assert_eq!(a.get(2, 0), 6.0);
        assert_eq!(a.get(1, 2), 7.0);
        assert_eq!(a.get(2, 1), 7.0);
    }

    #[test]
    fn mat_validate_and_symmetrize_checks_all_guards() {
        let mut rect = Matrix::new(2, 3);
        assert_eq!(mat_validate_and_symmetrize(&mut rect, 1e-10).err(), Some("matrix must be square"));

        let mut a = Matrix::from(&[[1.0, 2.0], [2.0, 3.0]]);
        assert_eq!(
            mat_validate_and_symmetrize(&mut a, -1.0).err(),
            Some("relative tolerance must be finite and non-negative")
        );
        assert_eq!(
            mat_validate_and_symmetrize(&mut a, f64::NAN).err(),
            Some("relative tolerance must be finite and non-negative")
        );

        let mut bad_nan = Matrix::from(&[[1.0, f64::NAN], [0.0, 1.0]]);
        assert_eq!(
            mat_validate_and_symmetrize(&mut bad_nan, 1e-10).err(),
            Some("matrix contains non-finite values")
        );

        let mut bad_inf = Matrix::from(&[[1.0, f64::INFINITY], [0.0, 1.0]]);
        assert_eq!(
            mat_validate_and_symmetrize(&mut bad_inf, 1e-10).err(),
            Some("matrix contains non-finite values")
        );

        let mut asym = Matrix::from(&[[10.0, 2.0], [2.1, 5.0]]);
        assert_eq!(
            mat_validate_and_symmetrize(&mut asym, 1e-6).err(),
            Some("matrix is not symmetric within tolerance")
        );

        let mut ok = Matrix::from(&[[100.0, 2.0], [2.0 + 1e-9, 50.0]]);
        mat_validate_and_symmetrize(&mut ok, 1e-10).unwrap();
        assert_eq!(ok.get(0, 1), ok.get(1, 0));
    }
}
