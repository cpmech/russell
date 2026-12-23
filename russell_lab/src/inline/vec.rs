use crate::StrError;

/// Computes the dot product of two `D`-dimensional stack vectors
///
/// # Examples
///
/// ```
/// use russell_lab::inline::dot_d;
///
/// assert_eq!(dot_d([1.0, 2.0], [3.0, 4.0]), 11.0);
/// ```
#[inline]
pub fn dot_d<const D: usize>(a: [f64; D], b: [f64; D]) -> f64 {
    let mut sum = 0.0;
    for i in 0..D {
        sum += a[i] * b[i];
    }
    sum
}

/// Computes the squared Euclidean norm of a `D`-dimensional stack vector
///
/// # Examples
///
/// ```
/// use russell_lab::inline::norm_sq_d;
///
/// assert_eq!(norm_sq_d([3.0, 4.0]), 25.0);
/// ```
#[inline]
pub fn norm_sq_d<const D: usize>(a: [f64; D]) -> f64 {
    dot_d(a, a)
}

/// Computes the Euclidean norm of a `D`-dimensional stack vector
///
/// # Examples
///
/// ```
/// use russell_lab::inline::norm_d;
///
/// assert_eq!(norm_d([3.0, 4.0]), 5.0);
/// ```
#[inline]
pub fn norm_d<const D: usize>(a: [f64; D]) -> f64 {
    dot_d(a, a).sqrt()
}

/// Computes the sum `a + b` of two `D`-dimensional stack vectors
///
/// # Examples
///
/// ```
/// use russell_lab::inline::add_d;
///
/// assert_eq!(add_d([1.0, 2.0], [3.0, 4.0]), [4.0, 6.0]);
/// ```
#[inline]
pub fn add_d<const D: usize>(a: [f64; D], b: [f64; D]) -> [f64; D] {
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = a[i] + b[i];
    }
    out
}

/// Computes the difference `a - b` of two `D`-dimensional stack vectors
///
/// # Examples
///
/// ```
/// use russell_lab::inline::sub_d;
///
/// assert_eq!(sub_d([5.0, 7.0], [2.0, 3.0]), [3.0, 4.0]);
/// ```
#[inline]
pub fn sub_d<const D: usize>(a: [f64; D], b: [f64; D]) -> [f64; D] {
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = a[i] - b[i];
    }
    out
}

/// Scales a `D`-dimensional stack vector by `s`: `s * a`
///
/// # Examples
///
/// ```
/// use russell_lab::inline::scale_d;
///
/// assert_eq!(scale_d(2.5, [2.0, -4.0]), [5.0, -10.0]);
/// ```
#[inline]
pub fn scale_d<const D: usize>(s: f64, a: [f64; D]) -> [f64; D] {
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = s * a[i];
    }
    out
}

/// Computes the 3D vector dot product `a · b`
///
/// # Examples
///
/// ```
/// use russell_lab::inline::dot3;
///
/// assert_eq!(dot3([1.0, 2.0, 3.0], [4.0, -5.0, 6.0]), 12.0);
/// ```
#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes the 3D vector cross product `a × b`
///
/// # Examples
///
/// ```
/// use russell_lab::inline::cross3;
///
/// assert_eq!(cross3([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
/// ```
#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Computes the sum `a + b` of two 3D vectors
///
/// # Examples
///
/// ```
/// use russell_lab::inline::add3;
///
/// assert_eq!(add3([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), [5.0, 7.0, 9.0]);
/// ```
#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Computes the difference `a - b` of two 3D vectors
///
/// # Examples
///
/// ```
/// use russell_lab::inline::sub3;
///
/// assert_eq!(sub3([4.0, 5.0, 6.0], [1.0, 2.0, 3.0]), [3.0, 3.0, 3.0]);
/// ```
#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scales a 3D vector by `s`: `s * a`
///
/// # Examples
///
/// ```
/// use russell_lab::inline::scale3;
///
/// assert_eq!(scale3(3.0, [1.0, -2.0, 4.0]), [3.0, -6.0, 12.0]);
/// ```
#[inline]
pub fn scale3(s: f64, a: [f64; 3]) -> [f64; 3] {
    [s * a[0], s * a[1], s * a[2]]
}

/// Computes the squared Euclidean norm `‖a‖²` of a 3D vector
///
/// # Examples
///
/// ```
/// use russell_lab::inline::norm3_sq;
///
/// assert_eq!(norm3_sq([1.0, 2.0, 2.0]), 9.0);
/// ```
#[inline]
pub fn norm3_sq(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

/// Computes the Euclidean norm `‖a‖` of a 3D vector
///
/// # Examples
///
/// ```
/// use russell_lab::inline::norm3;
///
/// assert_eq!(norm3([1.0, 2.0, 2.0]), 3.0);
/// ```
#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Normalizes a 3D vector to unit Euclidean length
///
/// # Errors
///
/// Returns an error if the norm is non-finite or `<= 1e-15`.
///
/// # Examples
///
/// ```
/// use russell_lab::StrError;
/// use russell_lab::inline::normalize3;
///
/// fn main() -> Result<(), StrError> {
///     let u = normalize3([0.0, 3.0, 4.0])?;
///     assert_eq!(u, [0.0, 0.6, 0.8]);
///     Ok(())
/// }
/// ```
#[inline]
pub fn normalize3(v: [f64; 3]) -> Result<[f64; 3], StrError> {
    let n = norm3(v);
    if !n.is_finite() || n <= 1.0e-15 {
        return Err("cannot normalize near-zero or non-finite 3D vector");
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

/// Builds the 3×3 skew-symmetric matrix `[v]×` such that `[v]× u = v × u`
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{cross3, mat3_vec_mul, skew3};
///
/// let v = [1.0, -2.0, 3.0];
/// let u = [4.0, 5.0, -6.0];
/// assert_eq!(mat3_vec_mul(&skew3(v), u), cross3(v, u));
/// ```
#[inline]
pub fn skew3(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// Extracts the axial vector `v` from a 3×3 skew-symmetric matrix `W` (`axial3(skew3(v)) == v`)
///
/// Uses the skew-symmetric part `0.5 * (W - Wᵀ)` so small symmetric roundoff is filtered out.
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{axial3, skew3};
///
/// let v = [1.5, -2.5, 3.25];
/// assert_eq!(axial3(&skew3(v)), v);
/// ```
#[inline]
pub fn axial3(w: &[[f64; 3]; 3]) -> [f64; 3] {
    [0.5 * (w[2][1] - w[1][2]), 0.5 * (w[0][2] - w[2][0]), 0.5 * (w[1][0] - w[0][1])]
}

/// Evaluates the symmetric 3D quadratic form `eᵀ S e` from the 6 distinct entries of `S`
///
/// Given diagonal entries `(sxx, syy, szz)` and off-diagonal entries `(sxy, syz, szx)` of a
/// symmetric 3×3 matrix `S`, evaluates `eᵀ S e`.
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::inline::sym_quad_form3;
///
/// let val = sym_quad_form3(2.0, 3.0, 5.0, 0.5, -1.0, 0.25, [1.0, 0.0, 0.0]);
/// approx_eq(val, 2.0, 1e-15);
/// ```
#[inline]
pub fn sym_quad_form3(sxx: f64, syy: f64, szz: f64, sxy: f64, syz: f64, szx: f64, e: [f64; 3]) -> f64 {
    e[0] * (sxx * e[0] + sxy * e[1] + szx * e[2]) + e[1] * (sxy * e[0] + syy * e[1] + syz * e[2]) + e[2] * (szx * e[0] + syz * e[1] + szz * e[2])
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approx_eq;
    use crate::inline::{mat3_exp_skew, mat3_mul, mat3_mul_bt, mat3_vec_mul};

    #[test]
    fn generic_d_vector_ops_work() {
        assert_eq!(dot_d([2.0], [3.0]), 6.0);
        assert_eq!(norm_sq_d([3.0, 4.0]), 25.0);
        assert_eq!(norm_d([3.0, 4.0]), 5.0);
        assert_eq!(add_d([1.0, -2.0], [3.0, 5.0]), [4.0, 3.0]);
        assert_eq!(sub_d([1.0, -2.0], [3.0, 5.0]), [-2.0, -7.0]);
        assert_eq!(scale_d(-2.0, [1.5, -3.0]), [-3.0, 6.0]);
    }

    #[test]
    fn vec3_algebraic_identities_hold() {
        let a = [1.5, -2.25, 3.75];
        let b = [-0.5, 4.0, -1.25];
        let c = [2.0, 1.0, -3.5];

        assert_eq!(dot3(a, b), dot3(b, a));
        assert_eq!(add3(a, b), add3(b, a));
        assert_eq!(sub3(add3(a, b), b), a);
        assert_eq!(scale3(2.0, a), add3(a, a));
        approx_eq(norm3_sq(a), norm3(a) * norm3(a), 1e-14);

        // Anti-commutativity and orthogonality
        let axb = cross3(a, b);
        let bxa = cross3(b, a);
        assert_eq!(axb, scale3(-1.0, bxa));
        approx_eq(dot3(axb, a), 0.0, 1e-14);
        approx_eq(dot3(axb, b), 0.0, 1e-14);

        // Lagrange identity: ||a x b||^2 = ||a||^2 ||b||^2 - (a.b)^2
        approx_eq(norm3_sq(axb), norm3_sq(a) * norm3_sq(b) - dot3(a, b).powi(2), 1e-12);

        // Jacobi identity: a x (b x c) + b x (c x a) + c x (a x b) = 0
        let jac = add3(add3(cross3(a, cross3(b, c)), cross3(b, cross3(c, a))), cross3(c, cross3(a, b)));
        approx_eq(norm3(jac), 0.0, 1e-13);

        // Skew/axial round-trip and cross-product equivalence
        let sa = skew3(a);
        assert_eq!(axial3(&sa), a);
        let prod = mat3_vec_mul(&sa, b);
        for i in 0..3 {
            approx_eq(prod[i], axb[i], 1e-14);
        }
    }

    #[test]
    fn normalize3_handles_valid_and_invalid_vectors() {
        let u = normalize3([2.0, -3.0, 6.0]).unwrap();
        approx_eq(norm3(u), 1.0, 1e-15);
        approx_eq(u[0], 2.0 / 7.0, 1e-15);
        approx_eq(u[1], -3.0 / 7.0, 1e-15);
        approx_eq(u[2], 6.0 / 7.0, 1e-15);

        assert!(normalize3([0.0, 0.0, 0.0]).is_err());
        assert!(normalize3([1e-16, 0.0, 0.0]).is_err());
        assert!(normalize3([f64::NAN, 1.0, 0.0]).is_err());
        assert!(normalize3([f64::INFINITY, 1.0, 0.0]).is_err());
    }

    #[test]
    fn sym_quad_form3_matches_matrix_form_and_is_rotation_invariant() {
        let s = [[2.5, -1.2, 0.7], [-1.2, 3.1, 0.4], [0.7, 0.4, -1.8]];
        let e = [0.6, -1.3, 2.1];
        let qf = sym_quad_form3(s[0][0], s[1][1], s[2][2], s[0][1], s[1][2], s[0][2], e);
        let expected = dot3(e, mat3_vec_mul(&s, e));
        approx_eq(qf, expected, 1e-14);

        // Rotation invariance: (Q e)^T (Q S Q^T) (Q e) == e^T S e
        let q = mat3_exp_skew(&skew3([0.4, -0.7, 0.9]), 1.0);
        let sq = mat3_mul_bt(&mat3_mul(&q, &s), &q);
        let eq = mat3_vec_mul(&q, e);
        let qf_rot = sym_quad_form3(sq[0][0], sq[1][1], sq[2][2], sq[0][1], sq[1][2], sq[0][2], eq);
        approx_eq(qf_rot, qf, 1e-13);
    }
}
