use super::SmallMatrix;
use num_traits::Num;

/// Performs the matrix-transpose(matrix) multiplication of two small matrices
///
/// ```text
///   c  :=  α  a   ⋅   bᵀ  +  β  c
/// (n,n)     (n,n)   (n,n)     (n,n)
/// ```
///
/// Note: Only the top-left `n×n` block of the `N×N` matrices is considered,
/// where `n` is the *active* dimension (`n ≤ N`).
///
/// See also: [`crate::small_mat_mat_mul`] and [`crate::small_mat_t_mat_mul`].
///
/// # Input
///
/// * `c` -- (N,N) matrix that will hold the result; only the top-left `n×n`
///   block is overwritten.
/// * `alpha` -- scaling factor for `a ⋅ bᵀ`.
/// * `a` -- (N,N) matrix.
/// * `b` -- (N,N) matrix.
/// * `beta` -- scaling factor for `c`.
/// * `n` -- dimension of the (active) square matrices to operate on; must
///   satisfy `n ≤ N`.
///
/// # Panics
///
/// A panic will occur if `n > N`.
///
/// # Examples
///
/// ```
/// use russell_lab::small_mat_mat_t_mul;
///
/// let a = [
///     [1.0, 2.0, 0.0],
///     [3.0, 4.0, 0.0],
///     [0.0, 0.0, 0.0],
/// ];
/// let b = [
///     [-1.0, -4.0, 0.0],
///     [-2.0, -5.0, 0.0],
///     [ 0.0,  0.0, 0.0],
/// ];
/// let mut c = [[0.0; 3]; 3];
/// small_mat_mat_t_mul(&mut c, 1.0, &a, &b, 0.0, 2); // n = 2
/// let correct = [
///     [ -9.0, -12.0, 0.0],
///     [-19.0, -26.0, 0.0],
///     [  0.0,   0.0, 0.0],
/// ];
/// assert_eq!(c, correct);
/// ```
#[inline]
pub fn small_mat_mat_t_mul<T, const N: usize>(c: &mut SmallMatrix<T, N>, alpha: T, a: &SmallMatrix<T, N>, b: &SmallMatrix<T, N>, beta: T, n: usize)
where
    T: Num + Copy,
{
    assert!(n <= N, "n must be <= N");
    for i in 0..n {
        for j in 0..n {
            let mut sum = T::zero();
            for k in 0..n {
                sum = sum + a[i][k] * b[j][k];
            }
            c[i][j] = alpha * sum + beta * c[i][j];
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::small_mat_mat_t_mul;

    #[test]
    #[should_panic(expected = "n must be <= N")]
    fn small_mat_mat_t_mul_panics_on_wrong_dim() {
        let a = [[0.0; 2]; 2];
        let b = [[0.0; 2]; 2];
        let mut c = [[0.0; 2]; 2];
        small_mat_mat_t_mul(&mut c, 1.0, &a, &b, 0.0, 3);
    }

    #[test]
    fn small_mat_mat_t_mul_works() {
        let a = [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0]];
        let b = [[2.0, -1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]];
        let mut c = [[1.0; 3]; 3];
        small_mat_mat_t_mul(&mut c, 2.0, &a, &b, 3.0, 3);
        let correct = [
            [2.0 * (1.0 * 2.0 - 2.0) + 3.0, 2.0 * (2.0 * 3.0) + 3.0, 3.0],
            [2.0 * (3.0 * 2.0 - 4.0) + 3.0, 2.0 * (4.0 * 3.0) + 3.0, 3.0],
            [3.0, 3.0, 2.0 * (5.0 * 4.0) + 3.0],
        ];
        assert_eq!(c, correct);
    }

    #[test]
    fn small_mat_mat_t_mul_respects_active_dim() {
        let a = [[1.0, 2.0, 99.0], [3.0, 4.0, 99.0], [99.0, 99.0, 99.0]];
        let b = [[5.0, 6.0, 88.0], [7.0, 8.0, 88.0], [88.0, 88.0, 88.0]];
        let mut c = [[-1.0; 3]; 3];
        small_mat_mat_t_mul(&mut c, 1.0, &a, &b, 0.0, 2);
        assert_eq!(c[0][0], 17.0);
        assert_eq!(c[0][1], 23.0);
        assert_eq!(c[1][0], 39.0);
        assert_eq!(c[1][1], 53.0);
        assert_eq!(c[0][2], -1.0);
        assert_eq!(c[2][2], -1.0);
    }
}
