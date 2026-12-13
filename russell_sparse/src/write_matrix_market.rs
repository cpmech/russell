use super::{ComplexCscMatrix, CscMatrix, Sym};
use crate::StrError;
use std::ffi::OsStr;
use std::fmt::Write;
use std::fs::{self, File};
use std::io::Write as IoWrite;
use std::path::Path;

impl CscMatrix {
    /// Writes a MatrixMarket file
    ///
    /// # Input
    ///
    /// * `full_path` -- may be a String, &str, or Path
    /// * `vismatrix` -- generate a SMAT file for Vismatrix instead of a MatrixMarket
    /// * `tol` -- tolerance to consider a value as zero
    ///
    /// # Notes
    ///
    /// 1. The vismatrix format is similar to the MatrixMarket format
    ///    without the header, and the indices start at zero.
    /// 2. If the matrix is symmetric, then:
    ///     * Only the lower triangle + diagonal will be written (standard MatrixMarket format)
    ///     * For vismatrix, the full matrix will be written
    ///
    /// # References
    ///
    /// * MatrixMarket: <https://math.nist.gov/MatrixMarket/formats.html>
    /// * MatrixMarket collection: <https://suitesparse-collection-website.herokuapp.com/>
    /// * Vismatrix: <https://github.com/cpmech/vismatrix>
    pub fn write_matrix_market<P>(&self, full_path: &P, vismatrix: bool, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        // output buffer
        let mut buffer = String::new();

        // write header
        if !vismatrix {
            if self.symmetric == Sym::No {
                writeln!(&mut buffer, "%%MatrixMarket matrix coordinate real general").unwrap();
            } else {
                writeln!(&mut buffer, "%%MatrixMarket matrix coordinate real symmetric").unwrap();
            }
        }

        // compute the number of non-zeros to be written
        let nnz = if vismatrix && (self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper) {
            // will mirror off-diagonal elements
            let mut count = 0;
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij) > tol {
                        count += 1;
                        if i != j {
                            count += 1;
                        }
                    }
                }
            }
            count
        } else if !vismatrix && self.symmetric == Sym::YesFull {
            // will consider the lower-triangle only
            let mut count = 0;
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij) > tol {
                        if i >= j {
                            count += 1;
                        }
                    }
                }
            }
            count
        } else {
            // determine the number of non-zeros
            let mut count = 0;
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let aij = self.values[p as usize];
                    if f64::abs(aij) > tol {
                        count += 1;
                    }
                }
            }
            count
        };

        // write dimensions
        writeln!(&mut buffer, "{} {} {}", self.nrow, self.ncol, nnz).unwrap();

        // write data
        if vismatrix {
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij) > tol {
                        writeln!(&mut buffer, "{} {} {:?}", i, j, aij).unwrap();
                        if self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper {
                            if i != j {
                                // mirror off-diagonal elements
                                writeln!(&mut buffer, "{} {} {:?}", j, i, aij).unwrap();
                            }
                        }
                    }
                }
            }
        } else {
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij) > tol {
                        match self.symmetric {
                            Sym::No => writeln!(&mut buffer, "{} {} {:?}", i + 1, j + 1, aij).unwrap(),
                            Sym::YesLower => writeln!(&mut buffer, "{} {} {:?}", i + 1, j + 1, aij).unwrap(),
                            Sym::YesUpper => writeln!(&mut buffer, "{} {} {:?}", j + 1, i + 1, aij).unwrap(),
                            Sym::YesFull => {
                                if i >= j {
                                    // consider the lower-triangle only
                                    writeln!(&mut buffer, "{} {} {:?}", i + 1, j + 1, aij).unwrap()
                                }
                            }
                        }
                    }
                }
            }
        }

        // create directory
        let path = Path::new(full_path);
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).map_err(|_| "cannot create directory")?;
        }

        // write file
        let mut file = File::create(path).map_err(|_| "cannot create file")?;
        file.write_all(buffer.as_bytes()).map_err(|_| "cannot write file")?;

        // force sync
        file.sync_all().map_err(|_| "cannot sync file")?;
        Ok(())
    }
}

impl ComplexCscMatrix {
    /// Writes a MatrixMarket file
    ///
    /// # Input
    ///
    /// * `full_path` -- may be a String, &str, or Path
    /// * `vismatrix` -- generate a SMAT file for Vismatrix instead of a MatrixMarket
    /// * `tol` -- tolerance to consider a value as zero
    ///
    /// # Notes
    ///
    /// 1. The vismatrix format is similar to the MatrixMarket format
    ///    without the header, and the indices start at zero.
    /// 2. `vismatrix` cannot handle complex numbers, thus, we save `|z| = sqrt(Re(z)² + Im(z)²)`
    ///    instead of `z` in the vismatrix file
    /// 3. If the matrix is symmetric, then:
    ///     * Only the lower triangle + diagonal will be written (standard MatrixMarket format)
    ///     * For vismatrix, the full matrix will be written
    ///
    /// # References
    ///
    /// * MatrixMarket: <https://math.nist.gov/MatrixMarket/formats.html>
    /// * Vismatrix: <https://github.com/cpmech/vismatrix>
    pub fn write_matrix_market<P>(&self, full_path: &P, vismatrix: bool, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        // output buffer
        let mut buffer = String::new();

        // write header
        if !vismatrix {
            if self.symmetric == Sym::No {
                writeln!(&mut buffer, "%%MatrixMarket matrix coordinate complex general").unwrap();
            } else {
                writeln!(&mut buffer, "%%MatrixMarket matrix coordinate complex symmetric").unwrap();
            }
        }

        // compute the number of non-zeros to be written
        let nnz = if vismatrix && (self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper) {
            // will mirror off-diagonal elements
            let mut count = 0;
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij.re) > tol || f64::abs(aij.im) > tol {
                        count += 1;
                        if i != j {
                            count += 1;
                        }
                    }
                }
            }
            count
        } else if !vismatrix && self.symmetric == Sym::YesFull {
            // will consider the lower-triangle only
            let mut count = 0;
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij.re) > tol || f64::abs(aij.im) > tol {
                        if i >= j {
                            count += 1;
                        }
                    }
                }
            }
            count
        } else {
            // determine the number of non-zeros
            let mut count = 0;
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let aij = self.values[p as usize];
                    if f64::abs(aij.re) > tol || f64::abs(aij.im) > tol {
                        count += 1;
                    }
                }
            }
            count
        };

        // write dimensions
        writeln!(&mut buffer, "{} {} {}", self.nrow, self.ncol, nnz).unwrap();

        // write data
        if vismatrix {
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij.re) > tol || f64::abs(aij.im) > tol {
                        writeln!(&mut buffer, "{} {} {:?}", i, j, aij.norm()).unwrap();
                        if self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper {
                            if i != j {
                                // mirror off-diagonal elements
                                writeln!(&mut buffer, "{} {} {:?}", j, i, aij.norm()).unwrap();
                            }
                        }
                    }
                }
            }
        } else {
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let aij = self.values[p as usize];
                    if f64::abs(aij.re) > tol || f64::abs(aij.im) > tol {
                        match self.symmetric {
                            Sym::No => writeln!(&mut buffer, "{} {} {:?} {:?}", i + 1, j + 1, aij.re, aij.im).unwrap(),
                            Sym::YesLower => writeln!(&mut buffer, "{} {} {:?} {:?}", i + 1, j + 1, aij.re, aij.im).unwrap(),
                            Sym::YesUpper => writeln!(&mut buffer, "{} {} {:?} {:?}", j + 1, i + 1, aij.re, aij.im).unwrap(),
                            Sym::YesFull => {
                                if i >= j {
                                    // consider the lower-triangle only
                                    writeln!(&mut buffer, "{} {} {:?} {:?}", i + 1, j + 1, aij.re, aij.im).unwrap()
                                }
                            }
                        }
                    }
                }
            }
        }

        // create directory
        let path = Path::new(full_path);
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).map_err(|_| "cannot create directory")?;
        }

        // write file
        let mut file = File::create(path).map_err(|_| "cannot create file")?;
        file.write_all(buffer.as_bytes()).map_err(|_| "cannot write file")?;

        // force sync
        file.sync_all().map_err(|_| "cannot sync file")?;
        Ok(())
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Samples;
    use russell_lab::{Matrix, mat_approx_eq};

    #[test]
    fn csc_write_matrix_market_works() {
        //  2  3  .  .  .
        //  3  .  4  .  6
        //  . -1 -3  2  .
        //  .  .  1  .  .
        //  .  4  2  .  1
        let (_, csc, _, _) = Samples::umfpack_unsymmetric_5x5();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(
            contents,
            "%%MatrixMarket matrix coordinate real general\n\
             5 5 12\n\
             1 1 2.0\n\
             2 1 3.0\n\
             1 2 3.0\n\
             3 2 -1.0\n\
             5 2 4.0\n\
             2 3 4.0\n\
             3 3 -3.0\n\
             4 3 1.0\n\
             5 3 2.0\n\
             3 4 2.0\n\
             2 5 6.0\n\
             5 5 1.0\n"
        );
    }

    #[test]
    fn csc_write_matrix_market_sym_works() {
        let correct = "%%MatrixMarket matrix coordinate real symmetric\n\
                       3 3 5\n\
                       1 1 2.0\n\
                       2 1 -1.0\n\
                       2 2 2.0\n\
                       3 2 -1.0\n\
                       3 3 2.0\n";
        //  2  -1              2     sym
        // -1   2  -1    =>   -1   2
        //     -1   2             -1   2
        let (_, csc, _, _) = Samples::positive_definite_3x3_lower();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc_sym_lower.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
        //  2  -1              2  -1
        // -1   2  -1    =>        2  -1
        //     -1   2          sym     2
        let (_, csc, _, _) = Samples::positive_definite_3x3_upper();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc_sym_upper.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
        //  2  -1
        // -1   2  -1
        //     -1   2
        let (_, csc, _, _) = Samples::positive_definite_3x3_full();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc_sym_full.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
    }

    #[test]
    fn csc_write_matrix_market_works_vismatrix() {
        //  2  3  .  .  .
        //  3  .  4  .  6
        //  . -1 -3  2  .
        //  .  .  1  .  .
        //  .  4  2  .  1
        let (_, csc, _, _) = Samples::umfpack_unsymmetric_5x5();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(
            contents,
            "5 5 12\n\
             0 0 2.0\n\
             1 0 3.0\n\
             0 1 3.0\n\
             2 1 -1.0\n\
             4 1 4.0\n\
             1 2 4.0\n\
             2 2 -3.0\n\
             3 2 1.0\n\
             4 2 2.0\n\
             2 3 2.0\n\
             1 4 6.0\n\
             4 4 1.0\n"
        );
    }

    #[test]
    fn csc_write_matrix_market_sym_works_vismatrix() {
        let correct = "3 3 7\n\
                       0 0 2.0\n\
                       1 0 -1.0\n\
                       0 1 -1.0\n\
                       1 1 2.0\n\
                       2 1 -1.0\n\
                       1 2 -1.0\n\
                       2 2 2.0\n";
        let correct_upper = "3 3 7\n\
                             0 0 2.0\n\
                             0 1 -1.0\n\
                             1 0 -1.0\n\
                             1 1 2.0\n\
                             1 2 -1.0\n\
                             2 1 -1.0\n\
                             2 2 2.0\n";
        //  2  -1              2     sym
        // -1   2  -1    =>   -1   2
        //     -1   2             -1   2
        let (_, csc, _, _) = Samples::positive_definite_3x3_lower();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc_sym_lower.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
        //  2  -1              2  -1
        // -1   2  -1    =>        2  -1
        //     -1   2          sym     2
        let (_, csc, _, _) = Samples::positive_definite_3x3_upper();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc_sym_upper.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct_upper);
        //  2  -1
        // -1   2  -1
        //     -1   2
        let (_, csc, _, _) = Samples::positive_definite_3x3_full();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_csc_sym_full.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
    }

    #[test]
    fn complex_csc_write_matrix_market_works() {
        // 4+4i    .     2+2i
        //  .      1     3+3i
        //  .     5+5i   1+1i
        //  1      .      .
        let (_, csc, _, _) = Samples::complex_rectangular_4x3();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(
            contents,
            "%%MatrixMarket matrix coordinate complex general\n\
             4 3 7\n\
             1 1 4.0 4.0\n\
             4 1 1.0 0.0\n\
             2 2 1.0 0.0\n\
             3 2 5.0 5.0\n\
             1 3 2.0 2.0\n\
             2 3 3.0 3.0\n\
             3 3 1.0 1.0\n"
        );
    }

    #[test]
    fn complex_csc_write_matrix_market_sym_works() {
        let correct = "%%MatrixMarket matrix coordinate complex symmetric\n\
                       3 3 5\n\
                       1 1 2.0 1.0\n\
                       2 1 -1.0 -1.0\n\
                       2 2 2.0 2.0\n\
                       3 2 -1.0 1.0\n\
                       3 3 2.0 -1.0\n";
        //  2+1i  -1-1i                  2+1i          sym
        // -1-1i   2+2i  -1+1i     =>   -1-1i   2+2i
        //        -1+1i   2-1i                 -1+1i   2-1i
        let (_, csc, _, _) = Samples::complex_symmetric_3x3_lower();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc_sym_lower.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
        //  2+1i  -1-1i                  2+1i  -1-1i
        // -1-1i   2+2i  -1+1i     =>           2+2i  -1+1i
        //        -1+1i   2-1i           sym           2-1i
        let (_, csc, _, _) = Samples::complex_symmetric_3x3_upper();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc_sym_upper.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
        //  2+1i  -1-1i
        // -1-1i   2+2i  -1+1i
        //        -1+1i   2-1i
        let (_, csc, _, _) = Samples::complex_symmetric_3x3_full();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc_sym_full.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).map_err(|_| "cannot open file").unwrap();
        assert_eq!(contents, correct);
    }

    #[test]
    fn complex_csc_write_matrix_market_works_vismatrix() {
        // 4+4i    .     2+2i
        //  .      1     3+3i
        //  .     5+5i   1+1i
        //  1      .      .
        let (_, csc, _, _) = Samples::complex_rectangular_4x3();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let correct = &[
            [4.0, 3.0, 7.0],
            [0.0, 0.0, 5.656854249492381],
            [3.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 7.0710678118654755],
            [0.0, 2.0, 2.8284271247461903],
            [1.0, 2.0, 4.242640687119285],
            [2.0, 2.0, 1.4142135623730951],
        ];
        let res = Matrix::from_text_file(full_path).unwrap();
        mat_approx_eq(&res, correct, 1e-15);
    }

    #[test]
    fn complex_csc_write_matrix_market_sym_works_vismatrix() {
        let correct = &[
            [3.0, 3.0, 7.0],
            [0.0, 0.0, 2.23606797749979],
            [1.0, 0.0, 1.4142135623730951],
            [0.0, 1.0, 1.4142135623730951],
            [1.0, 1.0, 2.8284271247461903],
            [2.0, 1.0, 1.4142135623730951],
            [1.0, 2.0, 1.4142135623730951],
            [2.0, 2.0, 2.23606797749979],
        ];
        let correct_upper = &[
            [3.0, 3.0, 7.0],
            [0.0, 0.0, 2.23606797749979],
            [0.0, 1.0, 1.4142135623730951],
            [1.0, 0.0, 1.4142135623730951],
            [1.0, 1.0, 2.8284271247461903],
            [1.0, 2.0, 1.4142135623730951],
            [2.0, 1.0, 1.4142135623730951],
            [2.0, 2.0, 2.23606797749979],
        ];
        //  2+1i  -1-1i                  2+1i          sym
        // -1-1i   2+2i  -1+1i     =>   -1-1i   2+2i
        //        -1+1i   2-1i                 -1+1i   2-1i
        let (_, csc, _, _) = Samples::complex_symmetric_3x3_lower();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc_sym_lower.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let res = Matrix::from_text_file(full_path).unwrap();
        mat_approx_eq(&res, correct, 1e-15);
        //  2+1i  -1-1i                  2+1i  -1-1i
        // -1-1i   2+2i  -1+1i     =>           2+2i  -1+1i
        //        -1+1i   2-1i           sym           2-1i
        let (_, csc, _, _) = Samples::complex_symmetric_3x3_upper();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc_sym_upper.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let res = Matrix::from_text_file(full_path).unwrap();
        mat_approx_eq(&res, correct_upper, 1e-15);
        //  2+1i  -1-1i
        // -1-1i   2+2i  -1+1i
        //        -1+1i   2-1i
        let (_, csc, _, _) = Samples::complex_symmetric_3x3_full();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_csc_sym_full.smat";
        csc.write_matrix_market(full_path, true, 1e-16).unwrap();
        let res = Matrix::from_text_file(full_path).unwrap();
        mat_approx_eq(&res, correct, 1e-15);
    }

    #[test]
    fn complex_csc_write_matrix_market_keeps_purely_imaginary_and_drops_zeros() {
        use crate::ComplexCscMatrix;
        use russell_lab::cpx;
        let col_pointers = vec![0, 2, 4];
        let row_indices = vec![0, 1, 0, 1];
        let values = vec![
            cpx!(0.0, 2.5),  // purely imaginary: must be written
            cpx!(0.0, 0.0),  // zero: must be dropped
            cpx!(3.0, 0.0),  // purely real: must be written
            cpx!(0.0, -4.0), // purely imaginary: must be written
        ];
        let csc = ComplexCscMatrix::new(2, 2, col_pointers, row_indices, values, Sym::No).unwrap();
        let full_path = "/tmp/russell_sparse/test_write_matrix_market_complex_pure_imag.mtx";
        csc.write_matrix_market(full_path, false, 1e-16).unwrap();
        let contents = fs::read_to_string(full_path).unwrap();
        assert_eq!(
            contents,
            "%%MatrixMarket matrix coordinate complex general\n\
             2 2 3\n\
             1 1 0.0 2.5\n\
             1 2 3.0 0.0\n\
             2 2 0.0 -4.0\n"
        );
    }
}
