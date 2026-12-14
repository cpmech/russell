use super::{ComplexCooMatrix, ComplexCscMatrix, ComplexCsrMatrix, CooMatrix, CscMatrix, CsrMatrix, Sym};
use crate::StrError;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

impl CscMatrix {
    /// Renders the sparsity pattern of this CSC matrix to a pure-Rust RGB PNG image
    ///
    /// Each entry with `|a_ij| > tol` is drawn on a white background with a smooth
    /// value-mapped colormap (deep plum → crimson → ochre → steel blue) and a subtle
    /// gray frame. For triangular symmetric storage (`Sym::YesLower` or `Sym::YesUpper`),
    /// off-diagonal entries are mirrored so the full symmetric pattern is displayed.
    /// Small and medium matrices (`max(nrow, ncol) <= 512`) are drawn with anti-aliased
    /// circles; larger matrices are binned onto a ~600 px canvas in `O(nnz)` time and memory.
    ///
    /// # Input
    ///
    /// * `full_path` -- output file path (`String`, `&str`, or `Path`), typically ending in `.png`.
    /// * `tol` -- non-negative threshold; entries with `|a_ij| <= tol` (or non-finite) are treated as zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_sparse::{Samples, StrError};
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let (_, csc, _, _) = Samples::umfpack_unsymmetric_5x5();
    ///     csc.render_png("/tmp/russell_sparse/doc_csc_render_png.png", 1e-15)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn render_png<P>(&self, full_path: &P, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        let mirror = self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper;
        render_sparse_entries(full_path, self.nrow, self.ncol, tol, mirror, |visit| {
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let v = self.values[p as usize];
                    if v.is_finite() && v.abs() > tol {
                        visit(i, j, v);
                    }
                }
            }
        })
    }
}

impl ComplexCscMatrix {
    /// Renders the sparsity pattern of this complex CSC matrix to a pure-Rust RGB PNG image
    ///
    /// Entries with `|z_ij| > tol` are colored by their magnitude `|z_ij|` on a white
    /// background. For triangular symmetric storage (`Sym::YesLower` or `Sym::YesUpper`),
    /// off-diagonal entries are mirrored so the full symmetric pattern is displayed.
    ///
    /// # Input
    ///
    /// * `full_path` -- output file path (`String`, `&str`, or `Path`), typically ending in `.png`.
    /// * `tol` -- non-negative threshold; entries with `|z_ij| <= tol` (or non-finite) are treated as zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_sparse::{Samples, StrError};
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let (_, csc, _, _) = Samples::complex_rectangular_4x3();
    ///     csc.render_png("/tmp/russell_sparse/doc_complex_csc_render_png.png", 1e-15)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn render_png<P>(&self, full_path: &P, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        let mirror = self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper;
        render_sparse_entries(full_path, self.nrow, self.ncol, tol, mirror, |visit| {
            for j in 0..self.ncol {
                for p in self.col_pointers[j]..self.col_pointers[j + 1] {
                    let i = self.row_indices[p as usize] as usize;
                    let z = self.values[p as usize];
                    let mag = z.norm();
                    if mag.is_finite() && mag > tol {
                        visit(i, j, mag);
                    }
                }
            }
        })
    }
}

impl CsrMatrix {
    /// Renders the sparsity pattern of this CSR matrix to a pure-Rust RGB PNG image
    ///
    /// See [`CscMatrix::render_png`] for details on color mapping, mirroring, and sizing.
    pub fn render_png<P>(&self, full_path: &P, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        let mirror = self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper;
        render_sparse_entries(full_path, self.nrow, self.ncol, tol, mirror, |visit| {
            for i in 0..self.nrow {
                for p in self.row_pointers[i]..self.row_pointers[i + 1] {
                    let j = self.col_indices[p as usize] as usize;
                    let v = self.values[p as usize];
                    if v.is_finite() && v.abs() > tol {
                        visit(i, j, v);
                    }
                }
            }
        })
    }
}

impl ComplexCsrMatrix {
    /// Renders the sparsity pattern of this complex CSR matrix to a pure-Rust RGB PNG image
    ///
    /// See [`ComplexCscMatrix::render_png`] for details on color mapping, mirroring, and sizing.
    pub fn render_png<P>(&self, full_path: &P, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        let mirror = self.symmetric == Sym::YesLower || self.symmetric == Sym::YesUpper;
        render_sparse_entries(full_path, self.nrow, self.ncol, tol, mirror, |visit| {
            for i in 0..self.nrow {
                for p in self.row_pointers[i]..self.row_pointers[i + 1] {
                    let j = self.col_indices[p as usize] as usize;
                    let z = self.values[p as usize];
                    let mag = z.norm();
                    if mag.is_finite() && mag > tol {
                        visit(i, j, mag);
                    }
                }
            }
        })
    }
}

impl CooMatrix {
    /// Renders the sparsity pattern of this COO matrix to a pure-Rust RGB PNG image
    ///
    /// Converts to [`CscMatrix`] first so duplicate entries are summed before thresholding
    /// and coloring. See [`CscMatrix::render_png`] for details.
    pub fn render_png<P>(&self, full_path: &P, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        let csc = CscMatrix::from_coo(self)?;
        csc.render_png(full_path, tol)
    }
}

impl ComplexCooMatrix {
    /// Renders the sparsity pattern of this complex COO matrix to a pure-Rust RGB PNG image
    ///
    /// Converts to [`ComplexCscMatrix`] first so duplicate entries are summed before thresholding
    /// and coloring. See [`ComplexCscMatrix::render_png`] for details.
    pub fn render_png<P>(&self, full_path: &P, tol: f64) -> Result<(), StrError>
    where
        P: AsRef<OsStr> + ?Sized,
    {
        let csc = ComplexCscMatrix::from_coo(self)?;
        csc.render_png(full_path, tol)
    }
}

fn render_sparse_entries<P, F>(full_path: &P, nrow: usize, ncol: usize, tol: f64, mirror: bool, for_each: F) -> Result<(), StrError>
where
    P: AsRef<OsStr> + ?Sized,
    F: Fn(&mut dyn FnMut(usize, usize, f64)),
{
    if tol < 0.0 || !tol.is_finite() {
        return Err("tol must be finite and ≥ 0");
    }
    if nrow == 0 || ncol == 0 {
        return Err("matrix must have positive dimensions");
    }

    // Pass 1: find finite value range for color mapping
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for_each(&mut |_i, _j, v| {
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    });
    let span = if vmax > vmin { vmax - vmin } else { 1.0 };

    let max_dim = nrow.max(ncol);
    let pad = 20usize;

    let (grid_w, grid_h, width, height, mut rgb) = if max_dim <= 512 {
        let cell = choose_cell_size(max_dim);
        let grid_w = ncol * cell;
        let grid_h = nrow * cell;
        let width = grid_w + 2 * pad;
        let height = grid_h + 2 * pad;
        let mut rgb = vec![255u8; width * height * 3];

        // Pass 2: draw anti-aliased colored circle per non-zero entry
        let radius = 0.44 * (cell as f64);
        for_each(&mut |i, j, v| {
            let t = if vmax > vmin { ((v - vmin) / span).clamp(0.0, 1.0) } else { 0.5 };
            let color = value_colormap(t);
            let cx = (pad + j * cell) as f64 + 0.5 * (cell as f64);
            let cy = (pad + i * cell) as f64 + 0.5 * (cell as f64);
            draw_disk(&mut rgb, width, height, cx, cy, radius, color);
            if mirror && i != j {
                let cx_m = (pad + i * cell) as f64 + 0.5 * (cell as f64);
                let cy_m = (pad + j * cell) as f64 + 0.5 * (cell as f64);
                draw_disk(&mut rgb, width, height, cx_m, cy_m, radius, color);
            }
        });
        (grid_w, grid_h, width, height, rgb)
    } else {
        // Large-matrix binned rendering onto a ~600 px grid in O(nnz)
        let target = 600.0;
        let scale = target / (max_dim as f64);
        let grid_w = ((ncol as f64) * scale).round().max(1.0) as usize;
        let grid_h = ((nrow as f64) * scale).round().max(1.0) as usize;
        let width = grid_w + 2 * pad;
        let height = grid_h + 2 * pad;
        let mut rgb = vec![255u8; width * height * 3];

        let map_px = |idx: usize, dim: usize, grid: usize| -> usize {
            pad + (((idx as f64) + 0.5) * (grid as f64) / (dim as f64)).floor().min((grid - 1) as f64) as usize
        };

        for_each(&mut |i, j, v| {
            let t = if vmax > vmin { ((v - vmin) / span).clamp(0.0, 1.0) } else { 0.5 };
            let color = value_colormap(t);
            let px = map_px(j, ncol, grid_w);
            let py = map_px(i, nrow, grid_h);
            set_pixel(&mut rgb, width, px, py, color);
            if mirror && i != j {
                let px_m = map_px(i, ncol, grid_w);
                let py_m = map_px(j, nrow, grid_h);
                set_pixel(&mut rgb, width, px_m, py_m, color);
            }
        });
        (grid_w, grid_h, width, height, rgb)
    };

    draw_frame(&mut rgb, width, pad - 4, pad - 4, pad + grid_w + 3, pad + grid_h + 3, [160, 165, 175]);

    write_rgb_png(Path::new(full_path), width as u32, height as u32, &rgb)
}

fn choose_cell_size(max_dim: usize) -> usize {
    if max_dim <= 8 {
        48
    } else if max_dim <= 64 {
        (516 / max_dim).clamp(8, 36)
    } else {
        (600 / max_dim).max(2)
    }
}

/// Smooth 4-stop colormap from deep plum through crimson and warm ochre to steel blue.
fn value_colormap(t: f64) -> [u8; 3] {
    const STOPS: [[f64; 3]; 4] = [
        [124.0, 45.0, 132.0], // deep plum
        [186.0, 62.0, 92.0],  // crimson
        [208.0, 138.0, 48.0], // warm ochre
        [47.0, 111.0, 159.0], // steel blue
    ];
    let scaled = t * (STOPS.len() - 1) as f64;
    let idx = (scaled.floor() as usize).min(STOPS.len() - 2);
    let frac = scaled - idx as f64;
    let a = STOPS[idx];
    let b = STOPS[idx + 1];
    [
        (a[0] + frac * (b[0] - a[0])).round() as u8,
        (a[1] + frac * (b[1] - a[1])).round() as u8,
        (a[2] + frac * (b[2] - a[2])).round() as u8,
    ]
}

fn set_pixel(rgb: &mut [u8], width: usize, x: usize, y: usize, color: [u8; 3]) {
    let idx = (y * width + x) * 3;
    rgb[idx] = color[0];
    rgb[idx + 1] = color[1];
    rgb[idx + 2] = color[2];
}

fn blend_pixel(rgb: &mut [u8], width: usize, x: usize, y: usize, color: [u8; 3], alpha: f64) {
    let idx = (y * width + x) * 3;
    let inv = 1.0 - alpha;
    for k in 0..3 {
        let out = alpha * (color[k] as f64) + inv * (rgb[idx + k] as f64);
        rgb[idx + k] = out.round().clamp(0.0, 255.0) as u8;
    }
}

fn draw_disk(rgb: &mut [u8], width: usize, height: usize, cx: f64, cy: f64, radius: f64, color: [u8; 3]) {
    let y_min = (cy - radius - 1.0).floor().max(0.0) as usize;
    let y_max = (cy + radius + 1.0).ceil().min((height - 1) as f64) as usize;
    let x_min = (cx - radius - 1.0).floor().max(0.0) as usize;
    let x_max = (cx + radius + 1.0).ceil().min((width - 1) as f64) as usize;
    for py in y_min..=y_max {
        let dy = (py as f64 + 0.5) - cy;
        for px in x_min..=x_max {
            let dx = (px as f64 + 0.5) - cx;
            let dist = dx.hypot(dy);
            let alpha = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if alpha > 0.0 {
                blend_pixel(rgb, width, px, py, color, alpha);
            }
        }
    }
}

fn draw_frame(rgb: &mut [u8], width: usize, x0: usize, y0: usize, x1: usize, y1: usize, color: [u8; 3]) {
    for x in x0..=x1 {
        set_pixel(rgb, width, x, y0, color);
        set_pixel(rgb, width, x, y1, color);
    }
    for y in y0..=y1 {
        set_pixel(rgb, width, x0, y, color);
        set_pixel(rgb, width, x1, y, color);
    }
}

/// Minimal pure-Rust RGB PNG writer (stored zlib blocks, RFC 1950 + PNG 1.2).
fn write_rgb_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), StrError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| "cannot create output directory")?;
        }
    }

    let row_bytes = (width as usize) * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0u8);
        let start = y * row_bytes;
        raw.extend_from_slice(&rgb[start..start + row_bytes]);
    }

    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let is_final = if offset + len == raw.len() { 1u8 } else { 0u8 };
        zlib.push(is_final);
        let len_u16 = len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);

    let mut file = File::create(path).map_err(|_| "cannot create PNG file")?;
    file.write_all(&out).map_err(|_| "cannot write PNG file")?;
    file.sync_all().map_err(|_| "cannot sync PNG file")?;
    Ok(())
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Samples;

    #[test]
    fn sparse_render_png_captures_errors() {
        let (_, csc, _, _) = Samples::umfpack_unsymmetric_5x5();
        assert_eq!(
            csc.render_png("/tmp/russell_sparse/err.png", -1.0).err(),
            Some("tol must be finite and ≥ 0")
        );
        assert_eq!(
            csc.render_png("/tmp/russell_sparse/err.png", f64::NAN).err(),
            Some("tol must be finite and ≥ 0")
        );
        assert_eq!(
            render_sparse_entries(&"/tmp/russell_sparse/err.png", 0, 5, 0.0, false, |_| {}).err(),
            Some("matrix must have positive dimensions")
        );
        assert_eq!(
            render_sparse_entries(&"/tmp/russell_sparse/err.png", 5, 0, 0.0, false, |_| {}).err(),
            Some("matrix must have positive dimensions")
        );
    }

    #[test]
    fn sparse_render_png_works_for_coo_csc_csr_real_and_complex() {
        let (coo, csc, csr, _) = Samples::positive_definite_3x3_lower();
        let p1 = "/tmp/russell_sparse/test_render_coo_sym.png";
        let p2 = "/tmp/russell_sparse/test_render_csc_sym.png";
        let p3 = "/tmp/russell_sparse/test_render_csr_sym.png";
        coo.render_png(p1, 1e-15).unwrap();
        csc.render_png(p2, 1e-15).unwrap();
        csr.render_png(p3, 1e-15).unwrap();
        let b1 = fs::read(p1).unwrap();
        let b2 = fs::read(p2).unwrap();
        let b3 = fs::read(p3).unwrap();
        assert_eq!(&b1[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(b1, b2);
        assert_eq!(b2, b3);

        let (ccoo, ccsc, ccsr, _) = Samples::complex_symmetric_3x3_lower();
        let pc1 = "/tmp/russell_sparse/test_render_complex_coo.png";
        let pc2 = "/tmp/russell_sparse/test_render_complex_csc.png";
        let pc3 = "/tmp/russell_sparse/test_render_complex_csr.png";
        ccoo.render_png(pc1, 1e-15).unwrap();
        ccsc.render_png(pc2, 1e-15).unwrap();
        ccsr.render_png(pc3, 1e-15).unwrap();
        assert_eq!(&fs::read(pc1).unwrap()[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(fs::read(pc1).unwrap(), fs::read(pc2).unwrap());
        assert_eq!(fs::read(pc2).unwrap(), fs::read(pc3).unwrap());
    }

    #[test]
    fn sparse_render_png_handles_medium_and_large_binned_matrices() {
        // Medium (70x70) with uniform value
        let mut coo_med = CooMatrix::new(70, 70, 70, Sym::No).unwrap();
        for i in 0..70 {
            coo_med.put(i, i, 2.0).unwrap();
        }
        let p_med = "/tmp/russell_sparse/test_render_med.png";
        coo_med.render_png(p_med, 0.0).unwrap();
        assert_eq!(&fs::read(p_med).unwrap()[0..8], b"\x89PNG\r\n\x1a\n");

        // Large (600x600 symmetric lower) exercises O(nnz) binned rendering + mirroring
        let mut coo_large = CooMatrix::new(600, 600, 1200, Sym::YesLower).unwrap();
        for i in 0..600 {
            coo_large.put(i, i, (i as f64) + 1.0).unwrap();
            if i + 1 < 600 {
                coo_large.put(i + 1, i, -1.0).unwrap();
            }
        }
        let p_large = "/tmp/russell_sparse/test_render_large.png";
        coo_large.render_png(p_large, 0.0).unwrap();
        let bytes = fs::read(p_large).unwrap();
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        assert_eq!((w, h), (640, 640));

        // Large with uniform value
        let mut coo_large_const = CooMatrix::new(600, 600, 2, Sym::YesLower).unwrap();
        coo_large_const.put(0, 0, 1.0).unwrap();
        coo_large_const.put(1, 0, 1.0).unwrap();
        let p_const = "/tmp/russell_sparse/test_render_large_const.png";
        coo_large_const.render_png(p_const, 0.0).unwrap();
        assert_eq!(&fs::read(p_const).unwrap()[0..8], b"\x89PNG\r\n\x1a\n");
    }
}
