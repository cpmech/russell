use super::Matrix;
use crate::StrError;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Renders the non-zero pattern of a dense matrix to a pure-Rust RGB PNG image
///
/// Each entry with `|a_ij| > tol` is drawn on a white background with a smooth
/// value-mapped colormap (deep plum → crimson → ochre → steel blue) and a subtle
/// gray frame. Small and medium matrices (`max(nrow, ncol) <= 512`) are drawn with
/// anti-aliased circles; larger matrices are binned onto a ~600 px canvas.
///
/// # Input
///
/// * `full_path` -- output file path (`String`, `&str`, or `Path`), typically ending in `.png`.
/// * `a` -- the matrix to visualize (must have `nrow > 0` and `ncol > 0`).
/// * `tol` -- non-negative threshold; entries with `|a_ij| <= tol` (or non-finite) are treated as zero.
///
/// # Examples
///
/// ```
/// use russell_lab::{mat_render_png, Matrix, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let a = Matrix::from(&[
///         [1.0, 0.0, 2.0],
///         [0.0, 3.0, 0.0],
///         [4.0, 0.0, 5.0],
///     ]);
///     mat_render_png("/tmp/russell_lab/doc_mat_render_png.png", &a, 1e-15)?;
///     Ok(())
/// }
/// ```
pub fn mat_render_png<P>(full_path: &P, a: &Matrix, tol: f64) -> Result<(), StrError>
where
    P: AsRef<OsStr> + ?Sized,
{
    if tol < 0.0 || !tol.is_finite() {
        return Err("tol must be finite and ≥ 0");
    }
    let (nrow, ncol) = a.dims();
    if nrow == 0 || ncol == 0 {
        return Err("matrix must have positive dimensions");
    }

    // Find finite non-zero value range for color mapping
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for i in 0..nrow {
        for j in 0..ncol {
            let v = a.get(i, j);
            if v.is_finite() && v.abs() > tol {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
        }
    }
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

        // Draw anti-aliased colored circle per non-zero entry
        let radius = 0.44 * (cell as f64);
        for i in 0..nrow {
            let cy = (pad + i * cell) as f64 + 0.5 * (cell as f64);
            for j in 0..ncol {
                let v = a.get(i, j);
                if !v.is_finite() || v.abs() <= tol {
                    continue;
                }
                let cx = (pad + j * cell) as f64 + 0.5 * (cell as f64);
                let t = if vmax > vmin { ((v - vmin) / span).clamp(0.0, 1.0) } else { 0.5 };
                draw_disk(&mut rgb, width, height, cx, cy, radius, value_colormap(t));
            }
        }
        (grid_w, grid_h, width, height, rgb)
    } else {
        // Large-matrix binned rendering onto a ~600 px grid
        let target = 600.0;
        let scale = target / (max_dim as f64);
        let grid_w = ((ncol as f64) * scale).round().max(1.0) as usize;
        let grid_h = ((nrow as f64) * scale).round().max(1.0) as usize;
        let width = grid_w + 2 * pad;
        let height = grid_h + 2 * pad;
        let mut rgb = vec![255u8; width * height * 3];

        for i in 0..nrow {
            let py = pad + (((i as f64) + 0.5) * (grid_h as f64) / (nrow as f64)).floor().min((grid_h - 1) as f64) as usize;
            for j in 0..ncol {
                let v = a.get(i, j);
                if !v.is_finite() || v.abs() <= tol {
                    continue;
                }
                let px = pad + (((j as f64) + 0.5) * (grid_w as f64) / (ncol as f64)).floor().min((grid_w - 1) as f64) as usize;
                let t = if vmax > vmin { ((v - vmin) / span).clamp(0.0, 1.0) } else { 0.5 };
                set_pixel(&mut rgb, width, px, py, value_colormap(t));
            }
        }
        (grid_w, grid_h, width, height, rgb)
    };

    // Draw subtle light-gray frame around the matrix region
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

    // Build filtered scanlines (filter byte 0 = None per row)
    let row_bytes = (width as usize) * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0u8);
        let start = y * row_bytes;
        raw.extend_from_slice(&rgb[start..start + row_bytes]);
    }

    // Wrap raw scanlines in an uncompressed zlib stream (RFC 1950 + stored DEFLATE blocks)
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: DEFLATE, 32K window
    zlib.push(0x01); // FLG: no dict, check bits (0x7801 % 31 == 0)
    let mut offset = 0usize;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let is_final = if offset + len == raw.len() { 1u8 } else { 0u8 };
        zlib.push(is_final); // BFINAL | BTYPE=00 (stored)
        let len_u16 = len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    // Assemble PNG file: signature + IHDR + IDAT + IEND
    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type = Truecolor RGB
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

    #[test]
    fn mat_render_png_captures_errors() {
        let a = Matrix::from(&[[1.0, 2.0], [3.0, 4.0]]);
        assert_eq!(
            mat_render_png("/tmp/russell_lab/err.png", &a, -1.0).err(),
            Some("tol must be finite and ≥ 0")
        );
        assert_eq!(
            mat_render_png("/tmp/russell_lab/err.png", &a, f64::NAN).err(),
            Some("tol must be finite and ≥ 0")
        );
        let empty = Matrix::new(0, 2);
        assert_eq!(
            mat_render_png("/tmp/russell_lab/err.png", &empty, 0.0).err(),
            Some("matrix must have positive dimensions")
        );
        let empty2 = Matrix::new(2, 0);
        assert_eq!(
            mat_render_png("/tmp/russell_lab/err.png", &empty2, 0.0).err(),
            Some("matrix must have positive dimensions")
        );
    }

    #[test]
    fn mat_render_png_writes_valid_png_small_medium_and_large() {
        // Small matrix with constant non-zero values (vmin == vmax branch) and zero entries
        let mut small = Matrix::new(4, 4);
        small.set(0, 0, 5.0);
        small.set(3, 3, 5.0);
        let p_small = "/tmp/russell_lab/test_mat_render_small.png";
        mat_render_png(p_small, &small, 1e-15).unwrap();
        let bytes = fs::read(p_small).unwrap();
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&bytes[12..16], b"IHDR");
        let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        assert_eq!((w, h), (4 * 48 + 40, 4 * 48 + 40));

        // Medium matrix (varying values + NaN safely ignored)
        let mut med = Matrix::new(70, 70);
        for i in 0..70 {
            med.set(i, i, (i as f64) + 1.0);
        }
        med.set(0, 1, f64::NAN);
        let p_med = "/tmp/russell_lab/test_mat_render_medium.png";
        mat_render_png(p_med, &med, 0.0).unwrap();
        let bytes_med = fs::read(p_med).unwrap();
        assert_eq!(&bytes_med[0..8], b"\x89PNG\r\n\x1a\n");

        // Large matrix (> 512 triggers binned ~600 px path)
        let mut large = Matrix::new(520, 520);
        for i in 0..520 {
            large.set(i, i, (i as f64) + 1.0);
        }
        let p_large = "/tmp/russell_lab/test_mat_render_large.png";
        mat_render_png(p_large, &large, 0.0).unwrap();
        let bytes_large = fs::read(p_large).unwrap();
        assert_eq!(&bytes_large[0..8], b"\x89PNG\r\n\x1a\n");
        let wl = u32::from_be_bytes(bytes_large[16..20].try_into().unwrap());
        let hl = u32::from_be_bytes(bytes_large[20..24].try_into().unwrap());
        assert_eq!((wl, hl), (640, 640));

        // Large matrix with uniform non-zero value
        let mut large_const = Matrix::new(520, 520);
        large_const.set(0, 0, 1.0);
        let p_large_const = "/tmp/russell_lab/test_mat_render_large_const.png";
        mat_render_png(p_large_const, &large_const, 0.0).unwrap();
        assert_eq!(&fs::read(p_large_const).unwrap()[0..8], b"\x89PNG\r\n\x1a\n");
    }
}
