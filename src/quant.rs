//! Per-vector 8-bit scalar quantization (`f32` <-> `u8`) for compact vector storage.
//!
//! Each vector is mapped linearly onto `[0, 255]` using its own `(min, scale)` parameters,
//! reducing on-disk storage by ~4x compared to raw `f32` while preserving cosine similarity
//! above `0.999` on typical embedding vectors.

/// Result of per-vector 8-bit scalar quantization.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedVector {
    /// Quantized unsigned 8-bit coordinates in `[0, 255]`.
    pub data: Vec<u8>,
    /// Minimum coordinate value of the original vector.
    pub min: f32,
    /// Per-step scale factor (`(max - min) / 255.0`, clamped to `1.0` for constant vectors).
    pub scale: f32,
}

/// Encodes an `f32` slice into a [`QuantizedVector`].
///
/// # Examples
///
/// ```
/// use docindex::quant::{sq_decode, sq_encode};
///
/// let original = vec![-1.0_f32, 0.0, 0.5, 1.0];
/// let q = sq_encode(&original);
/// let decoded = sq_decode(&q.data, q.min, q.scale);
/// assert_eq!(decoded.len(), original.len());
/// assert!((decoded[0] - original[0]).abs() < 1e-2);
/// assert!((decoded[3] - original[3]).abs() < 1e-2);
/// ```
pub fn sq_encode(vec: &[f32]) -> QuantizedVector {
    let mut data = Vec::with_capacity(vec.len());
    let (min, scale) = sq_encode_into(vec, &mut data);
    QuantizedVector { data, min, scale }
}

/// Encodes `vec` into `out` (clearing `out` first) and returns `(min, scale)`.
///
/// Reusing `out` across many vectors avoids per-vector heap allocations.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn sq_encode_into(vec: &[f32], out: &mut Vec<u8>) -> (f32, f32) {
    out.clear();
    if vec.is_empty() {
        return (0.0, 1.0);
    }

    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &v in vec {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }

    let range = max - min;
    let scale = if range.abs() < 1e-10 {
        1.0
    } else {
        range / 255.0
    };
    let inv_scale = 1.0 / scale;

    out.extend(vec.iter().map(|&v| {
        // Clamped to [0.0, 255.0], so casting to u8 is exact and non-negative.
        ((v - min) * inv_scale).round().clamp(0.0, 255.0) as u8
    }));

    (min, scale)
}

/// Decodes a quantized `u8` vector back to `f32` values.
pub fn sq_decode(quant: &[u8], min: f32, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(quant.len());
    sq_decode_into(quant, min, scale, &mut out);
    out
}

/// Appends decoded `f32` values from `quant` directly into `out`.
#[inline]
pub fn sq_decode_into(quant: &[u8], min: f32, scale: f32, out: &mut Vec<f32>) {
    out.extend(quant.iter().map(|&q| min + f32::from(q) * scale));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::search::cosine_similarity;

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_sq_encode_decode_roundtrip() {
        let original: Vec<f32> = (0..1000)
            .map(|i| {
                let x = i as f32 * 0.001_337;
                x.sin() * 2.0 + (i as f32 * 0.000_7).cos()
            })
            .collect();

        let q = sq_encode(&original);
        let decoded = sq_decode(&q.data, q.min, q.scale);

        assert_eq!(decoded.len(), original.len());

        let sim = cosine_similarity(&original, &decoded);
        assert!(
            sim >= 0.999,
            "cosine similarity {sim:.6} < 0.999 — roundtrip quality too low"
        );
    }

    #[test]
    fn test_sq_zero_vector() {
        let zero_vec = vec![0.0f32; 64];
        let q = sq_encode(&zero_vec);
        let decoded = sq_decode(&q.data, q.min, q.scale);

        assert_eq!(decoded.len(), zero_vec.len());
        for &v in &decoded {
            assert!(v.abs() < 1e-6, "decoded value {v} should be near zero");
        }
    }

    #[test]
    fn test_sq_constant_vector() {
        let value = std::f32::consts::PI;
        let const_vec = vec![value; 128];
        let q = sq_encode(&const_vec);

        assert!(q.scale > 0.0, "scale should be > 0 for constant vector");

        let decoded = sq_decode(&q.data, q.min, q.scale);
        assert_eq!(decoded.len(), const_vec.len());
        for &b in &q.data {
            assert_eq!(b, 0, "quantized value should be 0 for constant vector");
        }
        for &v in &decoded {
            assert!(
                (v - value).abs() < 1e-5,
                "decoded value {v} should be near {value}"
            );
        }
    }

    #[test]
    fn test_sq_empty_vector() {
        let q = sq_encode(&[]);
        assert!(q.data.is_empty());
        assert_eq!(q.min, 0.0);
        assert_eq!(q.scale, 1.0);
        assert!(sq_decode(&q.data, q.min, q.scale).is_empty());
    }
}
