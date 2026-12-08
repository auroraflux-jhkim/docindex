/// Per-vector scalar quantization: f32 → i8 (unsigned-shifted)
/// encode: i8_val = ((x - min) / scale).round() as u8 reinterpret as i8
/// decode: x = min + (i8_val as u8 as f32) * scale
pub fn sq_encode(vec: &[f32]) -> (Vec<i8>, f32, f32) {
    let min = vec.iter().copied().fold(f32::MAX, f32::min);
    let max = vec.iter().copied().fold(f32::MIN, f32::max);
    let scale = if (max - min).abs() < 1e-10 {
        1.0
    } else {
        (max - min) / 255.0
    };
    let quantized: Vec<i8> = vec
        .iter()
        .map(|&v| {
            let u = ((v - min) / scale).round().clamp(0.0, 255.0) as u8;
            u as i8 // reinterpret bits
        })
        .collect();
    (quantized, min, scale)
}

pub fn sq_decode(quant: &[i8], min: f32, scale: f32) -> Vec<f32> {
    quant
        .iter()
        .map(|&q| min + (q as u8 as f32) * scale)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm_a < 1e-10 || norm_b < 1e-10 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }

    #[test]
    fn test_sq_encode_decode_roundtrip() {
        // 1000-dimensional pseudo-random vector (deterministic pattern)
        let original: Vec<f32> = (0..1000)
            .map(|i| {
                let x = i as f32 * 0.001_337;
                x.sin() * 2.0 + (i as f32 * 0.000_7).cos()
            })
            .collect();

        let (quant, min, scale) = sq_encode(&original);
        let decoded = sq_decode(&quant, min, scale);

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
        let (quant, min, scale) = sq_encode(&zero_vec);
        let decoded = sq_decode(&quant, min, scale);

        assert_eq!(decoded.len(), zero_vec.len());
        for &v in &decoded {
            assert!(v.abs() < 1e-6, "decoded value {v} should be near zero");
        }
    }

    #[test]
    fn test_sq_constant_vector() {
        // All values identical — scale=0 edge case
        let value = std::f32::consts::PI;
        let const_vec = vec![value; 128];
        let (quant, min, scale) = sq_encode(&const_vec);

        // Should clamp to 1.0 instead of 0.0
        assert!(scale > 0.0, "scale should be > 0 for constant vector");

        let decoded = sq_decode(&quant, min, scale);
        assert_eq!(decoded.len(), const_vec.len());
        // All quantized values are 0 (equal to min, so u8 = 0)
        for &q in &quant {
            assert_eq!(
                q as u8, 0,
                "quantized value should be 0 for constant vector"
            );
        }
        // Decoded values should be close to min
        for &v in &decoded {
            assert!(
                (v - value).abs() < 1e-5,
                "decoded value {v} should be near {value}"
            );
        }
    }
}
