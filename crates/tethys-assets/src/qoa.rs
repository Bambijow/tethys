//! Pure-Rust fixed-frame QOA (Quite OK Audio) runtime decoder and `O(1)` frame seeker
//! (`unsafe_code = "deny"`, zero external audio dependencies).
//!
//! All items in this module compile unconditionally under `--no-default-features` so standalone
//! runtime crates (such as `tethys-audio`) can decode preloaded QOA clips or seek directly to
//! individual 256-sample LMS frames in `O(1)` time for streaming long music tracks without
//! duplicating full decoded PCM buffers in memory.

use crate::cooked::MAX_RUNTIME_DECODED_AUDIO_SAMPLES;
use crate::error::{AssetError, AssetResult};

/// Official 4-byte QOA file magic (`b"qoaf"`).
pub const QOA_MAGIC: [u8; 4] = *b"qoaf";

/// Fixed QOA file header length (`8` bytes: `magic[4] + total_samples_per_ch: u32 BE`).
pub const QOA_HEADER_BYTES: usize = 8;

/// Fixed QOA frame header length (`8` bytes).
pub const QOA_FRAME_HEADER_BYTES: usize = 8;

/// Fixed number of samples encoded in a single 64-bit QOA slice (`20`).
pub const QOA_SLICE_LEN: usize = 20;

/// Fixed number of samples per channel in every full Tethys QOA frame (`256`), guaranteeing
/// constant frame byte size (`8 + 120 * channels`) for `O(1)` sample-accurate seeking.
pub const QOA_FRAME_SAMPLES: usize = 256;

/// Number of 64-bit QOA slices per channel in a full 256-sample frame (`ceil(256 / 20) = 13`).
pub const QOA_SLICES_PER_FULL_FRAME: usize = QOA_FRAME_SAMPLES.div_ceil(QOA_SLICE_LEN);

/// Maximum channel count supported by Tethys QOA streams (`8`).
pub(crate) const QOA_MAX_CHANNELS: u16 = 8;

/// Number of history / weight taps in the QOA LMS predictor (`4`).
pub(crate) const QOA_LMS_LEN: usize = 4;

/// Quantization lookup table shared with the `ingest` QOA encoder.
#[cfg_attr(not(feature = "ingest"), allow(dead_code))]
pub(crate) const QOA_QUANT_TAB: [u8; 17] = [7, 7, 7, 5, 5, 3, 3, 1, 0, 0, 2, 2, 4, 4, 6, 6, 6];

/// Fixed-point reciprocal table shared with the `ingest` QOA encoder.
#[cfg_attr(not(feature = "ingest"), allow(dead_code))]
pub(crate) const QOA_RECIPROCAL_TAB: [i32; 16] = [
    65536, 9363, 3121, 1457, 781, 475, 311, 216, 156, 117, 90, 71, 57, 47, 39, 32,
];

/// Dequantization lookup table shared between the runtime decoder and `ingest` encoder.
pub(crate) const QOA_DEQUANT_TAB: [[i32; 8]; 16] = [
    [1, -1, 3, -3, 5, -5, 7, -7],
    [5, -5, 18, -18, 32, -32, 49, -49],
    [16, -16, 53, -53, 95, -95, 147, -147],
    [34, -34, 113, -113, 203, -203, 315, -315],
    [63, -63, 210, -210, 378, -378, 588, -588],
    [104, -104, 345, -345, 621, -621, 966, -966],
    [158, -158, 528, -528, 950, -950, 1477, -1477],
    [228, -228, 760, -760, 1368, -1368, 2128, -2128],
    [316, -316, 1053, -1053, 1895, -1895, 2947, -2947],
    [422, -422, 1405, -1405, 2529, -2529, 3934, -3934],
    [548, -548, 1828, -1828, 3290, -3290, 5117, -5117],
    [696, -696, 2320, -2320, 4176, -4176, 6496, -6496],
    [868, -868, 2893, -2893, 5207, -5207, 8099, -8099],
    [1064, -1064, 3548, -3548, 6386, -6386, 9933, -9933],
    [1286, -1286, 4288, -4288, 7718, -7718, 12005, -12005],
    [1536, -1536, 5120, -5120, 9216, -9216, 14336, -14336],
];

/// Per-channel 4-tap Least Mean Squares (LMS) predictor state used by QOA.
#[derive(Copy, Clone, Debug)]
pub(crate) struct QoaLms {
    pub(crate) history: [i32; QOA_LMS_LEN],
    pub(crate) weights: [i32; QOA_LMS_LEN],
}

impl QoaLms {
    pub(crate) const fn initial() -> Self {
        Self {
            history: [0, 0, 0, 0],
            weights: [0, 0, -(1 << 13), 1 << 14],
        }
    }

    #[inline]
    pub(crate) fn predict(&self) -> i32 {
        let mut p = 0_i64;
        for i in 0..QOA_LMS_LEN {
            p += i64::from(self.weights[i]) * i64::from(self.history[i]);
        }
        (p >> 13) as i32
    }

    #[inline]
    pub(crate) fn update(&mut self, sample: i32, residual: i32) {
        let delta = residual >> 4;
        for i in 0..QOA_LMS_LEN {
            self.weights[i] += if self.history[i] < 0 { -delta } else { delta };
        }
        self.history[0] = self.history[1];
        self.history[1] = self.history[2];
        self.history[2] = self.history[3];
        self.history[3] = sample;
    }

    /// Clamps LMS history and weights to `i16` range so frame header serialization and decoder
    /// replay stay bit-exact.
    #[cfg_attr(not(feature = "ingest"), allow(dead_code))]
    #[inline]
    pub(crate) fn clamp_to_i16(&mut self) {
        for i in 0..QOA_LMS_LEN {
            self.history[i] = self.history[i].clamp(i32::from(i16::MIN), i32::from(i16::MAX));
            self.weights[i] = self.weights[i].clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        }
    }
}

#[cfg_attr(not(feature = "ingest"), allow(dead_code))]
#[inline]
pub(crate) fn qoa_div(v: i32, scalefactor_idx: usize) -> i32 {
    let reciprocal = i64::from(QOA_RECIPROCAL_TAB[scalefactor_idx]);
    let n = ((i64::from(v) * reciprocal + (1 << 15)) >> 16) as i32;
    n + (i32::from(v > 0) - i32::from(v < 0)) - (i32::from(n > 0) - i32::from(n < 0))
}

#[inline]
pub(crate) fn qoa_clamp_i16(v: i32) -> i32 {
    v.clamp(i32::from(i16::MIN), i32::from(i16::MAX))
}

/// Computes the exact byte size of a single QOA frame carrying `frame_samples` per channel.
#[inline]
pub const fn qoa_frame_byte_size(channels: u16, frame_samples: usize) -> usize {
    let slices = frame_samples.div_ceil(QOA_SLICE_LEN);
    QOA_FRAME_HEADER_BYTES + (channels as usize) * (QOA_LMS_LEN * 4 + slices * 8)
}

/// Computes the exact `(frame_byte_offset, sample_offset_within_frame)` for `target_frame` in
/// `O(1)` time from the 8-byte QOA file header and first 8-byte frame header.
pub fn qoa_seek_frame_offset(bytes: &[u8], target_frame: u64) -> AssetResult<(usize, usize)> {
    if bytes.len() < QOA_HEADER_BYTES + QOA_FRAME_HEADER_BYTES {
        return Err(AssetError::corrupt_cooked("QOA", "truncated QOA header"));
    }
    if bytes[..4] != QOA_MAGIC {
        return Err(AssetError::corrupt_cooked("QOA", "invalid QOA magic"));
    }
    let total_samples = u64::from(u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]));
    if target_frame >= total_samples {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!("seek target frame {target_frame} >= total frames {total_samples}"),
        ));
    }

    let first_channels = u16::from(bytes[QOA_HEADER_BYTES]);
    let first_fsamples = usize::from(u16::from_be_bytes([
        bytes[QOA_HEADER_BYTES + 4],
        bytes[QOA_HEADER_BYTES + 5],
    ]));
    let first_fsize = usize::from(u16::from_be_bytes([
        bytes[QOA_HEADER_BYTES + 6],
        bytes[QOA_HEADER_BYTES + 7],
    ]));
    if first_channels == 0
        || first_channels > QOA_MAX_CHANNELS
        || first_fsamples == 0
        || first_fsize != qoa_frame_byte_size(first_channels, first_fsamples)
    {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            "invalid first QOA frame header",
        ));
    }

    let target_frame_usize = usize::try_from(target_frame)
        .map_err(|_| AssetError::corrupt_cooked("QOA", "seek target frame overflow"))?;
    let frame_idx = target_frame_usize / first_fsamples;
    let sample_in_frame = target_frame_usize % first_fsamples;
    let byte_offset = frame_idx
        .checked_mul(first_fsize)
        .and_then(|n| QOA_HEADER_BYTES.checked_add(n))
        .ok_or_else(|| AssetError::corrupt_cooked("QOA", "seek byte offset overflow"))?;
    if byte_offset
        .checked_add(QOA_FRAME_HEADER_BYTES)
        .is_none_or(|end| end > bytes.len())
    {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!(
                "computed seek offset {byte_offset} exceeds QOA buffer ({})",
                bytes.len()
            ),
        ));
    }

    let target_channels = u16::from(bytes[byte_offset]);
    let target_fsamples = usize::from(u16::from_be_bytes([
        bytes[byte_offset + 4],
        bytes[byte_offset + 5],
    ]));
    let target_fsize = usize::from(u16::from_be_bytes([
        bytes[byte_offset + 6],
        bytes[byte_offset + 7],
    ]));
    if target_channels != first_channels
        || target_fsamples == 0
        || sample_in_frame >= target_fsamples
        || target_fsize != qoa_frame_byte_size(target_channels, target_fsamples)
        || !byte_offset
            .checked_add(target_fsize)
            .is_some_and(|end| end <= bytes.len())
    {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!("invalid target QOA frame header at byte offset {byte_offset}"),
        ));
    }

    Ok((byte_offset, sample_in_frame))
}

/// Decodes a single QOA frame starting at `frame_byte_offset`, returning
/// `(channels, sample_rate, interleaved_pcm_i16)`.
pub fn decode_qoa_frame_at(
    bytes: &[u8],
    frame_byte_offset: usize,
) -> AssetResult<(u16, u32, Vec<i16>)> {
    let (channels, sample_rate, pcm, _next_offset) =
        decode_single_qoa_frame(bytes, frame_byte_offset)?;
    Ok((channels, sample_rate, pcm))
}

/// Decodes a complete QOA byte stream into interleaved 16-bit PCM samples, enforcing
/// [`MAX_RUNTIME_DECODED_AUDIO_SAMPLES`] before allocating so corrupt or crafted QOA headers
/// cannot trigger OOM.
pub fn decode_qoa_samples(bytes: &[u8]) -> AssetResult<Vec<i16>> {
    decode_qoa_samples_with_max(bytes, MAX_RUNTIME_DECODED_AUDIO_SAMPLES)
}

/// Decodes a complete QOA byte stream into interleaved 16-bit PCM samples, enforcing an explicit
/// `max_samples` cap before allocating.
pub fn decode_qoa_samples_with_max(bytes: &[u8], max_samples: usize) -> AssetResult<Vec<i16>> {
    if bytes.len() < QOA_HEADER_BYTES {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            "truncated QOA file header",
        ));
    }
    if bytes[..4] != QOA_MAGIC {
        return Err(AssetError::corrupt_cooked("QOA", "invalid QOA magic"));
    }
    let total_frames = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if total_frames == 0 {
        return Ok(Vec::new());
    }
    if bytes.len() < QOA_HEADER_BYTES + QOA_FRAME_HEADER_BYTES {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            "missing initial QOA frame",
        ));
    }

    let first_channels = usize::from(bytes[QOA_HEADER_BYTES]);
    if first_channels == 0 || first_channels > usize::from(QOA_MAX_CHANNELS) {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!("invalid QOA channel count {first_channels}"),
        ));
    }
    let expected_samples = total_frames
        .checked_mul(first_channels)
        .ok_or_else(|| AssetError::memory_limit("qoa decode", u64::MAX, max_samples as u64))?;
    if expected_samples > max_samples {
        return Err(AssetError::memory_limit(
            "qoa decode",
            expected_samples as u64,
            max_samples as u64,
        ));
    }

    let min_slices = total_frames.div_ceil(QOA_SLICE_LEN);
    let min_bytes = min_slices
        .checked_mul(8)
        .and_then(|slice_bytes| slice_bytes.checked_add(QOA_LMS_LEN * 4))
        .and_then(|per_ch| per_ch.checked_mul(first_channels))
        .and_then(|payload_bytes| {
            payload_bytes.checked_add(QOA_HEADER_BYTES + QOA_FRAME_HEADER_BYTES)
        })
        .ok_or_else(|| AssetError::corrupt_cooked("QOA", "QOA minimum byte length overflow"))?;
    if bytes.len() < min_bytes {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!(
                "truncated QOA payload: {} bytes < minimum {min_bytes} bytes for {total_frames} frames x {first_channels} ch",
                bytes.len()
            ),
        ));
    }

    let mut out = Vec::with_capacity(expected_samples);
    let mut offset = QOA_HEADER_BYTES;
    while offset < bytes.len() {
        let (channels, _sr, frame_pcm, next_offset) = decode_single_qoa_frame(bytes, offset)?;
        if usize::from(channels) != first_channels {
            return Err(AssetError::corrupt_cooked(
                "QOA",
                "inconsistent channel count across QOA frames",
            ));
        }
        if out.len().saturating_add(frame_pcm.len()) > expected_samples {
            return Err(AssetError::corrupt_cooked(
                "QOA",
                "QOA frames contain more samples than declared in file header",
            ));
        }
        out.extend_from_slice(&frame_pcm);
        offset = next_offset;
    }

    if out.len() != expected_samples {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!(
                "QOA decoded sample count ({}) != header declaration ({expected_samples})",
                out.len()
            ),
        ));
    }

    Ok(out)
}

fn decode_single_qoa_frame(
    bytes: &[u8],
    offset: usize,
) -> AssetResult<(u16, u32, Vec<i16>, usize)> {
    if offset
        .checked_add(QOA_FRAME_HEADER_BYTES)
        .is_none_or(|end| end > bytes.len())
    {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            "truncated QOA frame header",
        ));
    }
    let channels = u16::from(bytes[offset]);
    let sample_rate =
        u32::from_be_bytes([0, bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]]);
    let frame_samples = usize::from(u16::from_be_bytes([bytes[offset + 4], bytes[offset + 5]]));
    let fsize = usize::from(u16::from_be_bytes([bytes[offset + 6], bytes[offset + 7]]));

    if channels == 0 || channels > QOA_MAX_CHANNELS || sample_rate == 0 || frame_samples == 0 {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            "invalid QOA frame header values",
        ));
    }
    let expected_fsize = qoa_frame_byte_size(channels, frame_samples);
    let next_offset = offset
        .checked_add(fsize)
        .ok_or_else(|| AssetError::corrupt_cooked("QOA", "QOA frame offset overflow"))?;
    if fsize != expected_fsize || next_offset > bytes.len() {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!("QOA frame size {fsize} invalid (expected {expected_fsize})"),
        ));
    }

    let ch = usize::from(channels);
    let mut pos = offset + QOA_FRAME_HEADER_BYTES;
    let mut lms = vec![QoaLms::initial(); ch];
    for state in &mut lms {
        for h in &mut state.history {
            *h = i32::from(i16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
            pos += 2;
        }
        for w in &mut state.weights {
            *w = i32::from(i16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
            pos += 2;
        }
    }

    let total_frame_samples = frame_samples
        .checked_mul(ch)
        .ok_or_else(|| AssetError::corrupt_cooked("QOA", "QOA frame sample count overflow"))?;
    let mut pcm = vec![0_i16; total_frame_samples];
    let mut s_idx = 0usize;
    while s_idx < frame_samples {
        let slice_len = (frame_samples - s_idx).min(QOA_SLICE_LEN);
        for (c, state) in lms.iter_mut().enumerate() {
            let mut slice = u64::from_be_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            pos += 8;

            let sf_idx = ((slice >> 60) & 0xF) as usize;
            slice <<= 4;
            for si in 0..slice_len {
                let quantized = ((slice >> 61) & 0x7) as usize;
                slice <<= 3;
                let predicted = state.predict();
                let dequantized = QOA_DEQUANT_TAB[sf_idx][quantized];
                let reconstructed = qoa_clamp_i16(predicted + dequantized);
                state.update(reconstructed, dequantized);
                pcm[(s_idx + si) * ch + c] = reconstructed as i16;
            }
        }
        s_idx += QOA_SLICE_LEN;
    }

    Ok((channels, sample_rate, pcm, next_offset))
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// Lightweight deterministic QOA test encoder available under `--no-default-features` so
    /// runtime decoder and seeker unit tests do not depend on the `ingest` feature.
    pub(crate) fn encode_test_qoa(samples: &[i16], channels: u16, sample_rate: u32) -> Vec<u8> {
        let ch = usize::from(channels);
        assert!(ch > 0 && ch <= usize::from(QOA_MAX_CHANNELS));
        assert_eq!(samples.len() % ch, 0);
        let total_frames = samples.len() / ch;

        let mut out = Vec::new();
        out.extend_from_slice(&QOA_MAGIC);
        out.extend_from_slice(&(total_frames as u32).to_be_bytes());

        let mut lms = vec![QoaLms::initial(); ch];
        let mut frame_start = 0usize;
        while frame_start < total_frames {
            let frame_samples = (total_frames - frame_start).min(QOA_FRAME_SAMPLES);
            let fsize = qoa_frame_byte_size(channels, frame_samples);
            let sr_bytes = sample_rate.to_be_bytes();
            out.push(channels as u8);
            out.extend_from_slice(&sr_bytes[1..4]);
            out.extend_from_slice(&(frame_samples as u16).to_be_bytes());
            out.extend_from_slice(&(fsize as u16).to_be_bytes());

            for state in &mut lms {
                state.clamp_to_i16();
                for &h in &state.history {
                    out.extend_from_slice(&(h as i16).to_be_bytes());
                }
                for &w in &state.weights {
                    out.extend_from_slice(&(w as i16).to_be_bytes());
                }
            }

            let mut s_idx = 0usize;
            while s_idx < frame_samples {
                let slice_len = (frame_samples - s_idx).min(QOA_SLICE_LEN);
                for (c, state) in lms.iter_mut().enumerate() {
                    let mut best_rank = u64::MAX;
                    let mut best_slice = 0u64;
                    let mut best_lms = *state;

                    for (sf_idx, dequant_row) in QOA_DEQUANT_TAB.iter().enumerate() {
                        let mut cand_lms = *state;
                        let mut slice_bits = sf_idx as u64;
                        let mut current_rank = 0u64;

                        for si in 0..slice_len {
                            let sample = i32::from(samples[(frame_start + s_idx + si) * ch + c]);
                            let predicted = cand_lms.predict();
                            let residual = sample - predicted;
                            let scaled = qoa_div(residual, sf_idx);
                            let clamped = scaled.clamp(-8, 8);
                            let quantized = QOA_QUANT_TAB[(clamped + 8) as usize];
                            let dequantized = dequant_row[usize::from(quantized)];
                            let reconstructed = qoa_clamp_i16(predicted + dequantized);
                            let error = i64::from(sample - reconstructed);
                            current_rank = current_rank.saturating_add((error * error) as u64);
                            cand_lms.update(reconstructed, dequantized);
                            slice_bits = (slice_bits << 3) | u64::from(quantized);
                        }

                        if current_rank < best_rank {
                            best_rank = current_rank;
                            best_slice = slice_bits;
                            best_lms = cand_lms;
                        }
                    }

                    *state = best_lms;
                    best_slice <<= (QOA_SLICE_LEN - slice_len) * 3;
                    out.extend_from_slice(&best_slice.to_be_bytes());
                }
                s_idx += QOA_SLICE_LEN;
            }

            frame_start += frame_samples;
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::AssetErrorCode;

    #[test]
    fn qoa_runtime_decode_and_o1_seek_across_multiple_frames() {
        let frames = 600usize; // 2 full 256-sample frames + 1 partial 88-sample frame
        let channels = 2u16;
        let sample_rate = 48_000u32;
        let mut src = Vec::with_capacity(frames * usize::from(channels));
        for f in 0..frames {
            let t = (f as f32) / (sample_rate as f32);
            let l = ((2.0 * core::f32::consts::PI * 440.0 * t).sin() * 18_000.0) as i16;
            let r = ((2.0 * core::f32::consts::PI * 660.0 * t).sin() * 12_000.0) as i16;
            src.push(l);
            src.push(r);
        }

        let qoa = test_support::encode_test_qoa(&src, channels, sample_rate);
        let decoded = decode_qoa_samples(&qoa).unwrap();
        assert_eq!(decoded.len(), frames * usize::from(channels));

        // Verify O(1) seek lands on exact frame boundaries and matching decoded samples.
        for target_frame in [0_u64, 255, 256, 400, 511, 512, 599] {
            let (byte_off, sample_in_frame) = qoa_seek_frame_offset(&qoa, target_frame).unwrap();
            assert_eq!(
                byte_off,
                QOA_HEADER_BYTES
                    + ((target_frame as usize) / QOA_FRAME_SAMPLES)
                        * qoa_frame_byte_size(channels, QOA_FRAME_SAMPLES)
            );
            assert_eq!(sample_in_frame, (target_frame as usize) % QOA_FRAME_SAMPLES);

            let (ch, sr, frame_pcm) = decode_qoa_frame_at(&qoa, byte_off).unwrap();
            assert_eq!(ch, channels);
            assert_eq!(sr, sample_rate);
            assert_eq!(
                frame_pcm[sample_in_frame * 2],
                decoded[(target_frame as usize) * 2]
            );
            assert_eq!(
                frame_pcm[sample_in_frame * 2 + 1],
                decoded[(target_frame as usize) * 2 + 1]
            );
        }

        // Out-of-range seek target must fail cleanly.
        let err = qoa_seek_frame_offset(&qoa, frames as u64).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);
    }

    #[test]
    fn qoa_header_oom_bomb_and_custom_cap_rejected_without_allocation() {
        // Craft a 16-byte QOA header declaring u32::MAX frames with 8 channels (way above cap).
        let mut bomb = Vec::with_capacity(QOA_HEADER_BYTES + QOA_FRAME_HEADER_BYTES);
        bomb.extend_from_slice(&QOA_MAGIC);
        bomb.extend_from_slice(&u32::MAX.to_be_bytes());
        bomb.push(8); // channels
        bomb.extend_from_slice(&[0x00, 0xBB, 0x80]); // 48_000 Hz
        bomb.extend_from_slice(&(QOA_FRAME_SAMPLES as u16).to_be_bytes());
        bomb.extend_from_slice(&(qoa_frame_byte_size(8, QOA_FRAME_SAMPLES) as u16).to_be_bytes());

        let err = decode_qoa_samples(&bomb).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetMemoryLimit);
        assert_eq!(err.code(), "ERR_ASSET_MEMORY_LIMIT");

        // Also verify custom small cap rejects valid small QOA streams deterministically.
        let small = test_support::encode_test_qoa(&[100_i16; 64], 2, 48_000);
        let cap_err = decode_qoa_samples_with_max(&small, 32).unwrap_err();
        assert_eq!(cap_err.error_code(), AssetErrorCode::ErrAssetMemoryLimit);
    }

    #[test]
    fn qoa_truncated_payload_within_sample_cap_rejected_before_prealloc() {
        // 24-byte QOA buffer claiming 8_388_608 stereo frames (16_777_216 samples, within cap).
        let mut truncated = Vec::with_capacity(24);
        truncated.extend_from_slice(&QOA_MAGIC);
        truncated.extend_from_slice(&8_388_608_u32.to_be_bytes());
        truncated.push(2); // channels
        truncated.extend_from_slice(&[0x00, 0xBB, 0x80]); // 48_000 Hz
        truncated.extend_from_slice(&(QOA_FRAME_SAMPLES as u16).to_be_bytes());
        truncated
            .extend_from_slice(&(qoa_frame_byte_size(2, QOA_FRAME_SAMPLES) as u16).to_be_bytes());
        truncated.extend_from_slice(&[0u8; 8]); // pad to 24 bytes
        assert_eq!(truncated.len(), 24);

        let err = decode_qoa_samples(&truncated).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);
    }

    #[test]
    fn qoa_seek_rejects_corrupt_first_and_target_frame_headers() {
        let frames = 600usize; // 2 full 256-sample frames + 1 partial 88-sample frame
        let channels = 2u16;
        let sample_rate = 48_000u32;
        let src = vec![1000_i16; frames * usize::from(channels)];
        let valid_qoa = test_support::encode_test_qoa(&src, channels, sample_rate);
        let full_fsize = qoa_frame_byte_size(channels, QOA_FRAME_SAMPLES);
        let second_frame_off = QOA_HEADER_BYTES + full_fsize;
        let third_frame_off = QOA_HEADER_BYTES + 2 * full_fsize;

        // 1. Bogus first_fsize (not equal to qoa_frame_byte_size).
        let mut bad_first_fsize = valid_qoa.clone();
        let bogus_fsize = (full_fsize as u16) - 8;
        bad_first_fsize[QOA_HEADER_BYTES + 6..QOA_HEADER_BYTES + 8]
            .copy_from_slice(&bogus_fsize.to_be_bytes());
        let err = qoa_seek_frame_offset(&bad_first_fsize, 300).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);

        // 2. Corrupt target_fsamples <= sample_in_frame on target frame (seek to 512 + 50 = 562,
        //    but corrupt 3rd frame header to declare only 40 samples).
        let mut bad_target_fsamples = valid_qoa.clone();
        bad_target_fsamples[third_frame_off + 4..third_frame_off + 6]
            .copy_from_slice(&40_u16.to_be_bytes());
        bad_target_fsamples[third_frame_off + 6..third_frame_off + 8]
            .copy_from_slice(&(qoa_frame_byte_size(channels, 40) as u16).to_be_bytes());
        let err = qoa_seek_frame_offset(&bad_target_fsamples, 562).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);

        // 3. Mismatched target_channels on target frame.
        let mut bad_target_ch = valid_qoa.clone();
        bad_target_ch[second_frame_off] = 1;
        bad_target_ch[second_frame_off + 6..second_frame_off + 8]
            .copy_from_slice(&(qoa_frame_byte_size(1, QOA_FRAME_SAMPLES) as u16).to_be_bytes());
        let err = qoa_seek_frame_offset(&bad_target_ch, 300).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);

        // 4. Bogus target_fsize on target frame.
        let mut bad_target_fsize = valid_qoa.clone();
        bad_target_fsize[second_frame_off + 6..second_frame_off + 8]
            .copy_from_slice(&((full_fsize as u16) + 8).to_be_bytes());
        let err = qoa_seek_frame_offset(&bad_target_fsize, 300).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);

        // 5. Truncated buffer where target frame header fits, but target_fsize extends past EOF.
        let mut truncated_target = valid_qoa;
        truncated_target.truncate(third_frame_off + QOA_FRAME_HEADER_BYTES);
        let err = qoa_seek_frame_offset(&truncated_target, 520).unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);
    }
}
