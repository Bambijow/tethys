//! Bounded WAV / Ogg Vorbis 48 kHz audio normalization and pure-Rust PCM16 / fixed-frame QOA
//! cooking (`unsafe_code = "deny"`, zero `symphonia`).
//!
//! - Clips `< 1.0 s` (`< 48_000` frames at 48 kHz) encode as interleaved little-endian
//!   [`AudioEncoding::Pcm16`] for instant low-latency SFX playback.
//! - Clips `>= 1.0 s` (`>= 48_000` frames at 48 kHz) encode as deterministic pure-Rust fixed-frame
//!   **QOA (Quite OK Audio)** ([`AudioEncoding::Qoa`]) using 256-sample LMS frames with an 8-byte
//!   file header and fixed-size frame headers enabling `O(1)` sample-accurate loop seeking.

use std::collections::BTreeMap;
use std::io::{Cursor, Read, Seek, SeekFrom};

use lewton::inside_ogg::OggStreamReader;
use tethys_core::math::canonicalize_zero_f32;

use crate::cooked::{AudioEncoding, CANONICAL_AUDIO_SAMPLE_RATE, CookedAudio, MAX_COOKED_BYTES};
use crate::error::{AssetError, AssetResult};
use crate::ingest::{CookedAssetArtifacts, IngestContext, IngestFormatResult};
use crate::manifest::{AssetKind, AssetManifest, AudioManifest, CookQuality};

/// Maximum permitted audio clip duration in seconds (`10` minutes).
pub const MAX_AUDIO_DURATION_S: f32 = 600.0;

/// Maximum permitted audio channel count (`8`).
pub const MAX_AUDIO_CHANNELS: u16 = 8;

/// Maximum permitted decoded sample count across all channels (`64M` samples).
pub const MAX_AUDIO_SAMPLES: usize = 64 * 1024 * 1024;

/// Hard upper bound (`64 MiB`) on bounded streaming reads / decompressed buffers.
pub const MAX_AUDIO_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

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

const QOA_LMS_LEN: usize = 4;

const QOA_QUANT_TAB: [u8; 17] = [7, 7, 7, 5, 5, 3, 3, 1, 0, 0, 2, 2, 4, 4, 6, 6, 6];

const QOA_RECIPROCAL_TAB: [i32; 16] = [
    65536, 9363, 3121, 1457, 781, 475, 311, 216, 156, 117, 90, 71, 57, 47, 39, 32,
];

const QOA_DEQUANT_TAB: [[i32; 8]; 16] = [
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

struct DecodedAudioSource {
    sample_rate: u32,
    channels: u16,
    samples_f32: Vec<f32>,
    loop_points: Option<(u64, u64)>,
}

/// Quarantines, resamples to 48 kHz, and cooks a `.wav` or `.ogg` audio clip into `.taudio`
/// (`AudioEncoding::Pcm16` for `< 1.0 s` SFX, fixed-frame `AudioEncoding::Qoa` for `>= 1.0 s`).
pub fn ingest_audio(ctx: &IngestContext, raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    if raw_bytes.len() > MAX_AUDIO_DECOMPRESSED_BYTES {
        return Err(AssetError::memory_limit(
            "audio source file",
            raw_bytes.len() as u64,
            MAX_AUDIO_DECOMPRESSED_BYTES as u64,
        ));
    }

    let lower = ctx.asset_id.to_ascii_lowercase();
    let decoded = if lower.ends_with(".wav") {
        decode_wav_bounded(raw_bytes)?
    } else if lower.ends_with(".ogg") {
        decode_ogg_bounded(raw_bytes)?
    } else {
        return Err(AssetError::unsupported_format(
            &ctx.asset_id,
            "audio ingestion supports .wav and .ogg",
        ));
    };

    let channels = decoded.channels;
    let source_rate = decoded.sample_rate;
    let source_frames = (decoded.samples_f32.len() / usize::from(channels)) as u64;
    if source_frames == 0 {
        return Err(AssetError::parse("audio", "audio clip contains 0 frames"));
    }

    let resampled_f32 = if source_rate == CANONICAL_AUDIO_SAMPLE_RATE {
        decoded.samples_f32
    } else {
        resample_to_48khz(&decoded.samples_f32, channels, source_rate)?
    };

    let total_frames = (resampled_f32.len() / usize::from(channels)) as u64;
    let duration_s = canonicalize_zero_f32(
        (total_frames as f64 / f64::from(CANONICAL_AUDIO_SAMPLE_RATE)) as f32,
    );
    if !duration_s.is_finite() || duration_s > MAX_AUDIO_DURATION_S {
        return Err(AssetError::memory_limit(
            "resampled audio duration",
            total_frames,
            (f64::from(MAX_AUDIO_DURATION_S) * f64::from(CANONICAL_AUDIO_SAMPLE_RATE)) as u64,
        ));
    }

    let pcm_i16: Vec<i16> = resampled_f32
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();

    let scaled_loop = decoded.loop_points.and_then(|(start, end)| {
        let s = if source_rate == CANONICAL_AUDIO_SAMPLE_RATE {
            start
        } else {
            ((start as f64) * f64::from(CANONICAL_AUDIO_SAMPLE_RATE) / f64::from(source_rate))
                .round() as u64
        };
        let e = if source_rate == CANONICAL_AUDIO_SAMPLE_RATE {
            end
        } else {
            ((end as f64) * f64::from(CANONICAL_AUDIO_SAMPLE_RATE) / f64::from(source_rate)).round()
                as u64
        };
        let e_clamped = e.min(total_frames);
        if s < e_clamped {
            Some((s, e_clamped))
        } else {
            None
        }
    });

    // Mandatory Rev 1 pure-Rust codec split: < 1.0 s -> PCM16, >= 1.0 s -> fixed-frame QOA.
    let (encoding, payload) = if total_frames < u64::from(CANONICAL_AUDIO_SAMPLE_RATE) {
        let mut bytes = Vec::with_capacity(pcm_i16.len() * 2);
        for &sample in &pcm_i16 {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        (AudioEncoding::Pcm16, bytes)
    } else {
        let qoa_bytes = encode_qoa_samples(&pcm_i16, channels, CANONICAL_AUDIO_SAMPLE_RATE)?;
        (AudioEncoding::Qoa, qoa_bytes)
    };

    let cooked_audio = CookedAudio {
        sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
        channels,
        total_frames,
        duration_s,
        loop_start_frame: scaled_loop.map(|(s, _)| s),
        loop_end_frame: scaled_loop.map(|(_, e)| e),
        encoding,
        payload,
    };
    cooked_audio.validate()?;

    let cook_quality = CookQuality::Final;
    let cooked_rel = cooked_path_for_tier(ctx, cook_quality, "audio.taudio");
    let mut cooked_artifacts = BTreeMap::new();
    cooked_artifacts.insert("audio".to_owned(), cooked_rel);

    let manifest = AssetManifest {
        asset_id: ctx.asset_id.clone(),
        content_hash: ctx.content_hash.clone(),
        kind: AssetKind::Audio,
        cook_quality,
        bounds_m: None,
        pivot: None,
        lods: Vec::new(),
        collider: None,
        materials: Vec::new(),
        skeleton: None,
        animations: Vec::new(),
        sprite: None,
        texture: None,
        audio: Some(AudioManifest {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels,
            duration_s,
            encoding,
            loop_points: scaled_loop.map(|(s, e)| [s, e]),
        }),
        cooked_artifacts,
        warnings: Vec::new(),
    };
    manifest.validate()?;

    let artifacts = CookedAssetArtifacts {
        audio: Some(cooked_audio),
        ..CookedAssetArtifacts::default()
    };

    Ok(IngestFormatResult {
        manifest,
        artifacts,
        dependency_paths: Vec::new(),
    })
}

fn decode_wav_bounded(raw_bytes: &[u8]) -> AssetResult<DecodedAudioSource> {
    let bounded = Cursor::new(raw_bytes).take((MAX_AUDIO_DECOMPRESSED_BYTES as u64) + 1);
    let mut reader = hound::WavReader::new(bounded)
        .map_err(|err| AssetError::parse("wav", format!("failed to read WAV header: {err}")))?;
    let spec = reader.spec();
    validate_audio_header("wav", spec.channels, spec.sample_rate)?;

    let declared_samples = reader.len() as usize;
    if declared_samples > MAX_AUDIO_SAMPLES {
        return Err(AssetError::memory_limit(
            "wav sample count",
            declared_samples as u64,
            MAX_AUDIO_SAMPLES as u64,
        ));
    }
    let declared_frames = declared_samples as u64 / u64::from(spec.channels);
    validate_audio_duration_and_resampled_budget(
        "wav",
        declared_frames,
        spec.channels,
        spec.sample_rate,
    )?;

    let mut samples_f32 = Vec::with_capacity(declared_samples);
    match spec.sample_format {
        hound::SampleFormat::Int => {
            if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                return Err(AssetError::parse(
                    "wav",
                    format!(
                        "unsupported integer bits_per_sample {}",
                        spec.bits_per_sample
                    ),
                ));
            }
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            for sample_res in reader.samples::<i32>() {
                if samples_f32.len() >= MAX_AUDIO_SAMPLES {
                    return Err(AssetError::memory_limit(
                        "wav decoded samples",
                        (samples_f32.len() + 1) as u64,
                        MAX_AUDIO_SAMPLES as u64,
                    ));
                }
                let s = sample_res.map_err(|err| AssetError::parse("wav", err.to_string()))?;
                let norm = canonicalize_zero_f32((s as f32 / scale).clamp(-1.0, 1.0));
                samples_f32.push(norm);
            }
        }
        hound::SampleFormat::Float => {
            for sample_res in reader.samples::<f32>() {
                if samples_f32.len() >= MAX_AUDIO_SAMPLES {
                    return Err(AssetError::memory_limit(
                        "wav decoded samples",
                        (samples_f32.len() + 1) as u64,
                        MAX_AUDIO_SAMPLES as u64,
                    ));
                }
                let s = sample_res.map_err(|err| AssetError::parse("wav", err.to_string()))?;
                if !s.is_finite() {
                    return Err(AssetError::parse("wav", "non-finite float sample in WAV"));
                }
                samples_f32.push(canonicalize_zero_f32(s.clamp(-1.0, 1.0)));
            }
        }
    }

    let ch = usize::from(spec.channels);
    if samples_f32.len() % ch != 0 {
        samples_f32.truncate((samples_f32.len() / ch) * ch);
    }
    let actual_frames = (samples_f32.len() / ch) as u64;
    let loop_points = extract_wav_smpl_loop(raw_bytes, actual_frames);

    Ok(DecodedAudioSource {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        samples_f32,
        loop_points,
    })
}

/// Parses an optional RIFF `smpl` chunk from WAV bytes to extract the primary sample loop
/// `(loop_start_frame, loop_end_frame)`.
fn extract_wav_smpl_loop(raw_bytes: &[u8], total_frames: u64) -> Option<(u64, u64)> {
    if raw_bytes.len() < 12 || &raw_bytes[0..4] != b"RIFF" || &raw_bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= raw_bytes.len() {
        let id = &raw_bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            raw_bytes[pos + 4],
            raw_bytes[pos + 5],
            raw_bytes[pos + 6],
            raw_bytes[pos + 7],
        ]) as usize;
        let data_start = pos + 8;
        let data_end = data_start.checked_add(size)?;
        if data_end > raw_bytes.len() {
            break;
        }
        if id == b"smpl" && size >= 60 {
            let chunk = &raw_bytes[data_start..data_end];
            let num_loops = u32::from_le_bytes([chunk[28], chunk[29], chunk[30], chunk[31]]);
            if num_loops >= 1 {
                // First sample loop entry begins at offset 36: +8 = start, +12 = end.
                let start = u64::from(u32::from_le_bytes([
                    chunk[44], chunk[45], chunk[46], chunk[47],
                ]));
                let end = u64::from(u32::from_le_bytes([
                    chunk[48], chunk[49], chunk[50], chunk[51],
                ]));
                if end > start && end <= total_frames {
                    return Some((start, end));
                }
            }
        }
        // RIFF chunks are word-aligned (padded to even byte boundary).
        pos = data_end + (size & 1);
    }
    None
}

/// Bounded `Read + Seek` cursor enforcing a hard cumulative read budget (`Read::take` equivalent
/// for seekable Ogg streams).
struct BoundedSeekCursor<'a> {
    inner: Cursor<&'a [u8]>,
    bytes_read: usize,
    limit: usize,
    limit_exceeded: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl<'a> BoundedSeekCursor<'a> {
    fn new(
        slice: &'a [u8],
        limit: usize,
        limit_exceeded: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Self {
            inner: Cursor::new(slice),
            bytes_read: 0,
            limit,
            limit_exceeded,
        }
    }
}

impl Read for BoundedSeekCursor<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.bytes_read >= self.limit {
            self.limit_exceeded
                .store(true, std::sync::atomic::Ordering::Release);
            return Err(std::io::Error::other("bounded stream read limit exceeded"));
        }
        let max_now = (self.limit - self.bytes_read).min(buf.len());
        let n = self.inner.read(&mut buf[..max_now])?;
        self.bytes_read += n;
        Ok(n)
    }
}

impl Seek for BoundedSeekCursor<'_> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

fn decode_ogg_bounded(raw_bytes: &[u8]) -> AssetResult<DecodedAudioSource> {
    let limit_exceeded = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cursor = BoundedSeekCursor::new(
        raw_bytes,
        MAX_AUDIO_DECOMPRESSED_BYTES,
        std::sync::Arc::clone(&limit_exceeded),
    );
    let mut reader = OggStreamReader::new(cursor).map_err(|err| {
        if limit_exceeded.load(std::sync::atomic::Ordering::Acquire) {
            AssetError::memory_limit(
                "ogg Vorbis compressed stream",
                (MAX_AUDIO_DECOMPRESSED_BYTES as u64) + 1,
                MAX_AUDIO_DECOMPRESSED_BYTES as u64,
            )
        } else {
            AssetError::parse("ogg", format!("invalid Ogg Vorbis stream: {err}"))
        }
    })?;

    let channels = u16::from(reader.ident_hdr.audio_channels);
    let sample_rate = reader.ident_hdr.audio_sample_rate;
    validate_audio_header("ogg", channels, sample_rate)?;

    let mut samples_f32: Vec<f32> = Vec::new();

    while let Some(packet) = reader.read_dec_packet_itl().map_err(|err| {
        if limit_exceeded.load(std::sync::atomic::Ordering::Acquire) {
            AssetError::memory_limit(
                "ogg Vorbis compressed stream",
                (MAX_AUDIO_DECOMPRESSED_BYTES as u64) + 1,
                MAX_AUDIO_DECOMPRESSED_BYTES as u64,
            )
        } else {
            AssetError::parse("ogg", format!("Vorbis packet decode failed: {err}"))
        }
    })? {
        let next_len = check_ogg_decoded_sample_budget(samples_f32.len(), packet.len())?;
        let frames_so_far = (next_len / usize::from(channels)) as u64;
        validate_audio_duration_and_resampled_budget("ogg", frames_so_far, channels, sample_rate)?;

        samples_f32.reserve(packet.len());
        for sample in packet {
            samples_f32.push(canonicalize_zero_f32(
                (f32::from(sample) / 32768.0).clamp(-1.0, 1.0),
            ));
        }
    }

    Ok(DecodedAudioSource {
        sample_rate,
        channels,
        samples_f32,
        loop_points: None,
    })
}

fn check_ogg_decoded_sample_budget(
    current_samples: usize,
    packet_len: usize,
) -> AssetResult<usize> {
    let next_len = current_samples.checked_add(packet_len).ok_or_else(|| {
        AssetError::memory_limit(
            "ogg decoded sample overflow",
            u64::MAX,
            MAX_AUDIO_SAMPLES as u64,
        )
    })?;
    if next_len > MAX_AUDIO_SAMPLES {
        return Err(AssetError::memory_limit(
            "ogg decoded samples",
            next_len as u64,
            MAX_AUDIO_SAMPLES as u64,
        ));
    }
    Ok(next_len)
}

fn validate_audio_header(format: &str, channels: u16, sample_rate: u32) -> AssetResult<()> {
    if channels == 0 {
        return Err(AssetError::parse(
            format,
            "audio channel count must be >= 1",
        ));
    }
    if channels > MAX_AUDIO_CHANNELS {
        return Err(AssetError::memory_limit(
            format!("{format} channel count ({channels})"),
            u64::from(channels),
            u64::from(MAX_AUDIO_CHANNELS),
        ));
    }
    if sample_rate == 0 || sample_rate > 384_000 {
        return Err(AssetError::parse(
            format,
            format!("invalid audio sample rate {sample_rate} Hz (expected 1..=384000)"),
        ));
    }
    Ok(())
}

fn validate_audio_duration_and_resampled_budget(
    format: &str,
    frames: u64,
    channels: u16,
    sample_rate: u32,
) -> AssetResult<()> {
    let duration_s = frames as f64 / f64::from(sample_rate);
    if !duration_s.is_finite() || duration_s > f64::from(MAX_AUDIO_DURATION_S) {
        return Err(AssetError::memory_limit(
            format!("{format} duration ({duration_s:.2}s) exceeds {MAX_AUDIO_DURATION_S}s limit"),
            frames,
            (f64::from(MAX_AUDIO_DURATION_S) * f64::from(sample_rate)) as u64,
        ));
    }
    let est_48k_frames = (duration_s * f64::from(CANONICAL_AUDIO_SAMPLE_RATE)).ceil() as u64;
    let est_48k_samples = est_48k_frames.saturating_mul(u64::from(channels));
    if est_48k_samples > MAX_AUDIO_SAMPLES as u64 {
        return Err(AssetError::memory_limit(
            format!("{format} 48 kHz resampled buffer"),
            est_48k_samples,
            MAX_AUDIO_SAMPLES as u64,
        ));
    }
    Ok(())
}

/// Deterministically resamples interleaved `f32` audio from `source_rate` to `48_000 Hz` using
/// Catmull-Rom cubic-Hermite interpolation.
fn resample_to_48khz(input: &[f32], channels: u16, source_rate: u32) -> AssetResult<Vec<f32>> {
    let ch = usize::from(channels);
    let src_frames = input.len() / ch;
    if src_frames == 0 {
        return Ok(Vec::new());
    }

    let out_frames = ((src_frames as f64) * f64::from(CANONICAL_AUDIO_SAMPLE_RATE)
        / f64::from(source_rate))
    .round()
    .max(1.0) as usize;
    let out_samples = out_frames.checked_mul(ch).ok_or_else(|| {
        AssetError::memory_limit("resampled audio", u64::MAX, MAX_AUDIO_SAMPLES as u64)
    })?;
    if out_samples > MAX_AUDIO_SAMPLES {
        return Err(AssetError::memory_limit(
            "resampled audio",
            out_samples as u64,
            MAX_AUDIO_SAMPLES as u64,
        ));
    }

    let mut out = Vec::with_capacity(out_samples);
    let ratio = f64::from(source_rate) / f64::from(CANONICAL_AUDIO_SAMPLE_RATE);
    let max_idx = (src_frames - 1) as isize;

    for out_f in 0..out_frames {
        let src_pos = (out_f as f64) * ratio;
        let base = src_pos.floor() as isize;
        let t = (src_pos - (base as f64)) as f32;
        let i0 = (base - 1).clamp(0, max_idx) as usize;
        let i1 = base.clamp(0, max_idx) as usize;
        let i2 = (base + 1).clamp(0, max_idx) as usize;
        let i3 = (base + 2).clamp(0, max_idx) as usize;

        for c in 0..ch {
            let y0 = input[i0 * ch + c];
            let y1 = input[i1 * ch + c];
            let y2 = input[i2 * ch + c];
            let y3 = input[i3 * ch + c];
            let v = catmull_rom(y0, y1, y2, y3, t);
            out.push(canonicalize_zero_f32(v.clamp(-1.0, 1.0)));
        }
    }

    Ok(out)
}

#[inline]
fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
}

// =============================================================================
// Pure-Rust Fixed-Frame QOA (Quite OK Audio) Codec (O(1) Seekable 256-Sample Frames)
// =============================================================================

#[derive(Copy, Clone, Debug)]
struct QoaLms {
    history: [i32; QOA_LMS_LEN],
    weights: [i32; QOA_LMS_LEN],
}

impl QoaLms {
    const fn initial() -> Self {
        Self {
            history: [0, 0, 0, 0],
            weights: [0, 0, -(1 << 13), 1 << 14],
        }
    }

    #[inline]
    fn predict(&self) -> i32 {
        let mut p = 0_i64;
        for i in 0..QOA_LMS_LEN {
            p += i64::from(self.weights[i]) * i64::from(self.history[i]);
        }
        (p >> 13) as i32
    }

    #[inline]
    fn update(&mut self, sample: i32, residual: i32) {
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
    #[inline]
    fn clamp_to_i16(&mut self) {
        for i in 0..QOA_LMS_LEN {
            self.history[i] = self.history[i].clamp(i32::from(i16::MIN), i32::from(i16::MAX));
            self.weights[i] = self.weights[i].clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        }
    }
}

#[inline]
fn qoa_div(v: i32, scalefactor_idx: usize) -> i32 {
    let reciprocal = i64::from(QOA_RECIPROCAL_TAB[scalefactor_idx]);
    let n = ((i64::from(v) * reciprocal + (1 << 15)) >> 16) as i32;
    n + (i32::from(v > 0) - i32::from(v < 0)) - (i32::from(n > 0) - i32::from(n < 0))
}

#[inline]
fn qoa_clamp_i16(v: i32) -> i32 {
    v.clamp(i32::from(i16::MIN), i32::from(i16::MAX))
}

/// Computes the exact byte size of a single QOA frame carrying `frame_samples` per channel.
#[inline]
pub const fn qoa_frame_byte_size(channels: u16, frame_samples: usize) -> usize {
    let slices = frame_samples.div_ceil(QOA_SLICE_LEN);
    QOA_FRAME_HEADER_BYTES + (channels as usize) * (QOA_LMS_LEN * 4 + slices * 8)
}

/// Encodes interleaved 16-bit PCM `samples` into deterministic pure-Rust fixed-frame QOA bytes
/// (`256`-sample LMS frames, 8-byte `"qoaf"` file header + 8-byte fixed frame headers).
pub fn encode_qoa_samples(
    samples: &[i16],
    channels: u16,
    sample_rate: u32,
) -> AssetResult<Vec<u8>> {
    validate_audio_header("qoa", channels, sample_rate)?;
    let ch = usize::from(channels);
    if samples.len() % ch != 0 {
        return Err(AssetError::parse(
            "qoa",
            "PCM sample length is not a multiple of channel count",
        ));
    }
    let total_frames = samples.len() / ch;
    let total_frames_u32 = u32::try_from(total_frames).map_err(|_| {
        AssetError::memory_limit("qoa frame count", total_frames as u64, u64::from(u32::MAX))
    })?;

    let num_qoa_frames = total_frames.div_ceil(QOA_FRAME_SAMPLES);
    let full_frame_size = qoa_frame_byte_size(channels, QOA_FRAME_SAMPLES);
    let est_size = QOA_HEADER_BYTES + num_qoa_frames.saturating_mul(full_frame_size);
    if est_size > MAX_COOKED_BYTES {
        return Err(AssetError::memory_limit(
            "qoa output",
            est_size as u64,
            MAX_COOKED_BYTES as u64,
        ));
    }

    let mut out = Vec::with_capacity(est_size);
    // 8-byte QOA file header: magic "qoaf" + total samples per channel (BE u32).
    out.extend_from_slice(&QOA_MAGIC);
    out.extend_from_slice(&total_frames_u32.to_be_bytes());

    let mut lms: Vec<QoaLms> = vec![QoaLms::initial(); ch];
    let mut prev_sf: Vec<usize> = vec![0; ch];

    let mut frame_start = 0usize;
    while frame_start < total_frames {
        let frame_samples = (total_frames - frame_start).min(QOA_FRAME_SAMPLES);
        let fsize = qoa_frame_byte_size(channels, frame_samples);

        // 8-byte QOA frame header (BE):
        // channels (u8) | sample_rate (u24) | fsamples (u16) | fsize (u16)
        let sr_bytes = sample_rate.to_be_bytes();
        out.push(channels as u8);
        out.extend_from_slice(&sr_bytes[1..4]);
        out.extend_from_slice(&(frame_samples as u16).to_be_bytes());
        out.extend_from_slice(&(fsize as u16).to_be_bytes());

        // Per-channel 16-byte LMS state snapshot (history[4] i16 BE + weights[4] i16 BE).
        for state in &mut lms {
            state.clamp_to_i16();
            for &h in &state.history {
                out.extend_from_slice(&(h as i16).to_be_bytes());
            }
            for &w in &state.weights {
                out.extend_from_slice(&(w as i16).to_be_bytes());
            }
        }

        // Encode 20-sample slices interleaved across channels.
        let mut s_idx = 0usize;
        while s_idx < frame_samples {
            let slice_len = (frame_samples - s_idx).min(QOA_SLICE_LEN);

            for c in 0..ch {
                let mut best_rank = u64::MAX;
                let mut best_slice = 0u64;
                let mut best_lms = lms[c];
                let mut best_sf = 0usize;

                for sfi in 0..16usize {
                    let sf_idx = (sfi + prev_sf[c]) & 15;
                    let mut cand_lms = lms[c];
                    let mut slice_bits = sf_idx as u64;
                    let mut current_rank = 0u64;

                    for si in 0..slice_len {
                        let sample = i32::from(samples[(frame_start + s_idx + si) * ch + c]);
                        let predicted = cand_lms.predict();
                        let residual = sample - predicted;
                        let scaled = qoa_div(residual, sf_idx);
                        let clamped = scaled.clamp(-8, 8);
                        let quantized = QOA_QUANT_TAB[(clamped + 8) as usize];
                        let dequantized = QOA_DEQUANT_TAB[sf_idx][usize::from(quantized)];
                        let reconstructed = qoa_clamp_i16(predicted + dequantized);

                        let weights_sum: i64 = cand_lms
                            .weights
                            .iter()
                            .map(|&w| i64::from(w) * i64::from(w))
                            .sum();
                        let weights_penalty = ((weights_sum >> 18) - 0x8FF).max(0) as u64;
                        let error = i64::from(sample - reconstructed);
                        let err_sq = (error * error) as u64;
                        current_rank = current_rank
                            .saturating_add(err_sq)
                            .saturating_add(weights_penalty.saturating_mul(weights_penalty));
                        if current_rank > best_rank {
                            break;
                        }

                        cand_lms.update(reconstructed, dequantized);
                        slice_bits = (slice_bits << 3) | u64::from(quantized);
                    }

                    if current_rank < best_rank {
                        best_rank = current_rank;
                        best_slice = slice_bits;
                        best_lms = cand_lms;
                        best_sf = sf_idx;
                    }
                }

                prev_sf[c] = best_sf;
                lms[c] = best_lms;
                best_slice <<= (QOA_SLICE_LEN - slice_len) * 3;
                out.extend_from_slice(&best_slice.to_be_bytes());
            }

            s_idx += QOA_SLICE_LEN;
        }

        frame_start += frame_samples;
    }

    Ok(out)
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
    if first_channels == 0 || first_fsamples == 0 || first_fsize < QOA_FRAME_HEADER_BYTES {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            "invalid first QOA frame header",
        ));
    }

    let frame_idx = (target_frame as usize) / first_fsamples;
    let sample_in_frame = (target_frame as usize) % first_fsamples;
    let byte_offset = QOA_HEADER_BYTES
        .checked_add(frame_idx.saturating_mul(first_fsize))
        .ok_or_else(|| AssetError::corrupt_cooked("QOA", "seek byte offset overflow"))?;
    if byte_offset + QOA_FRAME_HEADER_BYTES > bytes.len() {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!(
                "computed seek offset {byte_offset} exceeds QOA buffer ({})",
                bytes.len()
            ),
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
/// [`MAX_AUDIO_SAMPLES`] before allocating.
pub fn decode_qoa_samples(bytes: &[u8]) -> AssetResult<Vec<i16>> {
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
    if first_channels == 0 || first_channels > usize::from(MAX_AUDIO_CHANNELS) {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            format!("invalid QOA channel count {first_channels}"),
        ));
    }
    let expected_samples = total_frames.checked_mul(first_channels).ok_or_else(|| {
        AssetError::memory_limit("qoa decode", u64::MAX, MAX_AUDIO_SAMPLES as u64)
    })?;
    if expected_samples > MAX_AUDIO_SAMPLES {
        return Err(AssetError::memory_limit(
            "qoa decode",
            expected_samples as u64,
            MAX_AUDIO_SAMPLES as u64,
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
    if offset + QOA_FRAME_HEADER_BYTES > bytes.len() {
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

    if channels == 0 || channels > MAX_AUDIO_CHANNELS || sample_rate == 0 || frame_samples == 0 {
        return Err(AssetError::corrupt_cooked(
            "QOA",
            "invalid QOA frame header values",
        ));
    }
    let expected_fsize = qoa_frame_byte_size(channels, frame_samples);
    if fsize != expected_fsize || offset + fsize > bytes.len() {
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

    let mut pcm = vec![0_i16; frame_samples * ch];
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

    Ok((channels, sample_rate, pcm, offset + fsize))
}

fn cooked_path_for_tier(ctx: &IngestContext, tier: CookQuality, file_name: &str) -> String {
    let hex_part = ctx
        .content_hash
        .strip_prefix("b3_")
        .unwrap_or(&ctx.content_hash);
    let short = if hex_part.len() > 16 {
        &hex_part[..16]
    } else {
        hex_part
    };
    format!(".tethys/cooked/{short}/{}/{file_name}", tier.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::IngestOptions;
    use std::path::PathBuf;

    fn make_wav_sine_i16(sample_rate: u32, channels: u16, frames: usize, freq_hz: f32) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for f in 0..frames {
                let t = (f as f32) / (sample_rate as f32);
                let val = ((2.0 * core::f32::consts::PI * freq_hz * t).sin() * 20000.0) as i16;
                for c in 0..channels {
                    let s = if c == 0 { val } else { val / 2 };
                    writer.write_sample(s).unwrap();
                }
            }
            writer.finalize().unwrap();
        }
        cursor.into_inner()
    }

    fn append_wav_smpl_chunk(wav: &mut Vec<u8>, loop_start: u32, loop_end: u32) {
        let mut smpl = vec![0u8; 60];
        smpl[28..32].copy_from_slice(&1_u32.to_le_bytes()); // num_sample_loops = 1
        smpl[44..48].copy_from_slice(&loop_start.to_le_bytes());
        smpl[48..52].copy_from_slice(&loop_end.to_le_bytes());
        wav.extend_from_slice(b"smpl");
        wav.extend_from_slice(&(smpl.len() as u32).to_le_bytes());
        wav.extend_from_slice(&smpl);
        // Update RIFF chunk size (total length - 8)
        let riff_size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
    }

    fn test_ctx(asset_id: &str) -> IngestContext {
        IngestContext::new(
            PathBuf::from("/tmp/tethys_audio_test"),
            asset_id,
            "b3_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            IngestOptions::default(),
        )
    }

    #[test]
    fn wav_short_sfx_pcm16_resampling_and_smpl_loop_points() {
        // 0.25 s at 22050 Hz -> resampled to 48000 Hz (~12000 frames), < 1.0 s => Pcm16
        let mut wav = make_wav_sine_i16(22_050, 1, 5_512, 440.0);
        append_wav_smpl_chunk(&mut wav, 1_102, 4_410);

        let ctx = test_ctx("audio/hit_01.wav");
        let res = ingest_audio(&ctx, &wav).unwrap();
        let aud = res.artifacts.audio.as_ref().unwrap();
        assert_eq!(aud.sample_rate, CANONICAL_AUDIO_SAMPLE_RATE);
        assert_eq!(aud.channels, 1);
        assert_eq!(aud.encoding, AudioEncoding::Pcm16);
        assert!((aud.total_frames as i64 - 12_000).abs() <= 2);
        assert!(aud.loop_start_frame.is_some());
        assert!(aud.loop_end_frame.unwrap() > aud.loop_start_frame.unwrap());
        assert_eq!(
            res.manifest.audio.as_ref().unwrap().encoding,
            AudioEncoding::Pcm16
        );

        // Verify .taudio binary round-trip
        let encoded = aud.encode_bytes().unwrap();
        assert_eq!(&CookedAudio::decode_bytes(&encoded).unwrap(), aud);
    }

    #[test]
    fn wav_streamable_qoa_roundtrip_snr_and_o1_seek() {
        // 1.2 s stereo at 48 kHz (57_600 frames >= 48_000) => QOA fixed-frame encoding!
        let frames = 57_600usize;
        let wav = make_wav_sine_i16(48_000, 2, frames, 440.0);
        let ctx = test_ctx("audio/bgm_theme.wav");
        let res = ingest_audio(&ctx, &wav).unwrap();

        let aud = res.artifacts.audio.as_ref().unwrap();
        assert_eq!(aud.encoding, AudioEncoding::Qoa);
        assert_eq!(aud.total_frames, frames as u64);
        assert_eq!(aud.channels, 2);
        assert_eq!(aud.sample_rate, 48_000);
        assert_eq!(&aud.payload[..4], &QOA_MAGIC);

        // Decode QOA stream and verify exact sample count + high SNR (> 30 dB on sine wave).
        let decoded = decode_qoa_samples(&aud.payload).unwrap();
        assert_eq!(decoded.len(), frames * 2);

        let mut signal_power = 0.0_f64;
        let mut noise_power = 0.0_f64;
        for f in 0..frames {
            let t = (f as f32) / 48_000.0;
            let orig_l = ((2.0 * core::f32::consts::PI * 440.0 * t).sin() * 20000.0) as i16;
            let orig_r = orig_l / 2;
            let dl = f64::from(orig_l) - f64::from(decoded[f * 2]);
            let dr = f64::from(orig_r) - f64::from(decoded[f * 2 + 1]);
            signal_power += f64::from(orig_l).powi(2) + f64::from(orig_r).powi(2);
            noise_power += dl * dl + dr * dr;
        }
        let snr_db = 10.0 * (signal_power / noise_power.max(1e-9)).log10();
        assert!(snr_db > 30.0, "QOA SNR ({snr_db:.2} dB) must be > 30 dB");

        // Verify O(1) seek math lands on exact matching decoded samples!
        let target_frame = 25_000_u64;
        let (byte_off, sample_in_frame) =
            qoa_seek_frame_offset(&aud.payload, target_frame).unwrap();
        assert_eq!(
            byte_off,
            QOA_HEADER_BYTES
                + ((target_frame as usize) / QOA_FRAME_SAMPLES)
                    * qoa_frame_byte_size(2, QOA_FRAME_SAMPLES)
        );
        assert_eq!(sample_in_frame, (target_frame as usize) % QOA_FRAME_SAMPLES);

        let (ch, sr, frame_pcm) = decode_qoa_frame_at(&aud.payload, byte_off).unwrap();
        assert_eq!(ch, 2);
        assert_eq!(sr, 48_000);
        assert_eq!(
            frame_pcm[sample_in_frame * 2],
            decoded[(target_frame as usize) * 2]
        );
        assert_eq!(
            frame_pcm[sample_in_frame * 2 + 1],
            decoded[(target_frame as usize) * 2 + 1]
        );
    }

    #[test]
    fn malformed_ogg_and_oversized_wav_rejected_cleanly() {
        let ctx_ogg = test_ctx("audio/broken.ogg");
        let err = ingest_audio(&ctx_ogg, b"not a valid ogg vorbis stream").unwrap_err();
        assert_eq!(err.code(), "ERR_ASSET_PARSE");

        // Craft a WAV header claiming 200M samples (exceeds MAX_AUDIO_SAMPLES) with tiny payload.
        let mut bomb_wav = make_wav_sine_i16(48_000, 1, 16, 440.0);
        // Find "data" chunk and patch its byte length to 400_000_000 bytes (200M i16 samples).
        let data_pos = bomb_wav
            .windows(4)
            .position(|w| w == b"data")
            .expect("data chunk");
        bomb_wav[data_pos + 4..data_pos + 8].copy_from_slice(&400_000_000_u32.to_le_bytes());

        let ctx_wav = test_ctx("audio/bomb.wav");
        let wav_err = ingest_audio(&ctx_wav, &bomb_wav).unwrap_err();
        assert_eq!(wav_err.code(), "ERR_ASSET_MEMORY_LIMIT");
    }

    #[test]
    fn ogg_decoded_sample_limit_matches_wav_ten_minute_stereo_budget() {
        // 10-minute (600 s) stereo 48 kHz track = 28_800_000 frames = 57_600_000 interleaved
        // samples (> 32M old cap, <= 64M MAX_AUDIO_SAMPLES cap).
        let ten_min_stereo_frames = 600_u64 * u64::from(CANONICAL_AUDIO_SAMPLE_RATE);
        let ten_min_stereo_samples = (ten_min_stereo_frames as usize) * 2;
        assert_eq!(
            check_ogg_decoded_sample_budget(0, ten_min_stereo_samples).unwrap(),
            ten_min_stereo_samples
        );
        validate_audio_duration_and_resampled_budget(
            "ogg",
            ten_min_stereo_frames,
            2,
            CANONICAL_AUDIO_SAMPLE_RATE,
        )
        .unwrap();

        // Exceeding MAX_AUDIO_SAMPLES (or overflowing usize) fails with ERR_ASSET_MEMORY_LIMIT.
        assert_eq!(
            check_ogg_decoded_sample_budget(MAX_AUDIO_SAMPLES, 1)
                .unwrap_err()
                .code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );
        assert_eq!(
            check_ogg_decoded_sample_budget(usize::MAX, 1)
                .unwrap_err()
                .code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );

        // Compressed byte streaming guard still enforces its hard byte cap.
        let exceeded = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let data = [0u8; 32];
        let mut cur = BoundedSeekCursor::new(&data, 16, std::sync::Arc::clone(&exceeded));
        let mut buf = [0u8; 16];
        assert_eq!(cur.read(&mut buf).unwrap(), 16);
        assert!(!exceeded.load(std::sync::atomic::Ordering::Acquire));
        assert!(cur.read(&mut buf).is_err());
        assert!(exceeded.load(std::sync::atomic::Ordering::Acquire));
    }
}
