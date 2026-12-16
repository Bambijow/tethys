//! Pure-Rust deterministic text measurement providers for headless UI layout.
//!
//! All built-in metrics rely strictly on IEEE-754 arithmetic with zero OS/font-engine queries
//! and zero transcendental math calls, guaranteeing bit-identical layout across `x86_64` and
//! `aarch64`.

use tethys_core::StateHasher;
use tethys_core::math::canonicalize_zero_f32;

use crate::error::{SimError, SimResult};
use crate::ui::schema::UiTextSpec;

/// Default character advance ratio (`width / font_size`) for [`DeterministicMonospaceMetrics`].
pub const DEFAULT_MONOSPACE_ADVANCE_RATIO: f32 = 0.6;

/// Default line height ratio (`line_height / font_size`) for [`DeterministicMonospaceMetrics`].
pub const DEFAULT_MONOSPACE_LINE_HEIGHT_RATIO: f32 = 1.2;

/// Pluggable pure-Rust text measurement contract consumed by [`crate::ui::UiTree`].
///
/// Implementations must be deterministic across platforms and include any configuration that
/// affects layout measurements inside [`Self::metrics_hash`].
pub trait TextMetricsProvider: Send + Sync + core::fmt::Debug {
    /// Measures `[width, height]` in logical pixels for `text` under optional `available_width`
    /// (`Some(0.0)` for `MinContent`, `None` for `MaxContent`, `Some(w)` for definite width) and
    /// optional `known_width` / `known_height` constraints from the layout engine.
    fn measure(
        &self,
        text: &UiTextSpec,
        available_width: Option<f32>,
        known_width: Option<f32>,
        known_height: Option<f32>,
    ) -> [f32; 2];

    /// Feeds canonical provider parameters into a [`StateHasher`] so changes in text metrics
    /// visibly perturb [`crate::ui::UiTree::hash_state`].
    fn metrics_hash(&self, hasher: &mut StateHasher);
}

/// Deterministic monospace text measurement provider using pure IEEE-754 arithmetic.
///
/// Defaults to `default_advance_ratio = 0.6` and `default_line_height_ratio = 1.2`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DeterministicMonospaceMetrics {
    /// Fallback character advance multiplier (`char_width = font_size * ratio`).
    pub default_advance_ratio: f32,
    /// Fallback line-height multiplier (`line_height = font_size * ratio`).
    pub default_line_height_ratio: f32,
}

impl Default for DeterministicMonospaceMetrics {
    fn default() -> Self {
        Self {
            default_advance_ratio: DEFAULT_MONOSPACE_ADVANCE_RATIO,
            default_line_height_ratio: DEFAULT_MONOSPACE_LINE_HEIGHT_RATIO,
        }
    }
}

impl DeterministicMonospaceMetrics {
    /// Constructs a validated [`DeterministicMonospaceMetrics`] instance, rejecting non-finite
    /// or non-positive ratios.
    pub fn new(default_advance_ratio: f32, default_line_height_ratio: f32) -> SimResult<Self> {
        if !default_advance_ratio.is_finite() || default_advance_ratio <= 0.0 {
            return Err(SimError::InvalidUiStyle {
                reason: "default_advance_ratio must be finite and positive",
            });
        }
        if !default_line_height_ratio.is_finite() || default_line_height_ratio <= 0.0 {
            return Err(SimError::InvalidUiStyle {
                reason: "default_line_height_ratio must be finite and positive",
            });
        }
        Ok(Self {
            default_advance_ratio: canonicalize_zero_f32(default_advance_ratio),
            default_line_height_ratio: canonicalize_zero_f32(default_line_height_ratio),
        })
    }
}

impl TextMetricsProvider for DeterministicMonospaceMetrics {
    fn measure(
        &self,
        text: &UiTextSpec,
        available_width: Option<f32>,
        known_width: Option<f32>,
        known_height: Option<f32>,
    ) -> [f32; 2] {
        let kw = known_width.filter(|v| v.is_finite()).map(|v| v.max(0.0));
        let kh = known_height.filter(|v| v.is_finite()).map(|v| v.max(0.0));

        if text.content.is_empty() {
            return [
                canonicalize_zero_f32(kw.unwrap_or(0.0)),
                canonicalize_zero_f32(kh.unwrap_or(0.0)),
            ];
        }

        let font_size = if text.font_size.is_finite() {
            text.font_size.max(0.0)
        } else {
            0.0
        };
        let advance_ratio = text
            .advance_ratio
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or_else(|| {
                if self.default_advance_ratio.is_finite() && self.default_advance_ratio > 0.0 {
                    self.default_advance_ratio
                } else {
                    DEFAULT_MONOSPACE_ADVANCE_RATIO
                }
            });
        let line_height_ratio = text
            .line_height_ratio
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or_else(|| {
                if self.default_line_height_ratio.is_finite()
                    && self.default_line_height_ratio > 0.0
                {
                    self.default_line_height_ratio
                } else {
                    DEFAULT_MONOSPACE_LINE_HEIGHT_RATIO
                }
            });

        let char_advance = font_size * advance_ratio;
        let line_height = font_size * line_height_ratio;

        let aw = available_width
            .filter(|v| v.is_finite())
            .map(|v| v.max(0.0));
        let wrap_limit = match (aw, kw) {
            (Some(a), Some(k)) => Some(a.min(k)),
            (Some(a), None) => Some(a),
            (None, Some(k)) => Some(k),
            (None, None) => None,
        };

        let mut max_line_chars: usize = 0;
        let mut total_lines: usize = 0;

        for raw_line in text.content.split('\n') {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if !text.wrap || wrap_limit.is_none() {
                max_line_chars = max_line_chars.max(line.chars().count());
                total_lines += 1;
                continue;
            }

            let limit = wrap_limit.unwrap_or(f32::INFINITY);
            let mut words = line.split_whitespace();
            let Some(first_word) = words.next() else {
                // Blank or whitespace-only explicit line still occupies one line height.
                total_lines += 1;
                continue;
            };

            let mut current_chars = first_word.chars().count();
            for word in words {
                let word_chars = word.chars().count();
                let candidate_chars = current_chars + 1 + word_chars;
                let candidate_width = (candidate_chars as f32) * char_advance;
                if candidate_width <= limit {
                    current_chars = candidate_chars;
                } else {
                    max_line_chars = max_line_chars.max(current_chars);
                    total_lines += 1;
                    current_chars = word_chars;
                }
            }
            max_line_chars = max_line_chars.max(current_chars);
            total_lines += 1;
        }

        let intrinsic_w = (max_line_chars as f32) * char_advance;
        let intrinsic_h = (total_lines as f32) * line_height;
        let final_w = kw.unwrap_or(intrinsic_w);
        let final_h = kh.unwrap_or(intrinsic_h);

        [
            canonicalize_zero_f32(final_w),
            canonicalize_zero_f32(final_h),
        ]
    }

    fn metrics_hash(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.ui.monospace_metrics.v1");
        hasher.update_f32_canonical(self.default_advance_ratio);
        hasher.update_f32_canonical(self.default_line_height_ratio);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_string_measures_canonical_zero_unless_known_dimensions_set() {
        let metrics = DeterministicMonospaceMetrics::default();
        let empty = UiTextSpec::new("");
        let size = metrics.measure(&empty, None, None, None);
        assert_eq!(size[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(size[1].to_bits(), 0.0_f32.to_bits());

        let known = metrics.measure(&empty, None, Some(-0.0), Some(32.0));
        assert_eq!(known[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(known[1], 32.0);
    }

    #[test]
    fn explicit_newlines_and_greedy_word_wrap_work_for_min_max_and_definite() {
        let metrics = DeterministicMonospaceMetrics::new(0.5, 1.0).unwrap();
        let text = UiTextSpec {
            content: "Hello wonderful world".to_owned(),
            font_size: 20.0, // char_advance = 10.0, line_height = 20.0
            line_height_ratio: None,
            advance_ratio: None,
            wrap: true,
        };

        // MaxContent (available_width = None): single line of 21 chars => 210 x 20
        assert_eq!(metrics.measure(&text, None, None, None), [210.0, 20.0]);

        // MinContent (available_width = Some(0.0)): longest word "wonderful" (9 chars) => 90 x 60
        assert_eq!(metrics.measure(&text, Some(0.0), None, None), [90.0, 60.0]);

        // Definite 160.0: "Hello wonderful" (150 <= 160), then "world" (50) => 150 x 40
        assert_eq!(
            metrics.measure(&text, Some(160.0), None, None),
            [150.0, 40.0]
        );

        // Explicit newlines with wrap disabled
        let multiline = UiTextSpec {
            content: "ab\ncdef\ng".to_owned(),
            font_size: 20.0,
            line_height_ratio: None,
            advance_ratio: None,
            wrap: false,
        };
        assert_eq!(
            metrics.measure(&multiline, Some(10.0), None, None),
            [40.0, 60.0]
        );
    }

    #[test]
    fn metrics_hash_reflects_ratio_changes() {
        let a = DeterministicMonospaceMetrics::default();
        let b = DeterministicMonospaceMetrics::new(0.75, 1.2).unwrap();

        let mut ha = StateHasher::new();
        a.metrics_hash(&mut ha);
        let mut hb = StateHasher::new();
        b.metrics_hash(&mut hb);
        assert_ne!(ha.finish(), hb.finish());
    }
}
