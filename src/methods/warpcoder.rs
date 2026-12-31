use std::f64::consts::TAU;

use ndarray::Array1;
use rayon::prelude::*;
use ruststft::{Complex, Istft, Window};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;
use crate::methods::dynamic_stft::DynamicStft;
use crate::methods::whole_phase_vocoder::{PhaseLocking, frame_o_koder, identity_phase_locking};

/// The time-stretch function τ, which maps input sample positions to output sample positions
/// using linear interpolation between the matched markers.
pub(crate) struct TimeMap {
    anchors: Vec<(f64, f64)>,
}

impl TimeMap {
    pub(crate) fn new(time_markers_map: &[MatchedMarker], sample_rate: u32) -> Self {
        let mut anchors = vec![(0.0, 0.0)];
        for (source_time, target_marker) in time_markers_map {
            let anchor = (
                (source_time.as_secs_f64() * f64::from(sample_rate)).round(),
                (target_marker.t().as_secs_f64() * f64::from(sample_rate)).round(),
            );
            let previous = anchors.last().unwrap();
            if anchor.0 > previous.0 && anchor.1 > previous.1 {
                anchors.push(anchor);
            } else if anchor != *previous {
                log::warn!(
                    "Ignoring marker {:?} ({source_time:?} -> {:?}), because time does not increase in both source and target",
                    target_marker.name(),
                    target_marker.t(),
                );
            }
        }
        Self { anchors }
    }

    /// τ(position); after the last marker nothing is stretched.
    pub(crate) fn tau(&self, position: f64) -> f64 {
        let next = self
            .anchors
            .partition_point(|&(input, _)| input <= position);
        if let Some(&(input_end, output_end)) = self.anchors.get(next) {
            let (input_start, output_start) = self.anchors[next - 1];
            output_start
                + (position - input_start) * (output_end - output_start) / (input_end - input_start)
        } else {
            // No stretch after last marker,
            // but it needs to be relative to the last anchor point
            let (input, output) = self.anchors[next - 1];
            output + (position - input)
        }
    }

    /// τ⁻¹, which maps output sample positions back to input sample positions
    pub(crate) fn inverse(&self) -> Self {
        Self {
            anchors: self
                .anchors
                .iter()
                .map(|&(input, output)| (output, input))
                .collect(),
        }
    }

    /// The largest local stretch ratio
    pub(crate) fn max_ratio(&self) -> f64 {
        self.anchors
            .windows(2)
            .map(|pair| (pair[1].1 - pair[0].1) / (pair[1].0 - pair[0].0))
            .reduce(f64::max)
            .unwrap_or(1.0)
    }
}

#[derive(Debug, Clone, Copy, clap::Args)]
pub struct WarpCoderOptions {
    pub window_size: usize,
    pub synthesis_hop_size: usize,
    #[arg(value_enum, default_value_t)]
    pub phase_locking: PhaseLocking,
    #[arg(value_enum, default_value_t)]
    pub phase_correction: PhaseCorrection,
}

/// How the output phase is chosen where the stretch changes
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
pub enum PhaseCorrection {
    #[default]
    /// Never drop the accumulated phase, so the phase is always propagated
    Keep,
    /// Blend the analysis and propagated phase over a range around no stretch
    Blend,
}

/// Non-linear time-scaling with a constant synthesis hop, where τ⁻¹ decides where each analysis frame
/// is taken from, so the analysis hop varies between frames.
///
/// Based on section 7.1 of <https://www.mdpi.com/2076-3417/6/2/57>
pub struct WarpCoderMethod;

impl MethodInterface for WarpCoderMethod {
    type Options = WarpCoderOptions;
    type S = f64;

    fn process(
        options: &Self::Options,
        time_markers_map: &[MatchedMarker],
        audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>> {
        let time_map = TimeMap::new(time_markers_map, audio_spec.rate());
        let inverse_time_map = time_map.inverse();

        // compression makes the analysis hop larger than the synthesis hop
        let max_analysis_hop_size =
            options.synthesis_hop_size as f64 * inverse_time_map.max_ratio().max(1.0);
        if max_analysis_hop_size > options.window_size as f64 / 3.0 {
            log::warn!(
                "Analysis hop size reaches {max_analysis_hop_size:.0}, more than a third of the window size {}; expect artifacts",
                options.window_size,
            );
        }

        audio
            .par_iter()
            .map(|signal| {
                let output_len = time_map.tau(signal.len() as f64).round() as usize;
                stretch_a_channel(
                    options.window_size,
                    options.synthesis_hop_size,
                    options.phase_locking,
                    options.phase_correction,
                    signal,
                    output_len,
                    &inverse_time_map,
                )
            })
            .collect()
    }
}

/// Stretch deviation from 1 at which the output phase is fully propagated, instead of kept from analysis.
const IDENTITY_BLEND_RANGE: f64 = 0.1;

/// Blends two phase fields per bin by summing weighted unit phasors, so there is no wrap-around jump.
fn blend_phases(
    identity: &Array1<f64>,
    propagated: &Array1<f64>,
    identity_weight: f64,
) -> Array1<f64> {
    Array1::from_iter(identity.iter().zip(propagated.iter()).map(|(&a, &b)| {
        (Complex::from_polar(identity_weight, a) + Complex::from_polar(1.0 - identity_weight, b))
            .arg()
    }))
}

fn stretch_a_channel(
    window_size: usize,
    synthesis_hop_size: usize,
    phase_locking: PhaseLocking,
    phase_correction: PhaseCorrection,
    audio: &[f64],
    output_len: usize,
    inverse_time_map: &TimeMap,
) -> Vec<f64> {
    // otherwise the last frames do not cover the end of the output
    assert!(synthesis_hop_size <= window_size / 2);

    // H(N)
    let squared_hann_window = Window::from_coefficients(
        Window::<f64>::hann(window_size)
            .coefficients()
            .iter()
            .map(|coefficient| coefficient.sqrt())
            .collect(),
    );

    let mut stft = DynamicStft::new(squared_hann_window.clone(), audio);
    let mut istft = Istft::builder()
        .window(squared_hann_window)
        .hop_size(synthesis_hop_size)
        .center(false)
        .build()
        .unwrap();

    let bin_count = stft.bin_count();
    let mut column = vec![Complex::ZERO; bin_count];

    // analysis angle
    let mut prev_xangle = Array1::zeros(bin_count);
    // synthesis angle
    let mut prev_yangle = None;
    let mut previous_position = 0;

    // k is the frequency bin index
    let omega_k = Array1::from_iter((0..bin_count).map(|k| TAU * k as f64 / window_size as f64));

    for m in 0..=output_len / synthesis_hop_size {
        let output_position = (m * synthesis_hop_size) as f64;
        let mut position = inverse_time_map.tau(output_position).round() as usize;
        if m > 0 {
            // we need to move at least one sample to have a phase advance to measure
            let advanced = position.max(previous_position + 1);
            let drift = advanced - position;
            if drift > 0 {
                log::warn!(
                    "Extreme compression: analysis is forced {drift} samples past the time map, expect artifacts"
                );
            }
            position = advanced.min(audio.len());
        }
        stft.process_into(position, &mut column).unwrap();
        let mag = Array1::from_iter(column.iter().map(|bin| bin.norm()));
        let xangle = Array1::from_iter(column.iter().map(|bin| bin.arg()));
        // Ra
        let analysis_hop_size = if position > previous_position {
            position - previous_position
        } else {
            // It stalls at the first frame and at the very end of the audio,
            // where we fall back to Hs so the phase estimate stays finite.
            synthesis_hop_size
        };
        previous_position = position;

        // the propagated phase is always tracked, so the phase state stays continuous
        let yangle = match phase_correction {
            PhaseCorrection::Keep => frame_o_koder(
                analysis_hop_size,
                synthesis_hop_size,
                &mut prev_xangle,
                &mut prev_yangle,
                &omega_k,
                &(&omega_k * analysis_hop_size as f64),
                &mag,
                xangle.clone(),
                matches!(phase_locking, PhaseLocking::Identity),
            ),
            // TODO: review
            PhaseCorrection::Blend => {
                let propagated = frame_o_koder(
                    analysis_hop_size,
                    synthesis_hop_size,
                    &mut prev_xangle,
                    &mut prev_yangle,
                    &omega_k,
                    &(&omega_k * analysis_hop_size as f64),
                    &mag,
                    xangle.clone(),
                    matches!(phase_locking, PhaseLocking::Identity),
                );
                // Local slope of τ⁻¹: 1 means the audio is not stretched here
                let local_ratio = inverse_time_map.tau(output_position + 1.0)
                    - inverse_time_map.tau(output_position);
                // Near 1 we keep the analysis phase so the audio is unchanged, further away we use the
                // propagated phase. Blending between them avoids a hard edge where the stretch starts or stops.
                let identity_weight =
                    1.0 - ((local_ratio - 1.0).abs() / IDENTITY_BLEND_RANGE).min(1.0);
                let yangle = blend_phases(&xangle, &propagated, identity_weight);
                if matches!(phase_locking, PhaseLocking::Identity) {
                    identity_phase_locking(&mag, &xangle, &yangle)
                } else {
                    yangle
                }
            }
        };
        let ys = mag
            .iter()
            .zip(yangle.iter())
            .map(|(&mag, &angle)| Complex::from_polar(mag, angle))
            .collect::<Vec<_>>();
        istft.process_column(&ys).unwrap();
    }

    // the istft is not centered so that it keeps the tail, and we trim the start padding ourselves
    istft
        .finish()
        .into_iter()
        .skip(window_size / 2)
        .take(output_len)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use symphonia::core::audio::Channels;

    use super::*;
    use crate::markers::TimeMarker;

    fn warp(
        phase_locking: PhaseLocking,
        phase_correction: PhaseCorrection,
        markers: &[(f64, f64)],
        signal: Vec<f64>,
    ) -> Vec<f64> {
        let options = WarpCoderOptions {
            window_size: 256,
            synthesis_hop_size: 32,
            phase_locking,
            phase_correction,
        };
        let markers = markers
            .iter()
            .map(|&(source, target)| {
                (
                    Duration::from_secs_f64(source),
                    TimeMarker::new("marker", Duration::from_secs_f64(target)),
                )
            })
            .collect::<Vec<_>>();
        let spec = AudioSpec::new(8_000, Channels::Discrete(1));
        WarpCoderMethod::process(&options, &markers, spec, &[signal]).remove(0)
    }

    #[test]
    fn time_map_interpolates_between_increasing_markers() {
        fn marker(source_secs: f64, target_secs: f64) -> MatchedMarker {
            (
                Duration::from_secs_f64(source_secs),
                TimeMarker::new("marker", Duration::from_secs_f64(target_secs)),
            )
        }

        let markers = [
            marker(0.0, 0.0),
            marker(1.0, 2.0),
            marker(2.0, 2.5),
            marker(1.5, 3.0), // goes back in source time, so it is ignored
            marker(3.0, 3.5),
        ];
        let time_map = TimeMap::new(&markers, 10);

        assert_eq!(time_map.tau(5.0), 10.0);
        assert_eq!(time_map.tau(15.0), 22.5);
        assert_eq!(time_map.tau(25.0), 30.0);
        assert_eq!(time_map.tau(40.0), 45.0); // not stretched after the last marker
        assert_eq!(time_map.max_ratio(), 2.0);
    }

    #[test]
    fn events_move_to_their_target_markers() {
        // 500 Hz for the first second, then 1250 Hz
        let signal = (0..16_000)
            .map(|sample| {
                let frequency = if sample < 8_000 { 500.0 } else { 1_250.0 };
                (TAU * frequency * sample as f64 / 8_000.0).sin()
            })
            .collect::<Vec<_>>();

        // the change moves to 1.5 s, while the total length stays the same
        let output = warp(
            PhaseLocking::None,
            PhaseCorrection::Blend,
            &[(1.0, 1.5), (2.0, 2.0)],
            signal,
        );

        assert_eq!(output.len(), 16_000);
        let frequency = |from: usize, to: usize| {
            let cycles = output[from..to]
                .windows(2)
                .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
                .count();
            cycles as f64 * 8_000.0 / (to - from) as f64
        };
        for (from, to, expected) in [
            (800, 11_200, 500.0),
            (11_200, 11_600, 500.0),
            (12_400, 12_800, 1_250.0),
            (12_800, 15_200, 1_250.0),
        ] {
            let actual = frequency(from, to);
            assert!(
                (actual - expected).abs() < expected * 0.06,
                "{from}..{to}: {actual} Hz, expected {expected} Hz"
            );
        }
    }

    #[test]
    fn audio_after_last_marker_is_unchanged() {
        let signal = (0..16_000_u64)
            .map(|sample| (sample * sample * 7_919 % 1_009) as f64 / 1_009.0 - 0.5)
            .collect::<Vec<_>>();

        for phase_locking in [PhaseLocking::None, PhaseLocking::Identity] {
            // stretched up to 0.5 s, which moves to 0.75 s
            let output = warp(
                phase_locking,
                PhaseCorrection::Blend,
                &[(0.5, 0.75)],
                signal.clone(),
            );

            assert_eq!(output.len(), 18_000);
            // skip the half window where stretched frames still overlap
            assert!(
                output[6_128..]
                    .iter()
                    .zip(&signal[4_128..])
                    .all(|(actual, expected)| (actual - expected).abs() < 1e-9)
            );
        }
    }

    #[test]
    fn extreme_stretch_stays_finite() {
        // 100x, so consecutive frames would be read from the same input position
        let output = warp(
            PhaseLocking::None,
            PhaseCorrection::Blend,
            &[(0.01, 1.0)],
            vec![0.5; 800],
        );

        assert!(output.iter().all(|sample| sample.is_finite()));
    }
}
