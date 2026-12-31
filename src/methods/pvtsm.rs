use std::f64::consts::TAU;

use ndarray::Array1;
use rayon::prelude::*;
use ruststft::{Complex, Istft, Stft, Window};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;
use crate::methods::warpcoder::TimeMap;
use crate::methods::whole_phase_vocoder::{PhaseLocking, frame_o_koder};

#[derive(Debug, Clone, Copy, clap::Args)]
pub struct PvTsmOptions {
    pub window_size: usize,
    pub synthesis_hop_size: usize,
    #[arg(value_enum, default_value_t)]
    pub phase_locking: PhaseLocking,
}

/// Non-linear time-scaling with a constant synthesis hop, where τ⁻¹ decides where each analysis frame
/// is taken from, so the analysis hop varies between frames.
///
/// Follows section 7.1 of <https://www.mdpi.com/2076-3417/6/2/57> and
/// <https://www.audiolabs-erlangen.com/content/resources/MIR/TSMtoolbox/pvTSM.m>
pub struct PvTsmMethod;

impl MethodInterface for PvTsmMethod {
    type Options = PvTsmOptions;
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
                stretch_a_channel(
                    options.window_size,
                    options.synthesis_hop_size,
                    options.phase_locking,
                    signal,
                    time_map.tau(signal.len() as f64).round() as usize,
                    &inverse_time_map,
                )
            })
            .collect()
    }
}

fn stretch_a_channel(
    window_size: usize,
    synthesis_hop_size: usize,
    phase_locking: PhaseLocking,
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

    // we place the analysis frames ourselves, so the hop of the stft is not used
    let mut stft = Stft::builder()
        .window(squared_hann_window.clone())
        .hop_size(synthesis_hop_size)
        .build()
        .unwrap();
    let mut istft = Istft::builder()
        .window(squared_hann_window)
        .hop_size(synthesis_hop_size)
        .center(false)
        .build()
        .unwrap();

    // zero padding, so that each frame is centered on its position
    let mut padded = vec![0.0; window_size / 2];
    padded.extend_from_slice(audio);
    padded.resize(audio.len() + window_size, 0.0);

    let bin_count = stft.n_freqs();
    let mut column = vec![Complex::new(0.0, 0.0); bin_count];

    // analysis angle
    let mut prev_xangle = Array1::zeros(bin_count);
    // synthesis angle
    let mut prev_yangle = None;
    let mut previous_position: Option<usize> = None;

    // k is the frequency bin index
    let omega_k = Array1::from_iter((0..bin_count).map(|k| TAU * k as f64 / window_size as f64));

    for m in 0..=output_len / synthesis_hop_size {
        let output_position = (m * synthesis_hop_size) as f64;
        let mut position = inverse_time_map.tau(output_position).round() as usize;
        // Ra
        let analysis_hop_size = match previous_position {
            // we need to move at least one sample to have a phase advance to measure
            Some(previous) => {
                position = position.max(previous + 1).min(audio.len());
                (position - previous).max(1)
            }
            None => synthesis_hop_size,
        };
        previous_position = Some(position);

        stft.reset();
        stft.append(&padded[position..position + window_size]);
        stft.process_into(&mut column).unwrap();
        let mag = Array1::from_iter(column.iter().map(|bin| bin.norm()));
        let xangle = Array1::from_iter(column.iter().map(|bin| bin.arg()));

        // Where τ does not stretch, drop the accumulated phase offsets to leave the audio unchanged
        let local_ratio =
            inverse_time_map.tau(output_position + 1.0) - inverse_time_map.tau(output_position);
        if (local_ratio - 1.0).abs() < 1e-6 {
            prev_yangle = None;
        }

        let yangle = frame_o_koder(
            analysis_hop_size,
            synthesis_hop_size,
            &mut prev_xangle,
            &mut prev_yangle,
            &omega_k,
            &(&omega_k * analysis_hop_size as f64),
            &mag,
            xangle,
            matches!(phase_locking, PhaseLocking::Identity),
        );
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

    fn warp(phase_locking: PhaseLocking, markers: &[(f64, f64)], signal: Vec<f64>) -> Vec<f64> {
        let options = PvTsmOptions {
            window_size: 256,
            synthesis_hop_size: 32,
            phase_locking,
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
        PvTsmMethod::process(&options, &markers, spec, &[signal]).remove(0)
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
        let output = warp(PhaseLocking::None, &[(1.0, 1.5), (2.0, 2.0)], signal);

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
            let output = warp(phase_locking, &[(0.5, 0.75)], signal.clone());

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
        let output = warp(PhaseLocking::None, &[(0.01, 1.0)], vec![0.5; 800]);

        assert!(output.iter().all(|sample| sample.is_finite()));
    }
}
