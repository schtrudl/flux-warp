use std::f64::consts::TAU;

use ndarray::Array1;
use rayon::prelude::*;
use ruststft::{Complex, Istft, Stft, Window};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;

#[derive(Debug, Clone, Copy, clap::Args)]
pub struct WholePhaseVocoderOptions {
    pub window_size: usize,
    pub analysis_hop_size: usize,
    #[arg(value_enum, default_value_t)]
    pub phase_locking: PhaseLocking,
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
pub enum PhaseLocking {
    #[default]
    None,
    Identity,
    Scaled,
}

impl Default for WholePhaseVocoderOptions {
    fn default() -> Self {
        Self {
            window_size: 1024,
            analysis_hop_size: 1024 * 3 / 4,
            phase_locking: PhaseLocking::None,
        }
    }
}

/// A phase vocoder that applies the time-scale ratio from the last matched marker to the full audio.
pub struct WholePhaseVocoderMethod;

impl MethodInterface for WholePhaseVocoderMethod {
    type Options = WholePhaseVocoderOptions;
    type S = f64;

    fn process(
        options: &Self::Options,
        time_markers_map: &[MatchedMarker],
        _audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>> {
        let Some((source_time, target_marker)) = time_markers_map.last() else {
            return audio.to_vec();
        };
        let source_duration = source_time.as_secs_f64();
        let target_duration = target_marker.t().as_secs_f64();
        if source_duration == 0.0 {
            return audio.to_vec();
        }
        let stretch_ratio = target_duration / source_duration;
        if stretch_ratio == 1.0 {
            return audio.to_vec();
        }

        audio
            .par_iter()
            .map(|signal| {
                stretch_a_channel(
                    options.window_size,
                    options.analysis_hop_size,
                    options.phase_locking,
                    signal,
                    stretch_ratio,
                )
            })
            .collect()
    }
}

/// Framed based on the [MATLAB implementation of a phase vocoder for pitch shifting and time dilation](https://www.mathworks.com/help/audio/ug/pitch-shifting-and-time-dilation-using-a-phase-vocoder-in-matlab.html),
/// with some improvements as suggested by <https://www.mathworks.com/help/audio/ref/stretchaudio.html#mw_d762ac7c-4a69-48d0-abca-2a5cb6d9e99a>
///
/// More context about it: <https://en.wikipedia.org/wiki/Phase_vocoder>
///
/// <https://ieeexplore.ieee.org/document/759041>
fn stretch_a_channel(
    window_size: usize,
    analysis_hop_size: usize,
    phase_locking: PhaseLocking,
    audio: &[f64],
    stretch_ratio: f64,
) -> Vec<f64> {
    // Ra
    assert!(analysis_hop_size <= window_size);
    // Rs
    let synthesis_hop_size = (analysis_hop_size as f64 * stretch_ratio).round() as usize;

    // N
    let window_size = window_size.max(synthesis_hop_size);
    // H(N)
    let squared_hann_window = Window::from_coefficients(
        Window::<f64>::hann(window_size)
            .coefficients()
            .iter()
            .map(|coefficient| coefficient.sqrt())
            .collect(),
    );

    let mut stft = Stft::builder()
        .window(squared_hann_window.clone())
        .hop_size(analysis_hop_size)
        .center(true)
        .build()
        .unwrap();
    let stft_spectrogram = stft.spectrogram(audio);

    let mut istft = Istft::builder()
        .window(squared_hann_window)
        .hop_size(synthesis_hop_size)
        .center(true)
        .build()
        .unwrap();

    // the paper works on all frequency bins, but we used real FFT which only gives us the positive frequencies
    // so this is N/2 + 1
    let bin_count = stft_spectrogram.n_freqs();

    // analysis angle
    let mut prev_xangle = Array1::zeros(bin_count);
    // synthesis angle
    let mut prev_yangle = None;
    let mut previous_peaks = None;

    // k is the frequency bin index
    let omega_k = Array1::from_iter((0..bin_count).map(|k| TAU * k as f64 / window_size as f64));
    let expected_phase_advance = &omega_k * analysis_hop_size as f64;

    // per frame
    stft_spectrogram.columns().for_each(|xfft| {
        let xfft = Array1::from_iter(xfft);
        let mag = xfft.map(|bin| bin.norm());
        let xangle = xfft.map(|bin| bin.arg());

        let yangle = match phase_locking {
            PhaseLocking::None | PhaseLocking::Identity => frame_o_koder(
                analysis_hop_size,
                synthesis_hop_size,
                &mut prev_xangle,
                &mut prev_yangle,
                &omega_k,
                &expected_phase_advance,
                &mag,
                xangle,
                matches!(phase_locking, PhaseLocking::Identity),
            ),
            PhaseLocking::Scaled => {
                let (synthesis_angles, peaks) = scaled_phase_locking(
                    &mag,
                    &xangle,
                    &omega_k,
                    previous_peaks.as_deref(),
                    &mut prev_xangle,
                    &mut prev_yangle,
                    analysis_hop_size,
                    synthesis_hop_size,
                );
                previous_peaks = Some(peaks);
                synthesis_angles
            }
        };

        let ys = mag
            .iter()
            .zip(yangle.iter())
            .map(|(&mag, &angle)| Complex::from_polar(mag, angle))
            .collect::<Vec<_>>();
        istft.process_column(&ys).unwrap();
    });

    // 4. returns the modified spectrogram to the time domain, with windows spaced at intervals synthesis_hop.
    istft.finish()
}

/// <https://ieeexplore.ieee.org/document/759041>
#[expect(clippy::too_many_arguments)]
fn frame_o_koder(
    analysis_hop_size: usize,
    synthesis_hop_size: usize,
    prev_xangle: &mut Array1<f64>,
    prev_yangle: &mut Option<Array1<f64>>,
    omega_k: &Array1<f64>,
    expected_phase_advance: &Array1<f64>,
    mag: &Array1<f64>,
    xangle: Array1<f64>,
    phase_lock: bool,
) -> Array1<f64> {
    let first_heterodyned_phase_increment = &xangle - &*prev_xangle - expected_phase_advance;
    let principal_determination = &first_heterodyned_phase_increment
        - (&first_heterodyned_phase_increment / TAU).round() * TAU;
    // to keep it between -π and π
    // (5)
    let instantaneous_frequency = omega_k + principal_determination / analysis_hop_size as f64;
    // (6) phase propagation formula
    let yangle = if let Some(prev_yangle) = &prev_yangle {
        prev_yangle + &(&instantaneous_frequency * synthesis_hop_size as f64)
    } else {
        xangle.clone()
    };

    *prev_xangle = xangle.clone();
    *prev_yangle = Some(yangle.clone());

    if phase_lock {
        identity_phase_locking(mag, &xangle, &yangle)
    } else {
        yangle.clone()
    }
}

fn locate_peaks(magnitudes: &Array1<f64>) -> Vec<usize> {
    let bin_count = magnitudes.len();
    let mut peaks = Vec::new();
    if bin_count < 2 {
        return peaks;
    }
    if magnitudes[0] > magnitudes[1] {
        peaks.push(0);
    }
    for bin in 1..bin_count - 1 {
        if magnitudes[bin] >= magnitudes[bin - 1] && magnitudes[bin] > magnitudes[bin + 1] {
            peaks.push(bin);
        }
    }
    if magnitudes[bin_count - 1] > magnitudes[bin_count - 2] {
        peaks.push(bin_count - 1);
    }
    peaks
}

fn nearest_peak(bin: usize, peaks: &[usize]) -> usize {
    let mut nearest_peak = peaks[0];
    for &peak in &peaks[1..] {
        if bin.abs_diff(peak) < bin.abs_diff(nearest_peak) {
            nearest_peak = peak;
        }
    }
    nearest_peak
}

/// <https://ieeexplore.ieee.org/document/759041>
fn identity_phase_locking(
    magnitudes: &Array1<f64>,
    xangle: &Array1<f64>,
    yangle: &Array1<f64>,
) -> Array1<f64> {
    let bin_count = magnitudes.len();
    let peaks = locate_peaks(magnitudes);
    if peaks.is_empty() {
        return yangle.clone();
    }

    Array1::from_iter((0..bin_count).map(|k| {
        // k is current bin index
        // l is index of nearest peak
        let l = nearest_peak(k, &peaks);
        // (13)
        let theta = xangle[k] - xangle[l];
        // (14) we apply directly on angles
        yangle[l] + theta
    }))
}

#[expect(clippy::too_many_arguments)]
/// <https://ieeexplore.ieee.org/document/759041>
/// TODO: not happy with this
fn scaled_phase_locking(
    magnitudes: &Array1<f64>,
    analysis_angles: &Array1<f64>,
    omega_k: &Array1<f64>,
    previous_peaks: Option<&[usize]>,
    previous_analysis_angles: &mut Array1<f64>,
    previous_synthesis_angles: &mut Option<Array1<f64>>,
    analysis_hop_size: usize,
    synthesis_hop_size: usize,
) -> (Array1<f64>, Vec<usize>) {
    let bin_count = magnitudes.len();
    let hop_ratio = synthesis_hop_size as f64 / analysis_hop_size as f64;
    // 1) For the new STFT frame, locate prominent peaks.
    let peaks = locate_peaks(magnitudes);
    if peaks.is_empty() {
        let synthesis_angles = analysis_angles.clone();
        *previous_analysis_angles = analysis_angles.clone();
        *previous_synthesis_angles = Some(synthesis_angles.clone());
        return (synthesis_angles, peaks);
    }
    // 2) For each peak channel, locate corresponding peak in preceding frame,
    // calculate instantaneous frequency using horizontal phase unwrapping,
    // and calculate updated synthesis phase according to (15).
    let mut peak_synthesis_angles = vec![0.0; bin_count];
    for &peak in &peaks {
        peak_synthesis_angles[peak] = match (previous_peaks, previous_synthesis_angles.as_ref()) {
            (Some(previous_peaks), Some(previous_synthesis_angles))
                if !previous_peaks.is_empty() =>
            {
                let previous_peak = nearest_peak(peak, previous_peaks);
                let first_heterodyned_phase_increment = analysis_angles[peak]
                    - previous_analysis_angles[previous_peak]
                    - omega_k[peak] * analysis_hop_size as f64;
                let principal_determination = first_heterodyned_phase_increment
                    - (first_heterodyned_phase_increment / TAU).round() * TAU;
                // (5) Use the previous frame's phase at the corresponding peak channel.
                let instantaneous_frequency =
                    omega_k[peak] + principal_determination / analysis_hop_size as f64;
                // (15) Accumulate at the previous frame's synthesis peak channel.
                previous_synthesis_angles[previous_peak]
                    + instantaneous_frequency * synthesis_hop_size as f64
            }
            _ => analysis_angles[peak],
        };
    }

    // 3) Unwrap analysis phase independently within each peak's region of influence.
    let peak_regions = peaks
        .iter()
        .enumerate()
        .map(|(peak_index, &peak)| {
            let region_start = if peak_index == 0 {
                0
            } else {
                (peaks[peak_index - 1] + peak) / 2 + 1
            };
            let region_end = peaks
                .get(peak_index + 1)
                .map(|&next_peak| (peak + next_peak) / 2)
                .unwrap_or(bin_count - 1);
            (peak, region_start, region_end)
        })
        .collect::<Vec<_>>();
    let mut unwrapped_analysis_angles = vec![0.0; bin_count];
    for &(peak, region_start, region_end) in &peak_regions {
        unwrapped_analysis_angles[peak] = analysis_angles[peak];
        for bin in peak + 1..=region_end {
            unwrapped_analysis_angles[bin] = unwrapped_analysis_angles[bin - 1]
                + wrap_phase(analysis_angles[bin] - analysis_angles[bin - 1]);
        }
        for bin in (region_start..peak).rev() {
            unwrapped_analysis_angles[bin] = unwrapped_analysis_angles[bin + 1]
                + wrap_phase(analysis_angles[bin] - analysis_angles[bin + 1]);
        }
    }

    // 4) Apply the scaled analysis-phase difference from (16) to each channel.
    let mut synthesis_angles = vec![0.0; bin_count];
    for &(peak, region_start, region_end) in &peak_regions {
        for bin in region_start..=region_end {
            let relative_analysis_phase =
                unwrapped_analysis_angles[bin] - unwrapped_analysis_angles[peak];
            synthesis_angles[bin] =
                peak_synthesis_angles[peak] + hop_ratio * relative_analysis_phase;
        }
    }

    let synthesis_angles = Array1::from_vec(synthesis_angles);

    *previous_analysis_angles = analysis_angles.clone();
    *previous_synthesis_angles = Some(synthesis_angles.clone());
    (synthesis_angles, peaks)
}

fn wrap_phase(phase: f64) -> f64 {
    phase - (phase / TAU).round() * TAU
}

#[test]
fn stretch_preserves_pitch_and_scales_length() {
    use crate::markers::TimeMarker;
    use std::time::Duration;

    let sample_rate = 8_000.0;
    let frequency = 500.0;
    let signal = (0..2_048)
        .map(|sample| (TAU * frequency * sample as f64 / sample_rate).sin())
        .collect::<Vec<_>>();
    let markers = [(
        Duration::from_secs(1),
        TimeMarker::new("end", Duration::from_secs(2)),
    )];

    let output = WholePhaseVocoderMethod::process(
        &WholePhaseVocoderOptions {
            window_size: 256,
            analysis_hop_size: 64,
            phase_locking: PhaseLocking::None,
        },
        &markers,
        AudioSpec::new(
            sample_rate as u32,
            symphonia::core::audio::Channels::Discrete(1),
        ),
        &[signal],
    );

    assert_eq!(output[0].len(), 4_096);
    let correlation = output[0][512..3_584]
        .iter()
        .zip(output[0][528..3_600].iter())
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let energy = output[0][512..3_584]
        .iter()
        .map(|sample| sample * sample)
        .sum::<f64>();
    assert!(correlation / energy > 0.97);
}

#[test]
fn stretch_preserves_off_bin_pitch() {
    use crate::markers::TimeMarker;
    use std::time::Duration;

    let sample_rate = 8_000.0;
    let frequency = 440.0;
    let signal = (0..2_048)
        .map(|sample| (TAU * frequency * sample as f64 / sample_rate).sin())
        .collect::<Vec<_>>();
    let markers = [(
        Duration::from_secs(2),
        TimeMarker::new("end", Duration::from_secs(3)),
    )];
    let output = WholePhaseVocoderMethod::process(
        &WholePhaseVocoderOptions {
            window_size: 256,
            analysis_hop_size: 64,
            phase_locking: PhaseLocking::None,
        },
        &markers,
        AudioSpec::new(
            sample_rate as u32,
            symphonia::core::audio::Channels::Discrete(1),
        ),
        &[signal],
    );

    assert_eq!(output[0].len(), 3_072);
    let (sine_projection, cosine_projection, energy) =
        output[0][512..2_560].iter().enumerate().fold(
            (0.0, 0.0, 0.0),
            |(sine, cosine, energy), (index, &sample)| {
                let time = (index + 512) as f64 / sample_rate;
                let phase = TAU * frequency * time;
                (
                    sine + sample * phase.sin(),
                    cosine + sample * phase.cos(),
                    energy + sample * sample,
                )
            },
        );
    let projection = sine_projection.hypot(cosine_projection);
    let ideal_projection = (energy * 1_024.0).sqrt();
    assert!(projection / ideal_projection > 0.95);
}

#[test]
fn phase_lock_modes_stretch_audio() {
    use crate::markers::TimeMarker;
    use std::time::Duration;

    let sample_rate = 8_000.0;
    let signal = (0..2_048)
        .map(|sample| {
            let time = sample as f64 / sample_rate;
            (TAU * 440.0 * time).sin() + 0.5 * (TAU * 880.0 * time).sin()
        })
        .collect::<Vec<_>>();
    let markers = [(
        Duration::from_secs(1),
        TimeMarker::new("end", Duration::from_secs(2)),
    )];
    for phase_locking in [PhaseLocking::Identity, PhaseLocking::Scaled] {
        let options = WholePhaseVocoderOptions {
            window_size: 256,
            analysis_hop_size: 64,
            phase_locking,
        };
        let output = WholePhaseVocoderMethod::process(
            &options,
            &markers,
            AudioSpec::new(
                sample_rate as u32,
                symphonia::core::audio::Channels::Discrete(1),
            ),
            &[signal.clone()],
        );

        assert_eq!(output[0].len(), 4_096);
        assert!(output[0].iter().all(|sample| sample.is_finite()));
    }
}

#[test]
fn empty_marker_map_leaves_audio_unchanged() {
    let audio = vec![vec![0.25, -0.5, 0.75]];
    let output = WholePhaseVocoderMethod::process(
        &WholePhaseVocoderOptions::default(),
        &[],
        AudioSpec::new(8_000, symphonia::core::audio::Channels::Discrete(1)),
        &audio,
    );

    assert_eq!(output, audio);
}

#[test]
fn phase_lock_preserves_phase_offsets_around_a_peak() {
    let magnitudes = Array1::from_vec(vec![0.0, 0.0, 3.0, 5.0, 0.0]);
    let analysis_angles = Array1::from_vec(vec![-2.0, -0.5, 0.75, 1.8, 2.5]);
    let synthesis_angles = Array1::from_vec(vec![0.1, 0.4, 1.25, 0.8, 0.3]);
    let locked_angles = identity_phase_locking(&magnitudes, &analysis_angles, &synthesis_angles);

    for bin in 0..magnitudes.len() {
        let expected = synthesis_angles[3] + analysis_angles[bin] - analysis_angles[3];
        assert!((locked_angles[bin] - expected).abs() < 1e-12);
    }
}

#[test]
fn scaled_phase_locking_unwraps_phase_offsets_around_a_peak() {
    let magnitudes = Array1::from_vec(vec![0.0, 0.0, 3.0, 5.0, 0.0]);
    let analysis_angles = Array1::from_vec(vec![2.8, 3.0, -3.0, -2.8, -2.5]);
    let omega_k = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.1, 0.0]);
    let previous_peaks = vec![2];
    let mut previous_analysis_angles = Array1::from_vec(vec![0.0, 0.2, 0.6, 1.0, 1.5]);
    let mut previous_synthesis_angles = Some(Array1::from_vec(vec![0.1, 0.4, 1.25, 0.8, 0.3]));
    let analysis_hop_size = 4;
    let synthesis_hop_size = 6;
    let previous_peak_analysis_angle = previous_analysis_angles[2];
    let previous_peak_synthesis_angle = previous_synthesis_angles.as_ref().unwrap()[2];

    let (locked_angles, _) = scaled_phase_locking(
        &magnitudes,
        &analysis_angles,
        &omega_k,
        Some(&previous_peaks),
        &mut previous_analysis_angles,
        &mut previous_synthesis_angles,
        analysis_hop_size,
        synthesis_hop_size,
    );
    let hop_ratio = synthesis_hop_size as f64 / analysis_hop_size as f64;
    let phase_residual = wrap_phase(
        analysis_angles[3] - previous_peak_analysis_angle - omega_k[3] * analysis_hop_size as f64,
    );
    let peak_synthesis_angle = previous_peak_synthesis_angle
        + (omega_k[3] + phase_residual / analysis_hop_size as f64) * synthesis_hop_size as f64;
    let wrapped_boundary_step = wrap_phase(-3.0 - 3.0);
    let relative_phases = [
        -(0.2 + wrapped_boundary_step + 0.2),
        -(wrapped_boundary_step + 0.2),
        -0.2,
        0.0,
        0.3,
    ];

    for bin in 0..magnitudes.len() {
        let expected = peak_synthesis_angle + hop_ratio * relative_phases[bin];
        assert!((locked_angles[bin] - expected).abs() < 1e-12);
    }
}
