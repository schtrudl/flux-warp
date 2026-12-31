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
}

impl Default for WholePhaseVocoderOptions {
    fn default() -> Self {
        Self {
            window_size: 1024,
            analysis_hop_size: 1024 / 4,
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
        let (source_time, target_marker) = time_markers_map.last().unwrap();
        let source_duration = source_time.as_secs_f64();
        if source_duration == 0.0 {
            return audio.to_vec();
        }
        let target_duration = target_marker.t().as_secs_f64();
        let stretch_ratio = target_duration / source_duration;

        // keep the synthesis hop (analysis hop * stretch ratio) within a third of the window
        let max_stretch_ratio = options.window_size as f64 / (3 * options.analysis_hop_size) as f64;
        if stretch_ratio > max_stretch_ratio {
            log::warn!(
                "Stretch ratio {stretch_ratio:.3} exceeds {max_stretch_ratio:.3}, the maximum for window size {} and analysis hop size {}; expect artifacts",
                options.window_size,
                options.analysis_hop_size,
            );
        }

        // Rs, a whole number of samples
        let synthesis_hop_size =
            (options.analysis_hop_size as f64 * stretch_ratio).round() as usize;
        let applied_ratio = synthesis_hop_size as f64 / options.analysis_hop_size as f64;
        if applied_ratio != stretch_ratio {
            log::info!(
                "Requested stretch ratio {stretch_ratio:.6}, but applying {applied_ratio:.6} because the synthesis hop is rounded to whole samples"
            );
        }

        audio
            .par_iter()
            .map(|signal| {
                stretch_a_channel(
                    options.window_size,
                    options.analysis_hop_size,
                    synthesis_hop_size,
                    options.phase_locking,
                    signal,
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
    synthesis_hop_size: usize,
    phase_locking: PhaseLocking,
    audio: &[f64],
) -> Vec<f64> {
    // Ra
    assert!(analysis_hop_size <= window_size);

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
        .center(false)
        .build()
        .unwrap();

    // the paper works on all frequency bins, but we used real FFT which only gives us the positive frequencies
    // so this is N/2 + 1
    let bin_count = stft_spectrogram.n_freqs();

    // analysis angle
    let mut prev_xangle = Array1::zeros(bin_count);
    // synthesis angle
    let mut prev_yangle = None;

    // k is the frequency bin index
    let omega_k = Array1::from_iter((0..bin_count).map(|k| TAU * k as f64 / window_size as f64));
    let expected_phase_advance = &omega_k * analysis_hop_size as f64;

    // per frame
    stft_spectrogram.columns().for_each(|xfft| {
        let xfft = Array1::from_iter(xfft);
        let mag = xfft.map(|bin| bin.norm());
        let xangle = xfft.map(|bin| bin.arg());

        let yangle = frame_o_koder(
            analysis_hop_size,
            synthesis_hop_size,
            &mut prev_xangle,
            &mut prev_yangle,
            &omega_k,
            &expected_phase_advance,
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
    });

    // 4. returns the modified spectrogram to the time domain, with windows spaced at intervals synthesis_hop.
    // The istft is not centered because that would drop the tail, so we trim the stft's start padding ourselves.
    // The length follows the hops, so that rounding of the synthesis hop never cuts off audio.
    let output_len = (audio.len() as f64 * synthesis_hop_size as f64 / analysis_hop_size as f64)
        .round() as usize;
    istft
        .finish()
        .into_iter()
        .skip(window_size / 2)
        .take(output_len)
        .collect()
}

/// <https://ieeexplore.ieee.org/document/759041>
#[expect(clippy::too_many_arguments)]
pub(crate) fn frame_o_koder(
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
        let theta = yangle[l] - xangle[l];
        // (14) we apply directly on angles
        xangle[k] + theta
    }))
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
    {
        let phase_locking = PhaseLocking::Identity;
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
            &[signal],
        );

        assert_eq!(output[0].len(), 4_096);
        assert!(output[0].iter().all(|sample| sample.is_finite()));
    }
}

#[test]
fn unit_stretch_ratio_preserves_audio() {
    // broadband pseudo-noise, so that every frequency bin carries energy
    let signal = (0..2_000_u64)
        .map(|sample| (sample * sample * 7_919 % 1_009) as f64 / 1_009.0 - 0.5)
        .collect::<Vec<_>>();

    for phase_locking in [PhaseLocking::None, PhaseLocking::Identity] {
        let output = stretch_a_channel(256, 64, 64, phase_locking, &signal);

        assert_eq!(output.len(), signal.len());
        for (index, (actual, expected)) in output.iter().zip(&signal).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-9,
                "{phase_locking:?}: sample {index} is {actual}, expected {expected}"
            );
        }
    }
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
