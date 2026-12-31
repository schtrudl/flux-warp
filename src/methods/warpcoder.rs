use std::f64::consts::TAU;

use ndarray::Array1;
use rayon::prelude::*;
use ruststft::{Complex, Istft, Stft, Window};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;
use crate::methods::whole_phase_vocoder::PhaseLocking;

#[derive(Debug, Clone, Copy, clap::Args)]
pub struct WarpCoderOptions {
    pub window_size: usize,
    pub analysis_hop_size: usize,
    #[arg(value_enum, default_value_t)]
    pub phase_locking: PhaseLocking,
}

impl Default for WarpCoderOptions {
    fn default() -> Self {
        Self {
            window_size: 1024,
            analysis_hop_size: 1024 / 4,
            phase_locking: PhaseLocking::None,
        }
    }
}

/// We use last markers to determine overall stretch ratio for the audio.
/// But we actually apply non-linear time-scaling across the audio based
/// on the local time-scale variations indicated by the markers.
pub struct WarpCoderMethod;

impl MethodInterface for WarpCoderMethod {
    type Options = WarpCoderOptions;
    type S = f64;

    fn process(
        options: &Self::Options,
        time_markers_map: &[MatchedMarker],
        _audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>> {
        assert!(time_markers_map.len() >= 2);

        // we determine the stretch ratio based on the last two matched markers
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
                    time_markers_map,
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
    time_markers_map: &[MatchedMarker],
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

        let yangle = crate::methods::whole_phase_vocoder::frame_o_koder(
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
