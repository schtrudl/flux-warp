use std::f64::consts::TAU;

use ndarray::Array1;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use ruststft::{Complex, Stft, Window};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;
use crate::methods::whole_phase_vocoder::{PhaseLocking, frame_o_koder};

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

/// The time-stretch function τ, which maps input sample positions to output sample positions
/// by linear interpolation between the matched markers.
pub(crate) struct TimeMap {
    /// (input, output) sample positions, strictly increasing in both, starting at (0, 0)
    anchors: Vec<(f64, f64)>,
}

impl TimeMap {
    pub(crate) fn new(time_markers_map: &[MatchedMarker], sample_rate: u32) -> Self {
        let mut anchors = vec![(0.0, 0.0)];
        for (source_time, target_marker) in time_markers_map {
            // whole samples, so that unstretched sections have a synthesis hop of exactly Ra
            let anchor = (
                (source_time.as_secs_f64() * f64::from(sample_rate)).round(),
                (target_marker.t().as_secs_f64() * f64::from(sample_rate)).round(),
            );
            let previous = anchors[anchors.len() - 1];
            if anchor.0 > previous.0 && anchor.1 > previous.1 {
                anchors.push(anchor);
            } else if anchor != previous {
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

/// Non-linear time-scaling which follows the markers: each section between two markers gets its own
/// stretch ratio, and the audio after the last marker is not stretched.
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

        // keep the synthesis hop (analysis hop * stretch ratio) within a third of the window
        let stretch_ratio = time_map.max_ratio();
        let max_stretch_ratio = options.window_size as f64 / (3 * options.analysis_hop_size) as f64;
        if stretch_ratio > max_stretch_ratio {
            log::warn!(
                "Local stretch ratio {stretch_ratio:.3} exceeds {max_stretch_ratio:.3}, the maximum for window size {} and analysis hop size {}; expect artifacts",
                options.window_size,
                options.analysis_hop_size,
            );
        }

        audio
            .par_iter()
            .map(|signal| {
                stretch_a_channel(
                    options.window_size,
                    options.analysis_hop_size,
                    options.phase_locking,
                    signal,
                    &time_map,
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
///
/// The stretch varies over time by keeping the analysis hop constant and varying the synthesis hop,
/// see section V-B1 of <https://hal.science/hal-00095922v1/document>
fn stretch_a_channel(
    window_size: usize,
    analysis_hop_size: usize,
    phase_locking: PhaseLocking,
    audio: &[f64],
    time_map: &TimeMap,
) -> Vec<f64> {
    // Ra
    assert!(analysis_hop_size <= window_size);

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

    // ruststft's Istft only supports a constant hop, so we do the overlap-add ourselves
    let inverse_fft = RealFftPlanner::<f64>::new().plan_fft_inverse(window_size);
    let mut frame = vec![0.0; window_size];
    let output_len = time_map.tau(audio.len() as f64).round() as usize;
    // both start with the stft's padding of window_size / 2
    let mut output = vec![0.0; output_len + window_size];
    let mut window_energy = vec![0.0; output_len + window_size];
    let mut previous_position = 0;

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
    stft_spectrogram
        .columns()
        .enumerate()
        .for_each(|(m, xfft)| {
            let xfft = Array1::from_iter(xfft);
            let mag = xfft.map(|bin| bin.norm());
            let xangle = xfft.map(|bin| bin.arg());

            // we round positions rather than hops, so that the error does not accumulate
            let input_position = (m * analysis_hop_size) as f64;
            let position = time_map.tau(input_position).round() as usize;
            // Rs
            let synthesis_hop_size = position - previous_position;
            previous_position = position;

            // Where τ does not stretch, equal hops are not enough to leave the audio unchanged:
            // we also have to drop the phase offsets accumulated by earlier stretching.
            let local_ratio = time_map.tau(input_position + 1.0) - time_map.tau(input_position);
            if (local_ratio - 1.0).abs() < 1e-6 {
                prev_yangle = None;
            }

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
            let mut ys = mag
                .iter()
                .zip(yangle.iter())
                .map(|(&mag, &angle)| Complex::from_polar(mag, angle))
                .collect::<Vec<_>>();

            // 4. returns the modified spectrogram to the time domain, with windows spaced at intervals synthesis_hop.
            // the inverse real FFT requires the DC and Nyquist bins to be real
            ys[0].im = 0.0;
            if window_size.is_multiple_of(2) {
                ys[bin_count - 1].im = 0.0;
            }
            inverse_fft.process(&mut ys, &mut frame).unwrap();
            for (((output, energy), &sample), &weight) in output[position..]
                .iter_mut()
                .zip(&mut window_energy[position..])
                .zip(&frame)
                .zip(squared_hann_window.coefficients())
            {
                *output += sample / window_size as f64 * weight;
                *energy += weight * weight;
            }
        });

    output
        .into_iter()
        .zip(window_energy)
        .skip(window_size / 2)
        .take(output_len)
        .map(
            |(sample, energy)| {
                if energy > 1e-12 { sample / energy } else { 0.0 }
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use symphonia::core::audio::Channels;

    use super::*;
    use crate::markers::TimeMarker;

    fn marker(source_secs: f64, target_secs: f64) -> MatchedMarker {
        (
            Duration::from_secs_f64(source_secs),
            TimeMarker::new("marker", Duration::from_secs_f64(target_secs)),
        )
    }

    fn warp(phase_locking: PhaseLocking, markers: &[MatchedMarker], signal: Vec<f64>) -> Vec<f64> {
        let options = WarpCoderOptions {
            window_size: 256,
            analysis_hop_size: 32,
            phase_locking,
        };
        let spec = AudioSpec::new(8_000, Channels::Discrete(1));
        WarpCoderMethod::process(&options, markers, spec, &[signal]).remove(0)
    }

    #[test]
    fn time_map_interpolates_between_increasing_markers() {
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
    fn matching_markers_preserve_audio() {
        let signal = (0..2_000_u64)
            .map(|sample| (sample * sample * 7_919 % 1_009) as f64 / 1_009.0 - 0.5)
            .collect::<Vec<_>>();

        for phase_locking in [PhaseLocking::None, PhaseLocking::Identity] {
            let output = warp(phase_locking, &[marker(0.1, 0.1)], signal.clone());

            assert_eq!(output.len(), signal.len());
            assert!(
                output
                    .iter()
                    .zip(&signal)
                    .all(|(actual, expected)| (actual - expected).abs() < 1e-9)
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
            let output = warp(phase_locking, &[marker(0.5, 0.75)], signal.clone());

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
            &[marker(1.0, 1.5), marker(2.0, 2.0)],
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
}
