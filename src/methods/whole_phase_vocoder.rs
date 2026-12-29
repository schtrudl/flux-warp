use std::f64::consts::TAU;

use ndarray::{Array1, Zip};
use rayon::prelude::*;
use ruststft::{Complex, Istft, Stft, Window};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;

const WINDOW_SIZE: usize = 1024;
const ANALYSIS_HOP_SIZE: usize = 64;

/// A phase vocoder that applies the time-scale ratio from the last matched marker to the full audio.
pub struct WholePhaseVocoderMethod;

impl MethodInterface for WholePhaseVocoderMethod {
    type Options = ();
    type S = f64;

    fn process(
        _options: &Self::Options,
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
            .map(|signal| stretch_a_channel(signal, stretch_ratio))
            .collect()
    }
}

/// <https://www.mathworks.com/help/audio/ug/pitch-shifting-and-time-dilation-using-a-phase-vocoder-in-matlab.html>
fn stretch_a_channel(signal: &[f64], stretch_ratio: f64) -> Vec<f64> {
    let output_len = (signal.len() as f64 * stretch_ratio).round() as usize;
    if output_len == 0 {
        return Vec::new();
    }

    let synthesis_hop = ((ANALYSIS_HOP_SIZE as f64 * stretch_ratio).round() as usize).max(1);
    let window_size = WINDOW_SIZE.max(synthesis_hop);
    let mut stft = Stft::builder()
        .window(Window::<f64>::hann(window_size))
        .hop_size(ANALYSIS_HOP_SIZE)
        .center(true)
        .build()
        .unwrap();
    let stft_spectrogram = stft.spectrogram(signal);
    if stft_spectrogram.is_empty() {
        return vec![0.0; output_len];
    }

    let mut istft = Istft::builder()
        .window(Window::<f64>::hann(window_size))
        .hop_size(synthesis_hop)
        .center(true)
        .build()
        .unwrap();
    let hop_ratio = synthesis_hop as f64 / ANALYSIS_HOP_SIZE as f64;

    let mut yprevangle = None;

    let unwrap_data = Array1::from_iter(
        (0..window_size)
            .map(|bin| TAU * bin as f64 * ANALYSIS_HOP_SIZE as f64 / window_size as f64),
    );

    stft_spectrogram.columns().for_each(|yfft| {
        let yfft = Array1::from_iter(yfft);
        let ymag = yfft.map(|bin| bin.norm());
        let yangle = yfft.map(|bin| bin.arg());
    });

    let mut previous_angle = angle.column(0).to_owned();
    let mut synthesis_angle = previous_angle.clone();
    let frame_count = if frame_count_in == 1 {
        output_len.div_ceil(synthesis_hop) + 1
    } else {
        frame_count_in
    };

    for frame_index in 0..frame_count {
        if frame_index > 0 {
            if frame_count_in == 1 {
                synthesis_angle += &expected_advance.mapv(|advance| advance * hop_ratio);
            } else {
                let current_angle = angle.column(frame_index);
                let mut phase_advance = Array1::zeros(bin_count);
                Zip::from(&mut phase_advance)
                    .and(&previous_angle)
                    .and(&current_angle)
                    .and(&expected_advance)
                    .for_each(|advance, &from, &to, &expected| {
                        *advance = (expected + wrap_phase(to - from - expected)) * hop_ratio;
                    });
                synthesis_angle += &phase_advance;
                previous_angle.assign(&current_angle);
            }
        }

        let source_frame = frame_index.min(frame_count_in - 1);
        let current = spectrogram.column(source_frame);
        let current_magnitude = magnitude.column(source_frame);
        let mut output_column = Array1::from_elem(bin_count, Complex::new(0.0, 0.0));
        Zip::indexed(&mut output_column)
            .and(&current_magnitude)
            .and(&synthesis_angle)
            .and(&current)
            .for_each(|bin, out, &mag, &angle, &input| {
                *out = if bin == 0 || bin == bin_count - 1 {
                    Complex::new(input.re, 0.0)
                } else {
                    Complex::from_polar(mag.max(0.0), angle)
                };
            });
        istft
            .process_column(output_column.as_slice().unwrap())
            .unwrap();
    }

    let mut output = istft.finish();
    output.resize(output_len, 0.0);
    output
}

fn wrap_phase(phase: f64) -> f64 {
    phase - (phase / TAU).round() * TAU
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use symphonia::core::audio::{AudioSpec, Channels};

    use crate::markers::TimeMarker;

    use super::*;

    #[test]
    fn stretch_preserves_pitch_and_scales_length() {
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
            &(),
            &markers,
            AudioSpec::new(sample_rate as u32, Channels::Discrete(1)),
            &[signal],
        );

        assert_eq!(output[0].len(), 4_096);
        let correlation = output[0][256..3_840]
            .iter()
            .zip(output[0][272..3_856].iter())
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let energy = output[0][256..3_840]
            .iter()
            .map(|sample| sample * sample)
            .sum::<f64>();
        assert!(correlation / energy > 0.99);
    }

    #[test]
    fn stretch_preserves_off_bin_pitch() {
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
            &(),
            &markers,
            AudioSpec::new(sample_rate as u32, Channels::Discrete(1)),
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
    fn empty_marker_map_leaves_audio_unchanged() {
        let audio = vec![vec![0.25, -0.5, 0.75]];
        let output = WholePhaseVocoderMethod::process(
            &(),
            &[],
            AudioSpec::new(8_000, Channels::Discrete(1)),
            &audio,
        );

        assert_eq!(output, audio);
    }
}
