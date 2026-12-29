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
}

impl Default for WholePhaseVocoderOptions {
    fn default() -> Self {
        Self {
            window_size: 256,
            analysis_hop_size: 64,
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
            .map(|signal| options.stretch_a_channel(signal, stretch_ratio))
            .collect()
    }
}

impl WholePhaseVocoderOptions {
    /// <https://www.mathworks.com/help/audio/ug/pitch-shifting-and-time-dilation-using-a-phase-vocoder-in-matlab.html>
    fn stretch_a_channel(&self, signal: &[f64], stretch_ratio: f64) -> Vec<f64> {
        let synthesis_hop =
            ((self.analysis_hop_size as f64 * stretch_ratio).round() as usize).max(1);
        let window_size = self.window_size.max(synthesis_hop);
        let squared_hann_window = Window::from_coefficients(
            Window::<f64>::hann(window_size)
                .coefficients()
                .iter()
                .map(|coefficient| coefficient.sqrt())
                .collect(),
        );
        let mut stft = Stft::builder()
            .window(squared_hann_window.clone())
            .hop_size(self.analysis_hop_size)
            .center(true)
            .build()
            .unwrap();
        let stft_spectrogram = stft.spectrogram(signal);

        let mut istft = Istft::builder()
            .window(squared_hann_window)
            .hop_size(synthesis_hop)
            .center(true)
            .build()
            .unwrap();
        let hop_ratio = synthesis_hop as f64 / self.analysis_hop_size as f64;
        let bin_count = stft_spectrogram.n_freqs();

        let mut yprevangle = Array1::zeros(bin_count);
        let mut ysangle = None;

        let unwrap_data = Array1::from_iter(
            (0..bin_count)
                .map(|bin| TAU * bin as f64 * self.analysis_hop_size as f64 / window_size as f64),
        );

        stft_spectrogram.columns().for_each(|yfft| {
            let yfft = Array1::from_iter(yfft);
            let ymag = yfft.map(|bin| bin.norm());
            let yangle = yfft.map(|bin| bin.arg());
            let yunwrap = &yangle - &yprevangle - &unwrap_data;
            let yunwrap = &yunwrap - (&yunwrap / TAU).round() * TAU;
            let yunwrap = (yunwrap + &unwrap_data) * hop_ratio;
            if let Some(ysangle) = &mut ysangle {
                *ysangle += &yunwrap;
            } else {
                ysangle = Some(yangle.clone());
            }
            yprevangle = yangle;
            let ys = ymag
                .iter()
                .zip(ysangle.as_ref().unwrap().iter())
                .map(|(&mag, &angle)| Complex::from_polar(mag, angle))
                .collect::<Vec<_>>();
            istft.process_column(&ys).unwrap();
        });

        istft.finish()
    }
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
        &WholePhaseVocoderOptions::default(),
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
        &WholePhaseVocoderOptions::default(),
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
