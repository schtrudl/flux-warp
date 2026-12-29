use ruststft::{Istft, Stft, Window};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;

/// A naive implementation of a phase vocoder method that checks only first and last matched markers.
pub struct WholePhaseVocoderMethod;

impl MethodInterface for WholePhaseVocoderMethod {
    type Options = ();
    type S = f64;

    fn process(
        _options: &Self::Options,
        _time_markers_map: &[MatchedMarker],
        _audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>> {
        audio
            .iter()
            .map(|signal| {
                let mut stft = Stft::builder()
                    .window(Window::<f64>::hann(1024))
                    .hop_size(256)
                    .build()
                    .unwrap();
                let mut istft = stft.inverse().unwrap();
                let spec = stft.spectrogram(signal);
                spec.columns().for_each(|column| {
                    // TODO
                    istft.process_column(column).unwrap();
                });
                istft.finish()
            })
            .collect::<Vec<_>>()
    }
}
