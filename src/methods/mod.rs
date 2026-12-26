use symphonia::core::audio::AudioSpec;

use crate::markers::TimeMarker;

#[cfg(feature = "rubberband")]
mod rubberband;

pub trait Method {
    type Options;
    type S;

    fn process(
        options: &Self::Options,
        input_time_markers: &[TimeMarker],
        audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
        target_time_markers: &[TimeMarker],
    ) -> Vec<Vec<Self::S>>;
}

pub struct IdentityMethod;

impl Method for IdentityMethod {
    type Options = ();
    type S = f64;

    fn process(
        _options: &Self::Options,
        _input_time_markers: &[TimeMarker],
        _audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
        _target_time_markers: &[TimeMarker],
    ) -> Vec<Vec<Self::S>> {
        audio.to_vec()
    }
}
