use symphonia::core::audio::AudioSpec;

use crate::markers::TimeMarker;
use std::time::Duration;

#[cfg(feature = "rubberband")]
mod rubberband;

pub trait Method {
    type Options;
    type S;

    fn process(
        options: &Self::Options,
        time_markers_map: &[(Duration, TimeMarker)],
        audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>>;
}

pub struct IdentityMethod;

impl Method for IdentityMethod {
    type Options = ();
    type S = f64;

    fn process(
        _options: &Self::Options,
        _time_markers_map: &[(Duration, TimeMarker)],
        _audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>> {
        audio.to_vec()
    }
}
