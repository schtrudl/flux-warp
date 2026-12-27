use std::time::Duration;

use symphonia::core::audio::AudioSpec;

use crate::markers::TimeMarker;
use crate::methods::MethodInterface;

pub struct IdentityMethod;

impl MethodInterface for IdentityMethod {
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
