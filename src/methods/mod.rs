use crate::markers::TimeMarker;

pub trait Method {
    type Options;

    fn process(
        options: &Self::Options,
        input_time_markers: &[TimeMarker],
        audio: &[f64],
        target_time_markers: &[TimeMarker],
    ) -> Vec<f64>;
}

pub struct IdentityMethod;

impl Method for IdentityMethod {
    type Options = ();

    fn process(
        _options: &Self::Options,
        _input_time_markers: &[TimeMarker],
        audio: &[f64],
        _target_time_markers: &[TimeMarker],
    ) -> Vec<f64> {
        audio.to_vec()
    }
}
