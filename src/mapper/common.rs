use std::time::Duration;

use crate::mapper::Mapper;

impl Mapper {
    /// We find the least common scale factor between the source and target time markers
    /// and return it along with a new Mapper instance adjusted accordingly.
    ///
    /// The idea is that we scale the whole recording with this common scale factor to best match the source and target time markers.
    /// And then do smaller corrections into the markers.
    pub fn common_scale(&self) -> (f64, Self) {
        if self.matched_markers().is_empty() {
            return (1.0, self.clone());
        }
        let common_scale =
            self.matched_markers()
                .iter()
                .fold(f64::INFINITY, |scale, (duration, marker)| {
                    f64::min(scale, duration.as_secs_f64() / marker.t().as_secs_f64())
                });
        (
            common_scale,
            Mapper {
                start_aligned: self.start_aligned(),
                matched_markers: self
                    .matched_markers()
                    .iter()
                    .map(|(duration, marker)| {
                        (
                            Duration::from_secs_f64(duration.as_secs_f64() * common_scale),
                            marker.clone(),
                        )
                    })
                    .collect(),
            },
        )
    }
}
