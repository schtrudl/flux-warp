//! Mapper matches source time marker to target time marker
//!
//! This would ideally be 1-to-1 mapping between source and target time markers,
//! but that is not the case in practice.
//!
//! The most problematic are starting section (should we time-stretch, insert silence, cut?),
//! and ending sections (if one song is longer than the other)
//! and in between granularity (maybe we want to filter out insignificant markers like B2)

use std::time::Duration;

use symphonia::core::audio::GenericAudioBuffer;

use crate::markers::TimeMarker;

pub type MatchedMarker = (Duration, TimeMarker);

// mod common;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum StartAlign {
    /// Will be time-stratched
    None,
    /// Will insert silence at the start to align with the target
    /// or offset the target to align with the source
    PadOffset,
    #[default]
    /// Will insert silence or panic if alignment is not possible
    PadPanic,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum StartAligned {
    Aligned,
    TimeStretch,
    InsertSilence(Duration),
    Offset(Duration),
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct Mapper {
    start_aligned: StartAligned,
    matched_markers: Vec<MatchedMarker>,
}

impl Mapper {
    pub fn start_aligned(&self) -> StartAligned {
        self.start_aligned
    }

    pub fn matched_markers(&self) -> &[MatchedMarker] {
        &self.matched_markers
    }

    pub fn from_time_markers(
        source_time_markers: &[TimeMarker],
        target_time_markers: &[TimeMarker],
        start_align: StartAlign,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if source_time_markers.is_empty() {
            return Err("Source time markers cannot be empty".into());
        }
        if target_time_markers.is_empty() {
            return Err("Target time markers cannot be empty".into());
        }
        if source_time_markers.len() < target_time_markers.len() {
            log::warn!(
                "Target has more markers than source; only first {} will be matched",
                source_time_markers.len()
            );
        } else if source_time_markers.len() > target_time_markers.len() {
            log::warn!(
                "Source has more markers than target; only first {} will be matched",
                target_time_markers.len()
            );
        }
        let first_source = source_time_markers[0].t();
        let first_target = target_time_markers[0].t();
        let start_aligned = match first_source.cmp(&first_target) {
            std::cmp::Ordering::Equal => StartAligned::Aligned,
            std::cmp::Ordering::Less => {
                log::info!(
                    "Source starts before target, considering start alignment strategy {start_align:?}"
                );
                match start_align {
                    StartAlign::PadPanic | StartAlign::PadOffset => {
                        StartAligned::InsertSilence(first_target - first_source)
                    }
                    StartAlign::None => StartAligned::TimeStretch,
                }
            }
            std::cmp::Ordering::Greater => {
                log::info!(
                    "Source starts after target, considering start alignment strategy {start_align:?}"
                );
                match start_align {
                    StartAlign::PadPanic => Err("Cannot pad source to align with target")?,
                    StartAlign::PadOffset => StartAligned::Offset(first_source - first_target),
                    StartAlign::None => StartAligned::TimeStretch,
                }
            }
        };
        let (source_offset, target_offset) = match start_aligned {
            StartAligned::Aligned => (Duration::ZERO, Duration::ZERO),
            StartAligned::TimeStretch => (Duration::ZERO, Duration::ZERO),
            StartAligned::InsertSilence(duration) => (duration, Duration::ZERO),
            StartAligned::Offset(duration) => (Duration::ZERO, duration),
        };
        let mut matched_markers: Vec<MatchedMarker> = source_time_markers
            .iter()
            .zip(target_time_markers.iter())
            .map(|(source, target)| {
                (
                    source.t() + source_offset,
                    target.with_offset(target_offset),
                )
            })
            .collect();
        if !matches!(start_aligned, StartAligned::TimeStretch) {
            let (first_source, first_target) = &matched_markers[0];
            debug_assert_eq!(*first_source, first_target.t());
        }
        matched_markers.insert(0, zero_matched_marker());

        Ok(Self {
            start_aligned,
            matched_markers,
        })
    }

    pub fn maybe_insert_end_marker(
        &mut self,
        audio: &GenericAudioBuffer,
    ) -> Result<(), &'static str> {
        let last = self
            .matched_markers
            .last()
            .ok_or("No matched markers found")?;
        let duration = Duration::from_secs_f64(audio.frames() as f64 / audio.spec().rate() as f64);
        if last.0 < duration
            && let Some(end) = end_marker(duration, last)
        {
            self.matched_markers.push(end);
        }
        Ok(())
    }
}

/// Compute implicit end marker
fn end_marker(audio_duration: Duration, last: &MatchedMarker) -> Option<MatchedMarker> {
    let (last_source, last_target) = last;
    assert!(*last_source <= audio_duration);
    if *last_source == audio_duration {
        return None;
    }
    let unmarked_ending_duration = audio_duration - *last_source;
    Some((
        audio_duration,
        TimeMarker::new("__END__", last_target.t() + unmarked_ending_duration),
    ))
}

/// Implicit zero marker
fn zero_matched_marker() -> MatchedMarker {
    (Duration::ZERO, TimeMarker::new("__ZERO__", Duration::ZERO))
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_no_start_alignment() {
        let a_time_markers = vec![
            TimeMarker::new("a1", Duration::from_secs(1)),
            TimeMarker::new("a2", Duration::from_secs(2)),
        ];
        let b_time_markers = vec![TimeMarker::new("b1", Duration::from_secs(3))];
        let mapper =
            Mapper::from_time_markers(&a_time_markers, &b_time_markers, StartAlign::None).unwrap();
        assert_eq!(
            mapper,
            Mapper {
                start_aligned: StartAligned::TimeStretch,
                matched_markers: vec![
                    zero_matched_marker(),
                    (
                        Duration::from_secs(1),
                        TimeMarker::new("b1", Duration::from_secs(3))
                    )
                ],
            }
        );
        let mapper =
            Mapper::from_time_markers(&b_time_markers, &a_time_markers, StartAlign::None).unwrap();
        assert_eq!(
            mapper,
            Mapper {
                start_aligned: StartAligned::TimeStretch,
                matched_markers: vec![
                    zero_matched_marker(),
                    (
                        Duration::from_secs(3),
                        TimeMarker::new("a1", Duration::from_secs(1))
                    )
                ],
            }
        );
    }

    #[test]
    fn test_pad_panic() {
        let a_time_markers = vec![
            TimeMarker::new("a1", Duration::from_secs(1)),
            TimeMarker::new("a2", Duration::from_secs(2)),
        ];
        let b_time_markers = vec![TimeMarker::new("b1", Duration::from_secs(3))];
        let mapper =
            Mapper::from_time_markers(&a_time_markers, &b_time_markers, StartAlign::PadPanic)
                .unwrap();
        assert_eq!(
            mapper,
            Mapper {
                start_aligned: StartAligned::InsertSilence(Duration::from_secs(2)),
                matched_markers: vec![
                    zero_matched_marker(),
                    (
                        Duration::from_secs(3),
                        TimeMarker::new("b1", Duration::from_secs(3))
                    ),
                ],
            }
        );
        assert!(
            Mapper::from_time_markers(&b_time_markers, &a_time_markers, StartAlign::PadPanic)
                .is_err()
        );
    }

    #[test]
    fn test_pad_offset() {
        let a_time_markers = vec![
            TimeMarker::new("a1", Duration::from_secs(1)),
            TimeMarker::new("a2", Duration::from_secs(2)),
        ];
        let b_time_markers = vec![TimeMarker::new("b1", Duration::from_secs(3))];
        let mapper =
            Mapper::from_time_markers(&a_time_markers, &b_time_markers, StartAlign::PadOffset)
                .unwrap();
        assert_eq!(
            mapper,
            Mapper {
                start_aligned: StartAligned::InsertSilence(Duration::from_secs(2)),
                matched_markers: vec![
                    zero_matched_marker(),
                    (
                        Duration::from_secs(3),
                        TimeMarker::new("b1", Duration::from_secs(3))
                    ),
                ],
            }
        );
        let mapper =
            Mapper::from_time_markers(&b_time_markers, &a_time_markers, StartAlign::PadOffset)
                .unwrap();
        assert_eq!(
            mapper,
            Mapper {
                start_aligned: StartAligned::Offset(Duration::from_secs(2)),
                matched_markers: vec![
                    zero_matched_marker(),
                    (
                        Duration::from_secs(3),
                        TimeMarker::new("a1", Duration::from_secs(3))
                    ),
                ],
            }
        );
    }

    use super::*;
    use symphonia::core::audio::{AudioBuffer, AudioMut, AudioSpec, Channels};

    fn audio_with_duration(seconds: usize) -> GenericAudioBuffer {
        let sample_rate = 10;
        let frames = seconds * sample_rate as usize;
        let spec = AudioSpec::new(sample_rate, Channels::Discrete(1));
        let mut buffer = AudioBuffer::<f32>::new(spec, frames);
        buffer.resize_uninit(frames);
        buffer.copy_from_slice_interleaved(&vec![0.0; frames]);
        GenericAudioBuffer::F32(buffer)
    }

    fn mapper_with_last_marker(source_seconds: u64, target_seconds: u64) -> Mapper {
        Mapper {
            start_aligned: StartAligned::Aligned,
            matched_markers: vec![
                zero_matched_marker(),
                (
                    Duration::from_secs(source_seconds),
                    TimeMarker::new("last", Duration::from_secs(target_seconds)),
                ),
            ],
        }
    }

    #[test]
    fn inserts_end_marker_for_unmarked_audio_tail() {
        let mut mapper = mapper_with_last_marker(2, 3);

        mapper
            .maybe_insert_end_marker(&audio_with_duration(5))
            .unwrap();

        assert_eq!(
            mapper.matched_markers.last(),
            Some(&(
                Duration::from_secs(5),
                TimeMarker::new("__END__", Duration::from_secs(6))
            ))
        );
    }

    #[test]
    fn does_not_insert_end_marker_when_last_marker_is_at_or_after_audio_end() {
        let audio = audio_with_duration(5);

        for source_seconds in [5, 6] {
            let mut mapper = mapper_with_last_marker(source_seconds, source_seconds);

            mapper.maybe_insert_end_marker(&audio).unwrap();

            assert_eq!(mapper.matched_markers.len(), 2);
        }
    }

    #[test]
    fn errors_when_there_are_no_matched_markers() {
        let mut mapper = Mapper {
            start_aligned: StartAligned::Aligned,
            matched_markers: Vec::new(),
        };

        assert_eq!(
            mapper.maybe_insert_end_marker(&audio_with_duration(5)),
            Err("No matched markers found")
        );
    }
}
