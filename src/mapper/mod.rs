//! Mapper matches source time marker to target time marker
//!
//! This would ideally be 1-to-1 mapping between source and target time markers,
//! but that is not the case in practice.
//!
//! The most problematic are starting section (should we time-stretch, insert silence, cut?),
//! and ending sections (if one song is longer than the other)
//! and in between granularity (maybe we want to filter out insignificant markers like B2)

use std::time::Duration;

use crate::markers::TimeMarker;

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

impl std::fmt::Display for StartAlign {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartAlign::None => write!(f, "None"),
            StartAlign::PadOffset => write!(f, "PadOffset"),
            StartAlign::PadPanic => write!(f, "PadPanic"),
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum StartAligned {
    Aligned,
    TimeStretch,
    InsertSilence(Duration),
    Offset(Duration),
}

impl StartAligned {
    const fn is_aligned(&self) -> bool {
        match self {
            StartAligned::Aligned => true,
            StartAligned::TimeStretch => false,
            StartAligned::InsertSilence(_) => true,
            StartAligned::Offset(_) => true,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Mapper {
    start_aligned: StartAligned,
    matched_markers: Vec<(Duration, TimeMarker)>,
}

impl Mapper {
    pub fn start_aligned(&self) -> StartAligned {
        self.start_aligned
    }

    pub fn matched_markers(&self) -> &[(Duration, TimeMarker)] {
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
        let matched_markers: Vec<(Duration, TimeMarker)> = source_time_markers
            .iter()
            .zip(target_time_markers.iter())
            .map(|(source, target)| {
                (
                    source.t() + source_offset,
                    target.with_offset(target_offset),
                )
            })
            .collect();
        if start_aligned.is_aligned() {
            let (first_source, first_target) = &matched_markers[0];
            debug_assert_eq!(*first_source, first_target.t());
            log::info!("Start is aligned");
        }
        Ok(Self {
            start_aligned,
            matched_markers,
        })
    }
}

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
            matched_markers: vec![(
                Duration::from_secs(1),
                TimeMarker::new("b1", Duration::from_secs(3))
            )],
        }
    );
    let mapper =
        Mapper::from_time_markers(&b_time_markers, &a_time_markers, StartAlign::None).unwrap();
    assert_eq!(
        mapper,
        Mapper {
            start_aligned: StartAligned::TimeStretch,
            matched_markers: vec![(
                Duration::from_secs(3),
                TimeMarker::new("a1", Duration::from_secs(1))
            )],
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
        Mapper::from_time_markers(&a_time_markers, &b_time_markers, StartAlign::PadPanic).unwrap();
    assert_eq!(
        mapper,
        Mapper {
            start_aligned: StartAligned::InsertSilence(Duration::from_secs(2)),
            matched_markers: vec![(
                Duration::from_secs(3),
                TimeMarker::new("b1", Duration::from_secs(3))
            )],
        }
    );
    assert!(
        Mapper::from_time_markers(&b_time_markers, &a_time_markers, StartAlign::PadPanic).is_err()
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
        Mapper::from_time_markers(&a_time_markers, &b_time_markers, StartAlign::PadOffset).unwrap();
    assert_eq!(
        mapper,
        Mapper {
            start_aligned: StartAligned::InsertSilence(Duration::from_secs(2)),
            matched_markers: vec![(
                Duration::from_secs(3),
                TimeMarker::new("b1", Duration::from_secs(3))
            )],
        }
    );
    let mapper =
        Mapper::from_time_markers(&b_time_markers, &a_time_markers, StartAlign::PadOffset).unwrap();
    assert_eq!(
        mapper,
        Mapper {
            start_aligned: StartAligned::Offset(Duration::from_secs(2)),
            matched_markers: vec![(
                Duration::from_secs(3),
                TimeMarker::new("a1", Duration::from_secs(3))
            )],
        }
    );
}
