use std::fs::File;
use std::path::Path;
use std::time::Duration;

use crate::markers::auda::Label;

mod auda;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerType {
    Point,
    RegionStart,
    RegionEnd,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeMarker {
    name: String,
    t: Duration,
    ty: MarkerType,
}

impl TimeMarker {
    #[allow(dead_code)]
    pub fn new(name: &str, t: Duration) -> Self {
        Self {
            name: name.to_string(),
            t,
            ty: MarkerType::Point,
        }
    }

    pub fn from(name: &str, start: Duration, end: Duration) -> (Self, Option<Self>) {
        if start == end {
            (
                Self {
                    name: name.to_string(),
                    t: start,
                    ty: MarkerType::Point,
                },
                None,
            )
        } else {
            (
                Self {
                    name: name.to_string(),
                    t: start,
                    ty: MarkerType::RegionStart,
                },
                Some(Self {
                    name: name.to_string(),
                    t: end,
                    ty: MarkerType::RegionEnd,
                }),
            )
        }
    }

    #[allow(dead_code)]
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn t(&self) -> Duration {
        self.t
    }

    #[allow(dead_code)]
    pub fn ty(&self) -> MarkerType {
        self.ty
    }

    pub fn with_offset(&self, duration: Duration) -> Self {
        Self {
            name: self.name.clone(),
            t: self.t + duration,
            ty: self.ty,
        }
    }
}

pub fn read_marker_file(path: &Path) -> Result<Vec<TimeMarker>, Box<dyn std::error::Error>> {
    struct IntoTimeMarkersIterator<I> {
        cur: Option<TimeMarker>,
        iter: I,
    }

    impl<I> IntoTimeMarkersIterator<I> {
        const fn new(iter: I) -> Self {
            Self { cur: None, iter }
        }
    }

    impl<I: Iterator<Item = Label>> Iterator for IntoTimeMarkersIterator<I> {
        type Item = TimeMarker;

        #[inline]
        fn next(&mut self) -> Option<Self::Item> {
            self.cur.take().or_else(|| {
                self.iter.next().map(|Label { start, end, text }| {
                    let (tm, cur) = TimeMarker::from(&text, start.0, end.0);
                    self.cur = cur;
                    tm
                })
            })
        }

        #[inline]
        fn size_hint(&self) -> (usize, Option<usize>) {
            let (lower, upper) = self.iter.size_hint();
            (
                lower,                // all are Points
                upper.map(|x| x * 2), // all are Intervals
            )
        }
    }

    match path.extension() {
        Some(ext) if ext == "vtt" => {
            let file = File::open(path)?;
            let web_vtt = vtt::WebVtt::from_reader(file)?;
            Ok(IntoTimeMarkersIterator::new(web_vtt.cues.iter().map(|c| {
                Label::new(
                    c.payload.clone(),
                    c.start.as_duration(),
                    c.end.as_duration(),
                )
            }))
            .collect())
        }
        Some(ext) if ext == "srt" => {
            fn srt_timestamp_to_time_marker(t: &srtlib::Timestamp) -> Duration {
                let (hh, mm, ss, millis) = t.get();
                Duration::from_hours(hh as u64)
                    + Duration::from_mins(mm as u64)
                    + Duration::from_secs(ss as u64)
                    + Duration::from_millis(millis as u64)
            }
            let subtitles = srtlib::Subtitles::parse_from_file(path, None)?;
            Ok(IntoTimeMarkersIterator::new(subtitles.into_iter().map(|x| {
                Label::new(
                    x.text,
                    srt_timestamp_to_time_marker(&x.start_time),
                    srt_timestamp_to_time_marker(&x.end_time),
                )
            }))
            .collect())
        }
        Some(ext) if ext == "txt" => {
            let labels = auda::read(File::open(path)?)?;
            Ok(IntoTimeMarkersIterator::new(labels.into_iter()).collect())
        }
        _ => Err(format!("Unsupported marker file {}", path.display()).into()),
    }
}

#[cfg(test)]
pub fn write_marker_file(
    path: &Path,
    markers: &[TimeMarker],
) -> Result<(), Box<dyn std::error::Error>> {
    struct FromTimeMarkersIterator<I> {
        iter: I,
    }

    impl<I> FromTimeMarkersIterator<I> {
        const fn new(iter: I) -> Self {
            Self { iter }
        }
    }

    impl<'a, I: Iterator<Item = &'a TimeMarker>> Iterator for FromTimeMarkersIterator<I> {
        type Item = (&'a str, Duration, Duration);

        fn next(&mut self) -> Option<Self::Item> {
            self.iter.next().map(|tm| {
                let end = if tm.ty == MarkerType::RegionStart {
                    let next_tm = self.iter.next().expect("Expected interval end marker");
                    assert!(
                        next_tm.ty == MarkerType::RegionEnd,
                        "Expected interval end marker"
                    );
                    next_tm.t
                } else {
                    tm.t
                };
                (tm.name.as_str(), tm.t, end)
            })
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            let (lower, upper) = self.iter.size_hint();
            (lower / 2, upper)
        }
    }

    match path.extension() {
        Some(ext) if ext == "vtt" => {
            let web_vtt = vtt::WebVtt {
                header: vtt::VttHeader::default(),
                cues: FromTimeMarkersIterator::new(markers.iter())
                    .map(|(name, start, end)| vtt::VttCue {
                        identifier: None,
                        start: vtt::VttTimestamp::new(start),
                        end: vtt::VttTimestamp::new(end),
                        settings: None,
                        payload: name.to_string(),
                    })
                    .collect(),
            };

            // deserializer of vtt is wrong
            let cues = web_vtt
                .cues
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n\n");

            std::fs::write(path, format!("WEBVTT\n\n{cues}"))?;
            Ok(())
        }
        Some(ext) if ext == "srt" => {
            srtlib::Subtitles::new_from_vec(
                FromTimeMarkersIterator::new(markers.iter())
                    .map(|(name, start, end)| srtlib::Subtitle {
                        num: 0,
                        start_time: srtlib::Timestamp::from_milliseconds(start.as_millis() as u32),
                        end_time: srtlib::Timestamp::from_milliseconds(end.as_millis() as u32),
                        text: name.to_string(),
                    })
                    .collect(),
            )
            .write_to_file(path, None)?;
            Ok(())
        }
        Some(ext) if ext == "txt" => {
            let labels = FromTimeMarkersIterator::new(markers.iter())
                .map(|(name, start, end)| (name.to_string(), start, end));
            auda::write(File::create(path)?, labels)?;
            Ok(())
        }
        _ => Err(format!("Unsupported marker file {}", path.display()).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn example_markers() -> [TimeMarker; 4] {
        [
            TimeMarker {
                name: "1".to_string(),
                t: Duration::from_millis(209),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "23".to_string(),
                t: Duration::from_millis(917),
                ty: MarkerType::RegionStart,
            },
            TimeMarker {
                name: "23".to_string(),
                t: Duration::from_millis(2287),
                ty: MarkerType::RegionEnd,
            },
            TimeMarker {
                name: "4".to_string(),
                t: Duration::from_millis(3251),
                ty: MarkerType::Point,
            },
        ]
    }

    fn exact_example_markers() -> Vec<TimeMarker> {
        vec![
            TimeMarker {
                name: "1".to_string(),
                t: Duration::from_nanos(208_980_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "23".to_string(),
                t: Duration::from_nanos(917_188_000),
                ty: MarkerType::RegionStart,
            },
            TimeMarker {
                name: "23".to_string(),
                t: Duration::from_nanos(2_287_166_000),
                ty: MarkerType::RegionEnd,
            },
            TimeMarker {
                name: "4".to_string(),
                t: Duration::from_nanos(3_250_794_000),
                ty: MarkerType::Point,
            },
        ]
    }

    fn s11() -> Vec<TimeMarker> {
        vec![
            TimeMarker {
                name: "s0".to_string(),
                t: Duration::from_nanos(0),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s1".to_string(),
                t: Duration::from_nanos(23_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s3".to_string(),
                t: Duration::from_nanos(45_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s4".to_string(),
                t: Duration::from_nanos(68_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s5".to_string(),
                t: Duration::from_nanos(91_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s6".to_string(),
                t: Duration::from_nanos(113_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s7".to_string(),
                t: Duration::from_nanos(136_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s8".to_string(),
                t: Duration::from_nanos(159_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s9".to_string(),
                t: Duration::from_nanos(181_000),
                ty: MarkerType::Point,
            },
            TimeMarker {
                name: "s10".to_string(),
                t: Duration::from_nanos(204_000),
                ty: MarkerType::Point,
            },
        ]
    }

    #[test]
    fn test_unsupported_read_marker_file() {
        let path = Path::new("file.png");
        assert!(read_marker_file(path).is_err());
    }

    #[test]
    fn test_read_marker_file_vtt() {
        let path = Path::new("./src/markers/ex_markers.vtt");
        assert_eq!(read_marker_file(path).unwrap(), example_markers());
    }

    #[test]
    fn test_read_marker_file_srt() {
        let path = Path::new("./src/markers/ex_markers.srt");
        assert_eq!(read_marker_file(path).unwrap(), example_markers());
    }

    #[test]
    fn test_read_marker_file_txt() {
        let path = Path::new("./src/markers/ex_markers.txt");
        assert_eq!(read_marker_file(path).unwrap(), exact_example_markers());
    }

    #[test]
    fn test_s11() {
        let path = Path::new("./src/markers/s11.txt");
        assert_eq!(read_marker_file(path).unwrap(), s11());
    }

    #[test]
    fn test_unsupported_write_marker_file() {
        let path = Path::new("ex_markers.png");
        assert!(write_marker_file(path, &example_markers()).is_err());
    }

    #[test]
    fn test_write_srt_marker_file() {
        let path = tempfile::NamedTempFile::new()
            .unwrap()
            .path()
            .with_extension("srt");
        assert!(write_marker_file(&path, &example_markers()).is_ok());
        assert_eq!(read_marker_file(&path).unwrap(), example_markers());
    }

    #[test]
    fn test_write_vtt_marker_file() {
        let path = tempfile::NamedTempFile::new()
            .unwrap()
            .path()
            .with_extension("vtt");
        assert!(write_marker_file(&path, &example_markers()).is_ok());
        assert_eq!(read_marker_file(&path).unwrap(), example_markers());
    }

    #[test]
    fn test_write_txt_marker_file() {
        let path = tempfile::NamedTempFile::new()
            .unwrap()
            .path()
            .with_extension("txt");
        assert!(write_marker_file(&path, &exact_example_markers()).is_ok());
        assert_eq!(read_marker_file(&path).unwrap(), exact_example_markers());
    }

    #[test]
    fn test_write_s11_marker_file() {
        let path = tempfile::NamedTempFile::new()
            .unwrap()
            .path()
            .with_extension("txt");
        assert!(write_marker_file(&path, &s11()).is_ok());
        assert_eq!(read_marker_file(&path).unwrap(), s11());
    }
}
