//! Provides functionality for reading and writing marker labels in the [Audacity label file format](https://manual.audacityteam.org/man/importing_and_exporting_labels.html),
//! which are tab-separated text files containing start and end times along with labels.
//!
//! Firstly we parse them as string CSV and then read them directly into Duration

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::error::Error;
use std::fmt;
use std::io::Read;
use std::time::Duration;

#[derive(Serialize, Deserialize, PartialEq, Eq, Clone, Debug)]
pub struct Label {
    pub start: Seconds,
    pub end: Seconds,
    #[serde(default)]
    pub text: String,
}

impl Label {
    pub fn new(text: String, start: Duration, end: Duration) -> Self {
        Self {
            start: Seconds(start),
            end: Seconds(end),
            text,
        }
    }
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub struct Seconds(pub Duration);

impl Serialize for Seconds {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut seconds = format!("{}.{:09}", self.0.as_secs(), self.0.subsec_nanos());
        while seconds.ends_with('0') {
            seconds.pop();
        }
        serializer.serialize_str(&seconds)
    }
}

impl<'de> Deserialize<'de> for Seconds {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct SecondsVisitor;

        impl Visitor<'_> for SecondsVisitor {
            type Value = Seconds;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a non-negative time in seconds")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                parse_seconds(value).map(Seconds).map_err(E::custom)
            }
        }

        deserializer.deserialize_str(SecondsVisitor)
    }
}

fn parse_seconds(value: &str) -> Result<Duration, &'static str> {
    let seconds = value.parse::<f64>().map_err(|_| "invalid time value")?;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err("invalid time value");
    }

    Duration::try_from_secs_f64(seconds).map_err(|_| "time value is too large")
}

pub(super) fn read<R: Read>(reader: R) -> Result<Vec<Label>, Box<dyn Error>> {
    let mut csv = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .has_headers(false)
        .from_reader(reader);
    let mut labels = Vec::new();

    for record in csv.records() {
        let record = record?;
        // ignore extended format with frequency ranges
        if record.get(0) == Some("\\") {
            continue;
        }

        let label: Label = record.deserialize(None)?;
        labels.push(label);
    }

    Ok(labels)
}

#[cfg(test)]
pub(super) fn write<W, I>(writer: W, labels: I) -> Result<(), Box<dyn Error>>
where
    W: std::io::Write,
    I: IntoIterator<Item = (String, Duration, Duration)>,
{
    let mut csv = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .has_headers(false)
        .from_writer(writer);

    for (text, start, end) in labels {
        csv.serialize(Label {
            start: Seconds(start),
            end: Seconds(end),
            text,
        })?;
    }

    csv.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_standard_format_example() {
        let labels = read(
            "2.150000\t2.150000\tpoint label at 2.15 seconds\n\
             3.400000\t6.100000\tregion label from 3.4 to 6.1 seconds\n"
                .as_bytes(),
        )
        .unwrap();
        assert_eq!(
            labels,
            vec![
                Label::new(
                    "point label at 2.15 seconds".to_string(),
                    Duration::new(2, 150_000_000),
                    Duration::new(2, 150_000_000)
                ),
                Label::new(
                    "region label from 3.4 to 6.1 seconds".to_string(),
                    Duration::new(3, 400_000_000),
                    Duration::new(6, 100_000_000)
                ),
            ]
        );
    }

    #[test]
    fn skips_frequency_ranges_in_extended_format_example() {
        let labels = read(
            "1.000000\t1.000000\tThis point was clicked at 6928.456055 Hz\n\
             \\\t6928.456055\t6928.456055\n\
             2.000000\t2.500000\tLow frequency undefined, High frequency 6334.588867 Hz\n\
             \\\t-1.000000\t6334.588867\n\
             3.000000\t3.500000\tLow frequency 8908.015625, High frequency undefined\n\
             \\\t8908.015625\t-1.000000\n\
             4.000000\t4.500000\tLow frequency 1484.669312 Hz, High frequency 2969.338523 Hz\n\
             \\\t1484.669312\t2969.338523\n"
                .as_bytes(),
        )
        .unwrap();

        assert_eq!(
            labels,
            vec![
                Label::new(
                    "This point was clicked at 6928.456055 Hz".to_string(),
                    Duration::from_secs(1),
                    Duration::from_secs(1)
                ),
                Label::new(
                    "Low frequency undefined, High frequency 6334.588867 Hz".to_string(),
                    Duration::from_secs(2),
                    Duration::new(2, 500_000_000)
                ),
                Label::new(
                    "Low frequency 8908.015625, High frequency undefined".to_string(),
                    Duration::from_secs(3),
                    Duration::new(3, 500_000_000)
                ),
                Label::new(
                    "Low frequency 1484.669312 Hz, High frequency 2969.338523 Hz".to_string(),
                    Duration::from_secs(4),
                    Duration::new(4, 500_000_000)
                ),
            ]
        );
    }

    #[test]
    fn rejects_invalid_times() {
        assert!(read("not-a-time\t1\tlabel\n".as_bytes()).is_err());
    }

    #[test]
    fn parses_floating_point_times() {
        let labels = read("0.1234567899\t1e1\tlabel\n".as_bytes()).unwrap();

        assert_eq!(labels[0].start, Seconds(Duration::new(0, 123_456_790)));
        assert_eq!(labels[0].end, Seconds(Duration::from_secs(10)));
    }

    #[test]
    fn rejects_negative_and_non_finite_times() {
        for value in ["-1", "NaN", "inf"] {
            assert!(read(format!("{value}\t1\tlabel\n").as_bytes()).is_err());
        }
    }
}
