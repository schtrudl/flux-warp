//! Reading and writing FLAC audio files
//!
//! The only complication here is that it always returns i32 (with shifted sample values for lower bit depths)

use flac_codec::metadata::ChannelMask;
use symphonia::core::audio::Position;

use crate::audio::*;
use std::error::Error;
use std::path::Path;

fn channel_mask(mask: ChannelMask) -> Channels {
    mask.channels()
        .map(|c| match c {
            flac_codec::metadata::Channel::FrontLeft => Position::FRONT_LEFT,
            flac_codec::metadata::Channel::FrontRight => Position::FRONT_RIGHT,
            flac_codec::metadata::Channel::FrontCenter => Position::FRONT_CENTER,
            flac_codec::metadata::Channel::Lfe => Position::LFE1,
            flac_codec::metadata::Channel::BackLeft => Position::REAR_LEFT,
            flac_codec::metadata::Channel::BackRight => Position::REAR_RIGHT,
            flac_codec::metadata::Channel::FrontLeftOfCenter => Position::FRONT_LEFT_CENTER,
            flac_codec::metadata::Channel::FrontRightOfCenter => Position::FRONT_RIGHT_CENTER,
            flac_codec::metadata::Channel::BackCenter => Position::REAR_CENTER,
            flac_codec::metadata::Channel::SideLeft => Position::SIDE_LEFT,
            flac_codec::metadata::Channel::SideRight => Position::SIDE_RIGHT,
            flac_codec::metadata::Channel::TopCenter => Position::TOP_CENTER,
            flac_codec::metadata::Channel::TopFrontLeft => Position::TOP_FRONT_LEFT,
            flac_codec::metadata::Channel::TopFrontCenter => Position::TOP_FRONT_CENTER,
            flac_codec::metadata::Channel::TopFrontRight => Position::TOP_FRONT_RIGHT,
            flac_codec::metadata::Channel::TopRearLeft => Position::TOP_REAR_LEFT,
            flac_codec::metadata::Channel::TopRearCenter => Position::TOP_REAR_CENTER,
            flac_codec::metadata::Channel::TopRearRight => Position::TOP_REAR_RIGHT,
        })
        .fold(Position::empty(), |acc, c| acc | c)
        .into()
}

pub struct Flac;

impl Decoder for Flac {
    fn is_supported(path: &Path) -> bool {
        path.extension().map_or(false, |ext| ext == "flac")
    }

    fn read(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>> {
        use flac_codec::decode::{FlacSampleReader, Metadata};

        let mut reader = FlacSampleReader::open(path)?;
        let mut interleaved_samples = Vec::new();
        reader.read_to_end(&mut interleaved_samples)?;
        let spec = AudioSpec::new(reader.sample_rate(), channel_mask(reader.channel_mask()));
        let channels = spec.channels().count();
        if channels == 0 || interleaved_samples.len() % channels != 0 {
            return Err(invalid_data("FLAC has an incomplete audio frame").into());
        }
        let n_frames = interleaved_samples.len() / channels;
        match reader.bits_per_sample() {
            8 => {
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                for sample in &mut interleaved_samples {
                    *sample = sample.wrapping_shl(32 - 8);
                }
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                Ok(GenericAudioBuffer::S8(audio_buffer))
            }
            16 => {
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                for sample in &mut interleaved_samples {
                    *sample = sample.wrapping_shl(32 - 16);
                }
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                Ok(GenericAudioBuffer::S16(audio_buffer))
            }
            24 => {
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                for sample in &mut interleaved_samples {
                    *sample = sample.wrapping_shl(32 - 24);
                }
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                Ok(GenericAudioBuffer::S24(audio_buffer))
            }
            32 => {
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                Ok(GenericAudioBuffer::S32(audio_buffer))
            }
            _ => Err(invalid_data("unsupported bits per sample").into()),
        }
    }
}

impl Encoder for Flac {
    fn supported_sample_format() -> &'static [SampleFormat] {
        &[
            SampleFormat::S8,
            SampleFormat::S16,
            SampleFormat::S24,
            SampleFormat::S32,
        ]
    }

    fn write(path: &Path, audio: &GenericAudioBuffer) -> Result<(), Box<dyn Error>> {
        use flac_codec::encode::{FlacSampleWriter, Options};

        let bits_per_sample = match audio {
            GenericAudioBuffer::S8(_) => 8,
            GenericAudioBuffer::S16(_) => 16,
            GenericAudioBuffer::S24(_) => 24,
            GenericAudioBuffer::S32(_) => 32,
            _ => return Err("unsupported audio format".into()),
        };
        let mut encoder = FlacSampleWriter::create(
            path,
            Options::default(),
            audio.spec().rate(),
            bits_per_sample,
            // TODO: channel mapping
            u8::try_from(audio.spec().channels().count())
                .map_err(|_| "Audio has too many channels")?,
            audio.samples_interleaved().try_into().ok(),
        )?;

        let mut interleaved_samples = Vec::new();
        match audio {
            GenericAudioBuffer::S8(buffer) => {
                buffer.copy_to_vec_interleaved(&mut interleaved_samples);
                for sample in &mut interleaved_samples {
                    *sample >>= 32 - 8;
                }
            }
            GenericAudioBuffer::S16(buffer) => {
                buffer.copy_to_vec_interleaved(&mut interleaved_samples);
                for sample in &mut interleaved_samples {
                    *sample >>= 32 - 16;
                }
            }
            GenericAudioBuffer::S24(buffer) => {
                buffer.copy_to_vec_interleaved(&mut interleaved_samples);
                for sample in &mut interleaved_samples {
                    *sample >>= 32 - 24;
                }
            }
            GenericAudioBuffer::S32(buffer) => {
                buffer.copy_to_vec_interleaved(&mut interleaved_samples);
            }
            _ => return Err("unsupported audio format".into()),
        }

        encoder.write(&interleaved_samples)?;
        encoder.finalize()?;
        Ok(())
    }
}

#[test]
fn test_stereo_sine_s16_flac() {
    let path = Path::new("music/stereo-sine-s16.flac");
    let audio = Flac::read(path).unwrap();
    assert!(matches!(audio, GenericAudioBuffer::S16(_)));
    assert_eq!(audio.spec().channels().count(), 2);
    assert_eq!(audio.spec().rate(), 44100);
    assert_eq!(audio.frames(), 30 * 44_100);
    let directory = tempfile::tempdir().unwrap();
    let round_trip_path = directory.path().join("round-trip.flac");
    Flac::write(&round_trip_path, &audio).unwrap();
    let round_trip_audio = Flac::read(&round_trip_path).unwrap();
    assert!(matches!(round_trip_audio, GenericAudioBuffer::S16(_)));
    assert_eq!(round_trip_audio.spec().channels().count(), 2);
    assert_eq!(round_trip_audio.spec().rate(), 44100);
    assert_eq!(round_trip_audio.frames(), 30 * 44_100);
}

#[test]
fn test_supported_sample_format_round_trips_flac() {
    let directory = tempfile::tempdir().unwrap();
    for sample_format in Flac::supported_sample_format() {
        let input = directory
            .path()
            .join(format!("input-{sample_format:?}.flac"));
        let output = directory
            .path()
            .join(format!("output-{sample_format:?}.flac"));
        let audio = test_buffer_f64();
        let audio = export_buffer(&audio, *sample_format);
        Flac::write(&input, &audio).unwrap();
        let audio = Flac::read(&input).unwrap();
        Flac::write(&output, &audio).unwrap();
        let audio = Flac::read(&output).unwrap();
        assert_generic_buffer(&audio);
    }
}
