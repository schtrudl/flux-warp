//!

use symphonia::core::audio::sample::{Sample, SampleFormat, i24, u24};
use symphonia::core::audio::{Audio as AudioAccess, AudioBuffer, AudioMut, Position};
use symphonia::core::audio::{AudioSpec, Channels};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::io;
use std::path::Path;

#[cfg(feature = "ffmpeg")]
mod ffmpeg;
mod flac;
//mod rust_dec;
mod wav;

pub use flac::Flac;
pub use symphonia::core::audio::GenericAudioBuffer;
pub use wav::Wav;

pub trait Decoder {
    fn is_supported(path: &Path) -> bool;
    fn read(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>>;
}

pub trait Encoder {
    fn supported_sample_format() -> &'static [SampleFormat];
    fn write(path: &Path, audio: &GenericAudioBuffer) -> Result<(), Box<dyn Error>>;
}

pub(super) fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) fn processing_buffer(audio: &GenericAudioBuffer) -> AudioBuffer<f64> {
    let mut buffer = AudioBuffer::<f64>::new(audio.spec().clone(), audio.frames());
    buffer.resize_uninit(audio.frames());
    audio.copy_to(&mut buffer);
    buffer
}

pub(crate) fn export_buffer(
    audio: &AudioBuffer<f64>,
    target_sample_format: SampleFormat,
) -> GenericAudioBuffer {
    let mut buffer =
        GenericAudioBuffer::new(target_sample_format, audio.spec().clone(), audio.frames());
    buffer.resize_uninit(audio.frames());
    match &mut buffer {
        GenericAudioBuffer::U8(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::U16(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::U24(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::U32(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::S8(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::S16(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::S24(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::S32(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::F32(audio_buffer) => audio_buffer.copy_from(audio),
        GenericAudioBuffer::F64(audio_buffer) => audio_buffer.copy_from(audio),
    }
    buffer
}

#[cfg(test)]
pub fn test_buffer_f64() -> AudioBuffer<f64> {
    let data = [1.0, 0.5, 0.0, 0.0, -0.5, -1.0];
    let spec = AudioSpec::new(44_100, Channels::Discrete(2));
    let mut audio = AudioBuffer::<f64>::new(spec.clone(), 3);
    audio.resize_uninit(3);
    audio.copy_from_slice_interleaved(&data);
    audio
}

#[cfg(test)]
pub fn assert_generic_buffer(audio: &GenericAudioBuffer) {
    let data = [1.0, 0.5, 0.0, 0.0, -0.5, -1.0];
    let processed = processing_buffer(audio);
    let mut end: Vec<f64> = Vec::new();
    processed.copy_to_vec_interleaved(&mut end);
    assert!((end[0] - data[0]).abs() < 1e-2);
    assert_eq!(end[1..], data[1..]);
}

#[cfg(test)]
mod tests {
    use symphonia::core::audio::sample::SampleFormat;

    use crate::audio::assert_generic_buffer;
    use crate::audio::export_buffer;

    fn sine_export2processing_round_trip(target_sample_format: SampleFormat) {
        let buffer = crate::audio::test_buffer_f64();
        let exported = export_buffer(&buffer, target_sample_format);
        assert_generic_buffer(&exported);
    }

    #[test]
    fn test_sine_export2processing_round_trip() {
        sine_export2processing_round_trip(SampleFormat::U8);
        sine_export2processing_round_trip(SampleFormat::U16);
        sine_export2processing_round_trip(SampleFormat::U24);
        sine_export2processing_round_trip(SampleFormat::U32);
        sine_export2processing_round_trip(SampleFormat::S8);
        sine_export2processing_round_trip(SampleFormat::S16);
        sine_export2processing_round_trip(SampleFormat::S24);
        sine_export2processing_round_trip(SampleFormat::S32);
        sine_export2processing_round_trip(SampleFormat::F32);
        sine_export2processing_round_trip(SampleFormat::F64);
    }
}

/*
pub(super) fn sample_format(buffer: &GenericAudioBufferRef<'_>) -> SampleFormat {
    match buffer {
        GenericAudioBufferRef::U8(_) => SampleFormat::U8,
        GenericAudioBufferRef::U16(_) => SampleFormat::U16,
        GenericAudioBufferRef::U24(_) => SampleFormat::U24,
        GenericAudioBufferRef::U32(_) => SampleFormat::U32,
        GenericAudioBufferRef::S8(_) => SampleFormat::S8,
        GenericAudioBufferRef::S16(_) => SampleFormat::S16,
        GenericAudioBufferRef::S24(_) => SampleFormat::S24,
        GenericAudioBufferRef::S32(_) => SampleFormat::S32,
        GenericAudioBufferRef::F32(_) => SampleFormat::F32,
        GenericAudioBufferRef::F64(_) => SampleFormat::F64,
    }
}

fn append_buffer<S, A>(destination: &mut AudioBuffer<S>, source: &A) -> Result<(), io::Error>
where
    S: Sample,
    A: AudioAccess<S>,
{
    if destination.spec() != source.spec() {
        return Err(invalid_data("decoded audio specification changed"));
    }

    let start = destination.frames();
    let frames = source.frames();
    let end = start
        .checked_add(frames)
        .ok_or_else(|| invalid_data("decoded audio is too large"))?;
    destination.grow_capacity(end);
    destination.resize_with_silence(end);

    for channel in 0..source.num_planes() {
        let source_plane = source
            .plane(channel)
            .ok_or_else(|| invalid_data("decoded audio is missing a channel"))?;
        destination
            .plane_mut(channel)
            .ok_or_else(|| invalid_data("audio buffer is missing a channel"))?[start..end]
            .copy_from_slice(source_plane);
    }
    Ok(())
}

fn append_decoded_buffer(
    buffer: &mut Option<GenericAudioBuffer>,
    decoded: GenericAudioBufferRef<'_>,
    sample_rate: u32,
) -> Result<(), io::Error> {
    if decoded.num_planes() == 0 {
        return Err(invalid_data("decoded audio has no channels"));
    }
    if decoded.spec().rate() != sample_rate {
        return Err(invalid_data("audio sample rate changed while decoding"));
    }

    if buffer.is_none() {
        *buffer = Some(GenericAudioBuffer::new(
            sample_format(&decoded),
            decoded.spec().clone(),
            0,
        ));
    }

    let destination = buffer
        .as_mut()
        .ok_or_else(|| invalid_data("audio buffer could not be initialized"))?;
    match (&decoded, destination) {
        (GenericAudioBufferRef::U8(src), GenericAudioBuffer::U8(dst)) => append_buffer(dst, *src)?,
        (GenericAudioBufferRef::U16(src), GenericAudioBuffer::U16(dst)) => {
            append_buffer(dst, *src)?
        }
        (GenericAudioBufferRef::U24(src), GenericAudioBuffer::U24(dst)) => {
            append_buffer(dst, *src)?
        }
        (GenericAudioBufferRef::U32(src), GenericAudioBuffer::U32(dst)) => {
            append_buffer(dst, *src)?
        }
        (GenericAudioBufferRef::S8(src), GenericAudioBuffer::S8(dst)) => append_buffer(dst, *src)?,
        (GenericAudioBufferRef::S16(src), GenericAudioBuffer::S16(dst)) => {
            append_buffer(dst, *src)?
        }
        (GenericAudioBufferRef::S24(src), GenericAudioBuffer::S24(dst)) => {
            append_buffer(dst, *src)?
        }
        (GenericAudioBufferRef::S32(src), GenericAudioBuffer::S32(dst)) => {
            append_buffer(dst, *src)?
        }
        (GenericAudioBufferRef::F32(src), GenericAudioBuffer::F32(dst)) => {
            append_buffer(dst, *src)?
        }
        (GenericAudioBufferRef::F64(src), GenericAudioBuffer::F64(dst)) => {
            append_buffer(dst, *src)?
        }
        _ => return Err(invalid_data("audio sample format changed while decoding")),
    }

    Ok(())
}

fn audio_buffer_from_planes<T: Sample>(
    planes: Vec<Vec<T>>,
    sample_rate: u32,
) -> Result<AudioBuffer<T>, io::Error> {
    let channel_count =
        u16::try_from(planes.len()).map_err(|_| invalid_data("audio has too many channels"))?;
    let frames = planes.first().map_or(0, Vec::len);
    if planes.iter().any(|plane| plane.len() != frames) {
        return Err(invalid_data("audio planes have different lengths"));
    }

    let spec = AudioSpec::new(sample_rate, Channels::Discrete(channel_count));
    let mut buffer = AudioBuffer::new(spec, frames);
    buffer.resize_with_silence(frames);
    for (channel, plane) in planes.iter().enumerate() {
        buffer
            .plane_mut(channel)
            .ok_or_else(|| invalid_data("audio buffer is missing a channel"))?
            .copy_from_slice(plane);
    }
    Ok(buffer)
}

fn deinterleave<T: Copy>(samples: impl IntoIterator<Item = T>, channels: usize) -> Vec<Vec<T>> {
    let mut planes = vec![Vec::new(); channels];
    for (index, sample) in samples.into_iter().enumerate() {
        planes[index % channels].push(sample);
    }
    planes
}

fn normalize_integer_planes(
    planes: Vec<Vec<i32>>,
    bits_per_sample: u16,
) -> Result<Vec<Vec<i32>>, io::Error> {
    if !(1..=32).contains(&bits_per_sample) {
        return Err(invalid_data("unsupported integer audio bit depth"));
    }
    let shift = u32::from(32 - bits_per_sample);
    Ok(planes
        .into_iter()
        .map(|plane| {
            plane
                .into_iter()
                .map(|sample| sample.wrapping_shl(shift))
                .collect()
        })
        .collect())
}

pub fn read_audio_file(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>> {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("wav") => return read_wav(path),
        Some("flac") => return read_flac(path),
        _ => {}
    }

    match read_audio_file_using_symphonia(path) {
        Ok(audio) => Ok(audio),
        Err(symphonia_error) => {
            #[cfg(feature = "ffmpeg")]
            {
                match read_audio_file_using_ffmpeg(path) {
                    Ok(audio) => Ok(audio),
                    Err(ffmpeg_error) => Err(Box::new(AudioReadError {
                        symphonia: symphonia_error,
                        ffmpeg: ffmpeg_error,
                    })),
                }
            }
            #[cfg(not(feature = "ffmpeg"))]
            {
                Err(symphonia_error)
            }
        }
    }
}

pub fn write_audio_file(path: &Path, audio: &GenericAudioBuffer) -> Result<(), Box<dyn Error>> {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("wav") => write_wav(path, audio),
        Some("flac") => write_flac(path, audio),
        _ => Err(invalid_data("unsupported output audio format; use .wav or .flac").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symphonia::core::audio::{AudioSpec, Channels};

    fn stereo_i16_audio() -> Audio {
        let buffer = audio_buffer_from_planes(
            vec![vec![-32_768, -1, 32_767], vec![32_767, 1, -32_768]],
            48_000,
        )
        .unwrap();
        Audio {
            buffer: GenericAudioBuffer::S16(buffer),
            sample_rate: 48_000,
        }
    }

    fn assert_round_trip(path: &Path) {
        let expected = [
            vec![-32_768_i32 << 16, -1_i32 << 16, 32_767_i32 << 16],
            vec![32_767_i32 << 16, 1_i32 << 16, -32_768_i32 << 16],
        ];
        let decoded = read_audio_file(path).unwrap();
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.channel_count(), 2);
        match decoded.buffer {
            GenericAudioBuffer::S32(buffer) => {
                assert_eq!(buffer.plane(0).unwrap(), expected[0]);
                assert_eq!(buffer.plane(1).unwrap(), expected[1]);
            }
            _ => panic!("integer audio should decode into S32 samples"),
        }
    }

    #[test]
    fn reads_and_writes_wav_audio() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("audio.wav");

        write_audio_file(&path, &stereo_i16_audio()).unwrap();

        assert_round_trip(&path);
    }

    #[test]
    fn reads_and_writes_flac_audio() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("audio.flac");

        write_audio_file(&path, &stereo_i16_audio()).unwrap();

        assert_round_trip(&path);
    }

    #[test]
    fn preserves_float_wav_samples() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("audio.wav");
        let buffer = audio_buffer_from_planes(vec![vec![-0.75_f32, 0.0, 0.5]], 44_100).unwrap();
        let audio = Audio {
            buffer: GenericAudioBuffer::F32(buffer),
            sample_rate: 44_100,
        };

        write_audio_file(&path, &audio).unwrap();
        let decoded = read_audio_file(&path).unwrap();
        assert!(matches!(
            decoded.buffer,
            GenericAudioBuffer::F32(ref buffer)
                if buffer.plane(0).unwrap() == [-0.75, 0.0, 0.5]
        ));
    }

    #[test]
    fn appends_decoded_audio_preserving_channel_planes() {
        let spec = AudioSpec::new(48_000, Channels::Discrete(2));
        let mut decoded = AudioBuffer::<i16>::new(spec, 2);
        decoded.resize_with_silence(2);
        decoded.plane_mut(0).unwrap().copy_from_slice(&[1, 2]);
        decoded.plane_mut(1).unwrap().copy_from_slice(&[10, 20]);

        let mut buffer = None;
        append_decoded_buffer(&mut buffer, GenericAudioBufferRef::S16(&decoded), 48_000).unwrap();

        decoded.plane_mut(0).unwrap().copy_from_slice(&[3, 4]);
        decoded.plane_mut(1).unwrap().copy_from_slice(&[30, 40]);
        append_decoded_buffer(&mut buffer, GenericAudioBufferRef::S16(&decoded), 48_000).unwrap();

        let planes = match &buffer.as_ref().unwrap() {
            GenericAudioBuffer::S16(buffer) => {
                vec![
                    buffer.plane(0).unwrap().to_vec(),
                    buffer.plane(1).unwrap().to_vec(),
                ]
            }
            _ => panic!("decoded sample format should be preserved"),
        };

        assert_eq!(planes, [vec![1, 2, 3, 4], vec![10, 20, 30, 40]]);

        let audio = Audio {
            buffer: buffer.unwrap(),
            sample_rate: 48_000,
        };
        assert_eq!(audio.channel_count(), 2);
        assert!(matches!(
            audio.channel(0),
            Some(AudioPlane::S16(samples)) if samples == [1, 2, 3, 4]
        ));
        assert!(matches!(
            audio.plane(1),
            Some(AudioPlane::S16(samples)) if samples == [10, 20, 30, 40]
        ));
        assert!(audio.plane(2).is_none());
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn reports_both_errors_when_decoders_fail() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let error = match read_audio_file(file.path()) {
            Ok(_) => panic!("empty file should not decode as audio"),
            Err(error) => error.to_string(),
        };

        assert!(error.contains("Symphonia failed to read audio"));
        assert!(error.contains("FFmpeg fallback failed"));
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn deinterleaves_packed_ffmpeg_samples() {
        ffmpeg::init().unwrap();
        let mut frame = ffmpeg::frame::Audio::new(
            ffmpeg::format::Sample::I16(ffmpeg::format::sample::Type::Packed),
            2,
            ffmpeg::ChannelLayout::STEREO,
        );
        frame.set_rate(48_000);
        frame.plane_mut::<i16>(0).copy_from_slice(&[1, 10, 2, 20]);

        assert_eq!(
            ffmpeg_planes::<i16>(&frame).unwrap(),
            [vec![1, 2], vec![10, 20]]
        );
    }
}
*/
