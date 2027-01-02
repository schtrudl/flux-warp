//! Module for reading/writing audio files

use symphonia::core::audio::conv::{ConvertibleSample, FromSample};
use symphonia::core::audio::sample::{SampleFormat, i24, u24};
use symphonia::core::audio::{Audio as AudioAccess, AudioBuffer, AudioMut};
use symphonia::core::audio::{AudioSpec, Channels};

use std::error::Error;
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
    #[allow(unused, reason = "Used for tests")]
    fn supported_sample_format() -> &'static [SampleFormat];
    fn write(path: &Path, audio: &GenericAudioBuffer) -> Result<(), Box<dyn Error>>;
}

pub(super) fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(super) fn sample_format(buffer: &GenericAudioBuffer) -> SampleFormat {
    match buffer {
        GenericAudioBuffer::U8(_) => SampleFormat::U8,
        GenericAudioBuffer::U16(_) => SampleFormat::U16,
        GenericAudioBuffer::U24(_) => SampleFormat::U24,
        GenericAudioBuffer::U32(_) => SampleFormat::U32,
        GenericAudioBuffer::S8(_) => SampleFormat::S8,
        GenericAudioBuffer::S16(_) => SampleFormat::S16,
        GenericAudioBuffer::S24(_) => SampleFormat::S24,
        GenericAudioBuffer::S32(_) => SampleFormat::S32,
        GenericAudioBuffer::F32(_) => SampleFormat::F32,
        GenericAudioBuffer::F64(_) => SampleFormat::F64,
    }
}

pub fn read_audio_file(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>> {
    if Flac::is_supported(path) {
        return Flac::read(path);
    }

    if Wav::is_supported(path) {
        return Wav::read(path);
    }

    #[cfg(feature = "ffmpeg")]
    if ffmpeg::Ffmpeg::is_supported(path) {
        return ffmpeg::Ffmpeg::read(path);
    }

    Err("unsupported input audio format".into())
}

pub fn write_audio_file(path: &Path, audio: &GenericAudioBuffer) -> Result<(), Box<dyn Error>> {
    if Flac::is_supported(path) {
        return Flac::write(path, audio);
    }

    if Wav::is_supported(path) {
        return Wav::write(path, audio);
    }

    #[cfg(feature = "ffmpeg")]
    if ffmpeg::Ffmpeg::is_supported(path) {
        return ffmpeg::Ffmpeg::write(path, audio);
    }

    Err("unsupported output audio format".into())
}

pub fn processing_buffer<S: ConvertibleSample>(audio: &GenericAudioBuffer) -> Vec<Vec<S>> {
    let num_channels = audio.spec().channels().count();
    let num_samples = audio.samples_planar();
    let mut buffer = vec![vec![S::MID; num_samples]; num_channels];
    audio.copy_to_slice_planar(&mut buffer);
    buffer
}

#[cfg(test)]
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

pub(crate) fn pack_export_buffer<S: ConvertibleSample>(
    data: &[Vec<S>],
    spec: AudioSpec,
    target_sample_format: SampleFormat,
) -> GenericAudioBuffer
where
    u8: FromSample<S>,
    u16: FromSample<S>,
    u24: FromSample<S>,
    u32: FromSample<S>,
    i8: FromSample<S>,
    i16: FromSample<S>,
    i24: FromSample<S>,
    i32: FromSample<S>,
    f32: FromSample<S>,
    f64: FromSample<S>,
{
    let num_channels = data.len();
    assert_eq!(num_channels, spec.channels().count());
    let num_frames = data[0].len();
    let mut audio = GenericAudioBuffer::new(target_sample_format, spec, num_frames);
    audio.resize_uninit(num_frames);
    match &mut audio {
        GenericAudioBuffer::U8(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::U16(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::U24(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::U32(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::S8(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::S16(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::S24(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::S32(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::F32(buffer) => buffer.copy_from_slice_planar(data),
        GenericAudioBuffer::F64(buffer) => buffer.copy_from_slice_planar(data),
    }
    audio
}

pub(crate) fn apply_start_start_aligned<S: ConvertibleSample>(
    start_aligned: crate::mapper::StartAligned,
    spec: &AudioSpec,
    mut data: Vec<Vec<S>>,
) -> Vec<Vec<S>> {
    match start_aligned {
        crate::mapper::StartAligned::Aligned => data,
        crate::mapper::StartAligned::TimeStretch => data,
        crate::mapper::StartAligned::InsertSilence(duration) => {
            let silent_samples = (duration.as_secs_f64() * spec.rate() as f64) as usize;
            for channel_plane in &mut data {
                channel_plane.splice(0..0, std::iter::repeat_n(S::MID, silent_samples));
            }
            data
        }
        crate::mapper::StartAligned::Offset(_duration) => data,
    }
}

#[cfg(test)]
pub(crate) fn test_buffer_f64() -> AudioBuffer<f64> {
    let data = [1.0, 0.5, 0.0, 0.0, -0.5, -1.0];
    let spec = AudioSpec::new(44_100, Channels::Discrete(2));
    let mut audio = AudioBuffer::<f64>::new(spec.clone(), 3);
    audio.resize_uninit(3);
    audio.copy_from_slice_interleaved(&data);
    audio
}

#[cfg(test)]
pub(crate) fn assert_generic_buffer(audio: &GenericAudioBuffer) {
    let data = [[1.0, 0.0, -0.5], [0.5, 0.0, -1.0]];
    let processed = processing_buffer::<f64>(audio);
    assert!((processed[0][0] - data[0][0]).abs() < 1e-2);
    assert!((processed[1][0] - data[1][0]).abs() < 1e-2);
    assert_eq!(processed[0][1..], data[0][1..]);
    assert_eq!(processed[1][1..], data[1][1..]);
}

#[cfg(test)]
pub fn assert_generic_buffer_approx_eq(a: &GenericAudioBuffer, b: &GenericAudioBuffer) {
    assert_eq!(a.spec(), b.spec());

    macro_rules! assert_integer_planes_eq {
        ($a:expr, $b:expr) => {{
            for ch in 0..$a.num_planes() {
                let a_plane = $a.plane(ch).unwrap();
                let b_plane = $b.plane(ch).unwrap();
                assert_eq!(a_plane, b_plane);
            }
        }};
    }

    macro_rules! assert_float_planes_approx_eq {
        ($a:expr, $b:expr, $epsilon:expr) => {{
            for ch in 0..$a.num_planes() {
                let a_plane = $a.plane(ch).unwrap();
                let b_plane = $b.plane(ch).unwrap();
                assert_eq!(a_plane.len(), b_plane.len());
                for (i, &sample) in a_plane.iter().enumerate() {
                    assert!((sample - b_plane[i]).abs() < $epsilon);
                }
            }
        }};
    }

    match (a, b) {
        (GenericAudioBuffer::U8(a), GenericAudioBuffer::U8(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::U16(a), GenericAudioBuffer::U16(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::U24(a), GenericAudioBuffer::U24(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::U32(a), GenericAudioBuffer::U32(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::S8(a), GenericAudioBuffer::S8(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::S16(a), GenericAudioBuffer::S16(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::S24(a), GenericAudioBuffer::S24(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::S32(a), GenericAudioBuffer::S32(b)) => {
            assert_integer_planes_eq!(a, b);
        }
        (GenericAudioBuffer::F32(a), GenericAudioBuffer::F32(b)) => {
            assert_float_planes_approx_eq!(a, b, f32::EPSILON);
        }
        (GenericAudioBuffer::F64(a), GenericAudioBuffer::F64(b)) => {
            assert_float_planes_approx_eq!(a, b, f64::EPSILON);
        }
        _ => panic!("Unsupported audio format"),
    }
}

#[cfg(test)]
mod tests {
    use symphonia::core::audio::sample::SampleFormat;

    use crate::audio::{AudioAccess, AudioSpec, Channels};
    use crate::audio::{
        assert_generic_buffer, assert_generic_buffer_approx_eq, export_buffer, pack_export_buffer,
    };

    fn sine_export2processing_round_trip(target_sample_format: SampleFormat) {
        let buffer = crate::audio::test_buffer_f64();
        let exported = export_buffer(&buffer, target_sample_format);
        assert_generic_buffer(&exported);
        let reexported = export_buffer(&buffer, target_sample_format);
        assert_generic_buffer_approx_eq(&exported, &reexported);

        let data = (0..buffer.num_planes())
            .map(|ch| buffer.plane(ch).unwrap().to_vec())
            .collect::<Vec<_>>();
        let packed = pack_export_buffer(
            &data,
            AudioSpec::new(44_100, Channels::Discrete(2)),
            target_sample_format,
        );
        assert_generic_buffer_approx_eq(&exported, &packed);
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
