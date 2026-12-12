use std::error::Error;
use std::io;
use std::path::Path;

use crate::audio::*;

fn read_wav(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    let buffer = match spec.sample_format {
        hound::SampleFormat::Int => {
            let samples = reader.samples::<i32>().collect::<Result<Vec<_>, _>>()?;
            if samples.len() % channels != 0 {
                return Err(invalid_data("WAV has an incomplete audio frame").into());
            }
            GenericAudioBuffer::S32(audio_buffer_from_planes(
                normalize_integer_planes(deinterleave(samples, channels), spec.bits_per_sample)?,
                spec.sample_rate,
            )?)
        }
        hound::SampleFormat::Float => {
            let samples = reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?;
            if samples.len() % channels != 0 {
                return Err(invalid_data("WAV has an incomplete audio frame").into());
            }
            GenericAudioBuffer::F32(audio_buffer_from_planes(
                deinterleave(samples, channels),
                spec.sample_rate,
            )?)
        }
    };
    Ok(buffer)
}

fn wav_spec(audio: &Audio) -> Result<hound::WavSpec, io::Error> {
    let channels = u16::try_from(audio.channel_count())
        .map_err(|_| invalid_data("WAV audio has too many channels"))?;
    if channels == 0 || audio.sample_rate == 0 {
        return Err(invalid_data("audio has invalid format"));
    }
    let plane = audio
        .plane(0)
        .ok_or_else(|| invalid_data("audio has no channels"))?;
    let (bits_per_sample, sample_format) = match plane {
        AudioPlane::U8(_) | AudioPlane::S8(_) => (8, hound::SampleFormat::Int),
        AudioPlane::U16(_) | AudioPlane::S16(_) => (16, hound::SampleFormat::Int),
        AudioPlane::U24(_) | AudioPlane::S24(_) => (24, hound::SampleFormat::Int),
        AudioPlane::U32(_) | AudioPlane::S32(_) => (32, hound::SampleFormat::Int),
        AudioPlane::F32(_) | AudioPlane::F64(_) => (32, hound::SampleFormat::Float),
    };
    Ok(hound::WavSpec {
        channels,
        sample_rate: audio.sample_rate,
        bits_per_sample,
        sample_format,
    })
}

fn wav_integer_sample(plane: AudioPlane<'_>, frame: usize) -> Result<i32, io::Error> {
    match plane {
        AudioPlane::U8(samples) => samples.get(frame).map(|&sample| i32::from(sample) - 128),
        AudioPlane::U16(samples) => samples.get(frame).map(|&sample| i32::from(sample) - 32_768),
        AudioPlane::U24(samples) => samples
            .get(frame)
            .map(|sample| sample.clamped().0 as i32 - 8_388_608),
        AudioPlane::U32(samples) => samples
            .get(frame)
            .map(|&sample| (i64::from(sample) - 2_147_483_648) as i32),
        AudioPlane::S8(samples) => samples.get(frame).map(|&sample| i32::from(sample)),
        AudioPlane::S16(samples) => samples.get(frame).map(|&sample| i32::from(sample)),
        AudioPlane::S24(samples) => samples.get(frame).map(|sample| sample.clamped().inner()),
        AudioPlane::S32(samples) => samples.get(frame).copied(),
        AudioPlane::F32(_) | AudioPlane::F64(_) => None,
    }
    .ok_or_else(|| invalid_data("audio planes have incompatible sample formats or lengths"))
}

fn write_wav(path: &Path, audio: &Audio) -> Result<(), Box<dyn Error>> {
    let spec = wav_spec(audio)?;
    let frames = match audio.plane(0) {
        Some(AudioPlane::U8(samples)) => samples.len(),
        Some(AudioPlane::U16(samples)) => samples.len(),
        Some(AudioPlane::U24(samples)) => samples.len(),
        Some(AudioPlane::U32(samples)) => samples.len(),
        Some(AudioPlane::S8(samples)) => samples.len(),
        Some(AudioPlane::S16(samples)) => samples.len(),
        Some(AudioPlane::S24(samples)) => samples.len(),
        Some(AudioPlane::S32(samples)) => samples.len(),
        Some(AudioPlane::F32(samples)) => samples.len(),
        Some(AudioPlane::F64(samples)) => samples.len(),
        None => return Err(invalid_data("audio has no channels").into()),
    };
    for channel in 1..usize::from(spec.channels) {
        let channel_frames = match audio
            .plane(channel)
            .ok_or_else(|| invalid_data("audio is missing a channel"))?
        {
            AudioPlane::U8(samples) => samples.len(),
            AudioPlane::U16(samples) => samples.len(),
            AudioPlane::U24(samples) => samples.len(),
            AudioPlane::U32(samples) => samples.len(),
            AudioPlane::S8(samples) => samples.len(),
            AudioPlane::S16(samples) => samples.len(),
            AudioPlane::S24(samples) => samples.len(),
            AudioPlane::S32(samples) => samples.len(),
            AudioPlane::F32(samples) => samples.len(),
            AudioPlane::F64(samples) => samples.len(),
        };
        if channel_frames != frames {
            return Err(invalid_data("audio planes have different lengths").into());
        }
    }
    let mut writer = hound::WavWriter::create(path, spec)?;

    for frame in 0..frames {
        for channel in 0..usize::from(spec.channels) {
            let plane = audio
                .plane(channel)
                .ok_or_else(|| invalid_data("audio is missing a channel"))?;
            match plane {
                AudioPlane::F32(samples) => writer.write_sample(
                    *samples
                        .get(frame)
                        .ok_or_else(|| invalid_data("audio planes have different lengths"))?,
                )?,
                AudioPlane::F64(samples) => writer.write_sample(
                    *samples
                        .get(frame)
                        .ok_or_else(|| invalid_data("audio planes have different lengths"))?
                        as f32,
                )?,
                integer_plane => writer.write_sample(wav_integer_sample(integer_plane, frame)?)?,
            }
        }
    }
    writer.finalize()?;
    Ok(())
}
