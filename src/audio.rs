//!

use std::error::Error;
#[cfg(feature = "ffmpeg")]
use std::fmt;
use std::io;
use std::path::Path;

#[cfg(feature = "ffmpeg")]
use ffmpeg::frame::audio::Sample as FfmpegSample;
#[cfg(feature = "ffmpeg")]
use ffmpeg_next as ffmpeg;
use symphonia::core::audio::sample::{Sample, SampleFormat, i24, u24};
use symphonia::core::audio::{
    Audio as AudioAccess, AudioBuffer, AudioMut, GenericAudioBuffer, GenericAudioBufferRef,
};
use symphonia::core::audio::{AudioSpec, Channels};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub struct Audio {
    pub buffer: GenericAudioBuffer,
    pub sample_rate: u32,
}

/// A borrowed audio plane that retains its decoded sample format.
#[derive(Clone, Copy, Debug)]
pub enum AudioPlane<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    U24(&'a [u24]),
    U32(&'a [u32]),
    S8(&'a [i8]),
    S16(&'a [i16]),
    S24(&'a [i24]),
    S32(&'a [i32]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl Audio {
    /// Returns the number of decoded audio planes.
    pub fn channel_count(&self) -> usize {
        self.buffer.num_planes()
    }

    /// Returns the samples in a plane by its index in the channel layout.
    pub fn plane(&self, index: usize) -> Option<AudioPlane<'_>> {
        match &self.buffer {
            GenericAudioBuffer::U8(buffer) => buffer.plane(index).map(AudioPlane::U8),
            GenericAudioBuffer::U16(buffer) => buffer.plane(index).map(AudioPlane::U16),
            GenericAudioBuffer::U24(buffer) => buffer.plane(index).map(AudioPlane::U24),
            GenericAudioBuffer::U32(buffer) => buffer.plane(index).map(AudioPlane::U32),
            GenericAudioBuffer::S8(buffer) => buffer.plane(index).map(AudioPlane::S8),
            GenericAudioBuffer::S16(buffer) => buffer.plane(index).map(AudioPlane::S16),
            GenericAudioBuffer::S24(buffer) => buffer.plane(index).map(AudioPlane::S24),
            GenericAudioBuffer::S32(buffer) => buffer.plane(index).map(AudioPlane::S32),
            GenericAudioBuffer::F32(buffer) => buffer.plane(index).map(AudioPlane::F32),
            GenericAudioBuffer::F64(buffer) => buffer.plane(index).map(AudioPlane::F64),
        }
    }

    /// Returns a channel's samples by its index in the channel layout.
    pub fn channel(&self, index: usize) -> Option<AudioPlane<'_>> {
        self.plane(index)
    }
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn sample_format(buffer: &GenericAudioBufferRef<'_>) -> SampleFormat {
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

fn read_wav(path: &Path) -> Result<Audio, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(invalid_data("WAV has invalid audio format").into());
    }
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
    Ok(Audio {
        buffer,
        sample_rate: spec.sample_rate,
    })
}

fn read_flac(path: &Path) -> Result<Audio, Box<dyn Error>> {
    use flac_codec::decode::{FlacChannelReader, Metadata};

    let mut reader = FlacChannelReader::open(path)?;
    let sample_rate = reader.sample_rate();
    let channel_count = usize::from(reader.channel_count());
    let bits_per_sample = reader.bits_per_sample();
    if sample_rate == 0 || channel_count == 0 || !(1..=32).contains(&bits_per_sample) {
        return Err(invalid_data("FLAC has invalid audio format").into());
    }
    let mut planes = vec![Vec::new(); channel_count];
    loop {
        let frame_count = {
            let channels = reader.fill_buf()?;
            let frame_count = channels.first().map_or(0, |channel| channel.len());
            if frame_count == 0 {
                break;
            }
            if channels.len() != channel_count
                || channels.iter().any(|channel| channel.len() != frame_count)
            {
                return Err(invalid_data("FLAC decoded invalid channel data").into());
            }
            for (plane, channel) in planes.iter_mut().zip(channels) {
                plane.extend_from_slice(channel);
            }
            frame_count
        };
        reader.consume(frame_count);
    }

    Ok(Audio {
        buffer: GenericAudioBuffer::S32(audio_buffer_from_planes(
            normalize_integer_planes(planes, bits_per_sample as u16)?,
            sample_rate,
        )?),
        sample_rate,
    })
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

fn flac_plane(plane: AudioPlane<'_>) -> Result<(u32, Vec<i32>), io::Error> {
    let (bits_per_sample, samples) = match plane {
        AudioPlane::U8(samples) => (
            8,
            samples
                .iter()
                .map(|&sample| i32::from(sample) - 128)
                .collect(),
        ),
        AudioPlane::U16(samples) => (
            16,
            samples
                .iter()
                .map(|&sample| i32::from(sample) - 32_768)
                .collect(),
        ),
        AudioPlane::U24(samples) => (
            24,
            samples
                .iter()
                .map(|sample| sample.clamped().0 as i32 - 8_388_608)
                .collect(),
        ),
        AudioPlane::U32(samples) => (
            32,
            samples
                .iter()
                .map(|&sample| (i64::from(sample) - 2_147_483_648) as i32)
                .collect(),
        ),
        AudioPlane::S8(samples) => (8, samples.iter().map(|&sample| i32::from(sample)).collect()),
        AudioPlane::S16(samples) => (
            16,
            samples.iter().map(|&sample| i32::from(sample)).collect(),
        ),
        AudioPlane::S24(samples) => (
            24,
            samples
                .iter()
                .map(|sample| sample.clamped().inner())
                .collect(),
        ),
        AudioPlane::S32(samples) => (32, samples.to_vec()),
        AudioPlane::F32(samples) => (
            24,
            samples
                .iter()
                .map(|&sample| float_to_flac_sample(f64::from(sample), 24))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        AudioPlane::F64(samples) => (
            32,
            samples
                .iter()
                .map(|&sample| float_to_flac_sample(sample, 32))
                .collect::<Result<Vec<_>, _>>()?,
        ),
    };
    Ok((bits_per_sample, samples))
}

fn float_to_flac_sample(sample: f64, bits_per_sample: u32) -> Result<i32, io::Error> {
    if !sample.is_finite() {
        return Err(invalid_data("FLAC cannot encode non-finite audio samples"));
    }
    let scale = (1_u64 << (bits_per_sample - 1)) as f64;
    let minimum = -(scale as i64);
    let maximum = scale as i64 - 1;
    Ok((sample.clamp(-1.0, 1.0) * scale)
        .round()
        .clamp(minimum as f64, maximum as f64) as i32)
}

fn write_flac(path: &Path, audio: &Audio) -> Result<(), Box<dyn Error>> {
    use flac_codec::encode::{FlacChannelWriter, Options};

    let channel_count = audio.channel_count();
    if channel_count == 0 || audio.sample_rate == 0 {
        return Err(invalid_data("audio has invalid format").into());
    }
    let (bits_per_sample, first_plane) = flac_plane(
        audio
            .plane(0)
            .ok_or_else(|| invalid_data("audio has no channels"))?,
    )?;
    let mut planes = vec![first_plane];
    for channel in 1..channel_count {
        let (plane_bits, plane) = flac_plane(
            audio
                .plane(channel)
                .ok_or_else(|| invalid_data("audio is missing a channel"))?,
        )?;
        if plane_bits != bits_per_sample {
            return Err(invalid_data("audio channels have different sample formats").into());
        }
        if plane.len() != planes[0].len() {
            return Err(invalid_data("audio planes have different lengths").into());
        }
        planes.push(plane);
    }

    let mut encoder = FlacChannelWriter::create(
        path,
        Options::default(),
        audio.sample_rate,
        bits_per_sample,
        u8::try_from(channel_count).map_err(|_| invalid_data("audio has too many channels"))?,
        Some(
            u64::try_from(planes[0].len())
                .map_err(|_| invalid_data("audio is too long to encode as FLAC"))?,
        ),
    )?;
    encoder.write(&planes)?;
    encoder.finalize()?;
    Ok(())
}

pub fn write_audio_file(path: &Path, audio: &Audio) -> Result<(), Box<dyn Error>> {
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

#[cfg(feature = "ffmpeg")]
fn ffmpeg_planes<T: Copy + FfmpegSample>(
    frame: &ffmpeg::frame::Audio,
) -> Result<Vec<Vec<T>>, io::Error> {
    let channels = usize::from(frame.channels());
    let frames = frame.samples();
    if channels == 0 {
        return Err(invalid_data("FFmpeg decoded audio with no channels"));
    }

    if frame.is_planar() {
        if frame.planes() < channels {
            return Err(invalid_data("FFmpeg decoded audio is missing a channel"));
        }

        (0..channels)
            .map(|channel| {
                let plane = frame.plane::<T>(channel);
                if plane.len() < frames {
                    return Err(invalid_data("FFmpeg decoded audio plane is too short"));
                }
                Ok(plane[..frames].to_vec())
            })
            .collect()
    } else {
        let sample_count = frames
            .checked_mul(channels)
            .ok_or_else(|| invalid_data("FFmpeg decoded audio is too large"))?;
        let packed = frame.plane::<T>(0);
        if packed.len() < sample_count {
            return Err(invalid_data("FFmpeg decoded audio packet is too short"));
        }

        Ok((0..channels)
            .map(|channel| {
                (0..frames)
                    .map(|frame_index| packed[frame_index * channels + channel])
                    .collect()
            })
            .collect())
    }
}

#[cfg(feature = "ffmpeg")]
fn append_ffmpeg_frame(
    buffer: &mut Option<GenericAudioBuffer>,
    frame: &ffmpeg::frame::Audio,
) -> Result<u32, Box<dyn Error>> {
    let sample_rate = frame.rate();
    if sample_rate == 0 {
        return Err(invalid_data("FFmpeg decoded audio without a sample rate").into());
    }

    macro_rules! append_samples {
        ($sample_type:ty, $variant:ident) => {{
            let planes = ffmpeg_planes::<$sample_type>(frame)?;
            let decoded = audio_buffer_from_planes(planes, sample_rate)?;
            append_decoded_buffer(
                buffer,
                GenericAudioBufferRef::$variant(&decoded),
                sample_rate,
            )?;
            Ok(sample_rate)
        }};
    }

    match frame.format() {
        ffmpeg::format::Sample::U8(_) => append_samples!(u8, U8),
        ffmpeg::format::Sample::I16(_) => append_samples!(i16, S16),
        ffmpeg::format::Sample::I32(_) => append_samples!(i32, S32),
        ffmpeg::format::Sample::F32(_) => append_samples!(f32, F32),
        ffmpeg::format::Sample::F64(_) => append_samples!(f64, F64),
        format => {
            Err(io::Error::other(format!("unsupported FFmpeg sample format: {format:?}")).into())
        }
    }
}

#[cfg(feature = "ffmpeg")]
fn receive_ffmpeg_frames(
    decoder: &mut ffmpeg::decoder::Audio,
    buffer: &mut Option<GenericAudioBuffer>,
    sample_rate: &mut Option<u32>,
) -> Result<(), Box<dyn Error>> {
    loop {
        let mut frame = ffmpeg::frame::Audio::empty();
        match decoder.receive_frame(&mut frame) {
            Ok(()) => {
                let rate = append_ffmpeg_frame(buffer, &frame)?;
                if sample_rate.is_some_and(|sample_rate| sample_rate != rate) {
                    return Err(
                        invalid_data("FFmpeg audio sample rate changed while decoding").into(),
                    );
                }
                *sample_rate = Some(rate);
            }
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
            Err(ffmpeg::Error::Eof) => break,
            Err(error) => return Err(error.into()),
        }
    }

    Ok(())
}

#[cfg(feature = "ffmpeg")]
fn read_audio_file_using_ffmpeg(path: &Path) -> Result<Audio, Box<dyn Error>> {
    ffmpeg::init()?;
    let path = path
        .to_str()
        .ok_or_else(|| invalid_data("FFmpeg requires a UTF-8 audio file path"))?;
    let mut input = ffmpeg::format::input(path)?;
    let (stream_index, decoder_context) = {
        let stream = input
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .ok_or(ffmpeg::Error::StreamNotFound)?;
        (
            stream.index(),
            ffmpeg::codec::context::Context::from_parameters(stream.parameters())?,
        )
    };
    let mut decoder = decoder_context.decoder().audio()?;
    let mut buffer = None;
    let mut sample_rate = None;

    for (stream, packet) in input.packets() {
        if stream.index() != stream_index {
            continue;
        }

        decoder.send_packet(&packet)?;
        receive_ffmpeg_frames(&mut decoder, &mut buffer, &mut sample_rate)?;
    }

    decoder.send_eof()?;
    receive_ffmpeg_frames(&mut decoder, &mut buffer, &mut sample_rate)?;

    Ok(Audio {
        buffer: buffer.ok_or_else(|| invalid_data("FFmpeg decoded no audio frames"))?,
        sample_rate: sample_rate.ok_or_else(|| invalid_data("FFmpeg decoded no audio frames"))?,
    })
}

#[cfg(feature = "ffmpeg")]
#[derive(Debug)]
struct AudioReadError {
    symphonia: Box<dyn Error>,
    ffmpeg: Box<dyn Error>,
}

#[cfg(feature = "ffmpeg")]
impl fmt::Display for AudioReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Symphonia failed to read audio: {}; FFmpeg fallback failed: {}",
            self.symphonia, self.ffmpeg
        )
    }
}

#[cfg(feature = "ffmpeg")]
impl Error for AudioReadError {}

pub fn read_audio_file_using_symphonia(path: &Path) -> Result<Audio, Box<dyn Error>> {
    let src = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(src), Default::default());

    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|ext| ext.to_str()) {
        hint.with_extension(extension);
    }

    let mut format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| invalid_data("no audio track"))?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .ok_or_else(|| invalid_data("audio track has no codec parameters"))?;
    let audio_params = codec_params
        .audio()
        .ok_or_else(|| invalid_data("audio track has no audio parameters"))?;
    let sample_rate = audio_params
        .sample_rate
        .ok_or_else(|| invalid_data("audio track has no sample rate"))?;

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())?;
    let mut buffer = None;

    while let Some(packet) = format.next_packet()? {
        while !format.metadata().is_latest() {
            format.metadata().pop();
        }

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(symphonia::core::errors::Error::DecodeError(_))
            | Err(symphonia::core::errors::Error::IoError(_)) => continue,
            Err(symphonia::core::errors::Error::ResetRequired) => {
                decoder.reset();
                match decoder.decode(&packet) {
                    Ok(decoded) => decoded,
                    Err(symphonia::core::errors::Error::DecodeError(_))
                    | Err(symphonia::core::errors::Error::IoError(_)) => continue,
                    Err(error) => return Err(error.into()),
                }
            }
            Err(error) => return Err(error.into()),
        };
        append_decoded_buffer(&mut buffer, decoded, sample_rate)?;
    }

    Ok(Audio {
        buffer: buffer.ok_or_else(|| invalid_data("no audio frames were decoded"))?,
        sample_rate,
    })
}

pub fn read_audio_file(path: &Path) -> Result<Audio, Box<dyn Error>> {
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
