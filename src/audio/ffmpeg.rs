use std::error::Error;
#[cfg(feature = "ffmpeg")]
use std::path::Path;

use ffmpeg::frame::audio::Sample as FfmpegSample;
use ffmpeg_next as ffmpeg;
use symphonia::core::audio::sample::SampleFormat;
use symphonia::core::audio::{AudioMut, AudioSpec, Channels, GenericAudioBuffer};

/*/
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
}*/

thread_local! {
    static FFMPEG_INITIALIZED: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

fn ensure_init() -> Result<(), Box<dyn Error>> {
    FFMPEG_INITIALIZED.with(|initialized| {
        if !initialized.get() {
            ffmpeg::init()?;
            initialized.set(true);
        }
        Ok(())
    })
}

fn read_ffmpeg(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>> {
    ensure_init()?;
    let mut ictx = ffmpeg::format::input(&path)?;
    let input = ictx
        .streams()
        .best(ffmpeg::media::Type::Audio)
        .ok_or(ffmpeg::Error::StreamNotFound)?;
    let input_idx = input.index();
    let mut decoder = ffmpeg::codec::context::Context::from_parameters(input.parameters())?
        .decoder()
        .audio()?;
    decoder.set_parameters(input.parameters())?;
    let spec = AudioSpec::new(
        decoder.rate(),
        // TODO: better map
        Channels::Discrete(decoder.channels()),
    );

    let sample_format = match decoder.format() {
        ffmpeg_next::format::Sample::None => return Err("No sample type".into()),
        ffmpeg_next::format::Sample::U8(_) => SampleFormat::U8,
        ffmpeg_next::format::Sample::I16(_) => SampleFormat::S16,
        ffmpeg_next::format::Sample::I32(_) => SampleFormat::S32,
        ffmpeg_next::format::Sample::I64(_) => return Err("I64 sample type not supported".into()),
        ffmpeg_next::format::Sample::F32(_) => SampleFormat::F32,
        ffmpeg_next::format::Sample::F64(_) => SampleFormat::F64,
    };

    let mut buffer = GenericAudioBuffer::new(sample_format, spec, decoder.frames());
    buffer.resize_uninit(decoder.frames());

    for (packet_stream, packet) in ictx.packets() {
        if packet_stream.index() != input_idx {
            continue;
        }
        decoder.send_packet(&packet)?;
        let mut frame = ffmpeg::frame::Audio::empty();
        while decoder.receive_frame(&mut frame).is_ok() {
            let planes = frame.planes();
            match &mut buffer {
                GenericAudioBuffer::U8(audio_buffer) => {
                    if frame.is_packed() {
                        audio_buffer.copy_from_slice_interleaved(&frame.plane::<u8>(0));
                    } else {
                        let v = (0..planes)
                            .map(|x| frame.plane::<u8>(x))
                            .collect::<Vec<_>>();
                        audio_buffer.copy_from_slice_planar(&v);
                    }
                }
                GenericAudioBuffer::S16(audio_buffer) => {
                    if frame.is_packed() {
                        audio_buffer.copy_from_slice_interleaved(&frame.plane::<i16>(0));
                    } else {
                        let v = (0..planes)
                            .map(|x| frame.plane::<i16>(x))
                            .collect::<Vec<_>>();
                        audio_buffer.copy_from_slice_planar(&v);
                    }
                }
                GenericAudioBuffer::S32(audio_buffer) => {
                    if frame.is_packed() {
                        audio_buffer.copy_from_slice_interleaved(&frame.plane::<i32>(0));
                    } else {
                        let v = (0..planes)
                            .map(|x| frame.plane::<i32>(x))
                            .collect::<Vec<_>>();
                        audio_buffer.copy_from_slice_planar(&v);
                    }
                }
                GenericAudioBuffer::F32(audio_buffer) => {
                    if frame.is_packed() {
                        audio_buffer.copy_from_slice_interleaved(&frame.plane::<f32>(0));
                    } else {
                        let v = (0..planes)
                            .map(|x| frame.plane::<f32>(x))
                            .collect::<Vec<_>>();
                        audio_buffer.copy_from_slice_planar(&v);
                    }
                }
                GenericAudioBuffer::F64(audio_buffer) => {
                    if frame.is_packed() {
                        audio_buffer.copy_from_slice_interleaved(&frame.plane::<f64>(0));
                    } else {
                        let v = (0..planes)
                            .map(|x| frame.plane::<f64>(x))
                            .collect::<Vec<_>>();
                        audio_buffer.copy_from_slice_planar(&v);
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    Ok(buffer)
}

//fn write_ffmpeg(path: &, buffer: &GenericAudioBuffer) -> Result<(), Box<dyn std::error::Error>> {
