use ffmpeg::frame::audio::Sample as FfmpegSample;
use ffmpeg_next as ffmpeg;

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
