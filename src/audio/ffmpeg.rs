use std::error::Error;
#[cfg(feature = "ffmpeg")]
use std::path::Path;

use ffmpeg::frame::audio::Sample as FfmpegSample;
use ffmpeg_next as ffmpeg;
use ffmpeg_next::format::Sample;
use ffmpeg_next::media::Type::Audio;
use symphonia::core::audio::Audio as _;
use symphonia::core::audio::sample::{Sample as SymphoniaSample, SampleFormat};
use symphonia::core::audio::{
    AudioBuffer, AudioMut, AudioSpec, Channels, GenericAudioBuffer, GenericAudioSlice,
    conv::FromSample,
};

use crate::audio::{Decoder, Encoder};

thread_local! {
    static FFMPEG_INITIALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub struct Ffmpeg;

fn receive_decoded_frames(
    decoder: &mut ffmpeg::decoder::Audio,
    buffer: &mut GenericAudioBuffer,
) -> Result<(), Box<dyn Error>> {
    fn copy_frame<T>(
        audio_buffer: &mut AudioBuffer<T>,
        frame: &ffmpeg::frame::Audio,
    ) -> Result<(), Box<dyn Error>>
    where
        T: SymphoniaSample + FromSample<T> + FfmpegSample,
    {
        if audio_buffer.num_planes() != usize::from(frame.channels()) {
            return Err("decoded audio channel count changed".into());
        }

        let start = audio_buffer.frames();
        let end = start
            .checked_add(frame.samples())
            .ok_or("decoded audio is too large")?;
        audio_buffer.grow_capacity(end);
        audio_buffer.resize_uninit(end);

        let mut destination = audio_buffer.slice_mut(start..end);
        if frame.is_packed() {
            destination.copy_from_slice_interleaved(&frame.plane::<T>(0));
        } else {
            for idx in 0..frame.planes() {
                destination
                    .plane_mut(idx)
                    .unwrap()
                    .copy_from_slice(frame.plane::<T>(idx));
            }
        }

        Ok(())
    }

    let mut frame = ffmpeg::frame::Audio::empty();
    loop {
        match decoder.receive_frame(&mut frame) {
            Ok(()) => {
                let sample_format = frame.format();

                match (&mut *buffer, sample_format) {
                    (GenericAudioBuffer::U8(audio_buffer), Sample::U8(_)) => {
                        copy_frame(audio_buffer, &frame)?
                    }
                    (GenericAudioBuffer::S16(audio_buffer), Sample::I16(_)) => {
                        copy_frame(audio_buffer, &frame)?
                    }
                    (GenericAudioBuffer::S32(audio_buffer), Sample::I32(_)) => {
                        copy_frame(audio_buffer, &frame)?
                    }
                    (GenericAudioBuffer::F32(audio_buffer), Sample::F32(_)) => {
                        copy_frame(audio_buffer, &frame)?
                    }
                    (GenericAudioBuffer::F64(audio_buffer), Sample::F64(_)) => {
                        copy_frame(audio_buffer, &frame)?
                    }
                    _ => return Err("unsupported decoded audio sample format".into()),
                }
            }
            Err(ffmpeg::Error::Other {
                errno: ffmpeg::error::EAGAIN,
            })
            | Err(ffmpeg::Error::Eof) => return Ok(()),
            Err(error) => return Err(error.into()),
        }
    }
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

impl Decoder for Ffmpeg {
    fn is_supported(_path: &Path) -> bool {
        true
    }

    fn read(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>> {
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

        let sample_format = get_sample_format(decoder.format())?;

        let mut buffer = GenericAudioBuffer::new(sample_format, spec, decoder.frames());

        for (packet_stream, packet) in ictx.packets() {
            if packet_stream.index() != input_idx {
                continue;
            }
            decoder.send_packet(&packet)?;
            receive_decoded_frames(&mut decoder, &mut buffer)?;
        }

        decoder.send_eof()?;
        receive_decoded_frames(&mut decoder, &mut buffer)?;

        Ok(buffer)
    }
}

fn get_sample_format(sample: ffmpeg::format::Sample) -> Result<SampleFormat, Box<dyn Error>> {
    match sample {
        ffmpeg::format::Sample::None => Err("No sample type".into()),
        ffmpeg::format::Sample::U8(_) => Ok(SampleFormat::U8),
        ffmpeg::format::Sample::I16(_) => Ok(SampleFormat::S16),
        ffmpeg::format::Sample::I32(_) => Ok(SampleFormat::S32),
        ffmpeg::format::Sample::I64(_) => Err("I64 sample type not supported".into()),
        ffmpeg::format::Sample::F32(_) => Ok(SampleFormat::F32),
        ffmpeg::format::Sample::F64(_) => Ok(SampleFormat::F64),
    }
}

fn encoder_sample_format(codec: ffmpeg::Codec, buffer: &GenericAudioBuffer) -> Option<Sample> {
    codec.audio().ok()?.formats()?.find(|format| match buffer {
        GenericAudioBuffer::U8(_) => matches!(format, Sample::U8(_)),
        GenericAudioBuffer::S16(_) => matches!(format, Sample::I16(_)),
        GenericAudioBuffer::S32(_) => matches!(format, Sample::I32(_)),
        GenericAudioBuffer::F32(_) => matches!(format, Sample::F32(_)),
        GenericAudioBuffer::F64(_) => matches!(format, Sample::F64(_)),
        _ => false,
    })
}

fn container_supports_codec(output_format: &ffmpeg::format::Output, codec: ffmpeg::Codec) -> bool {
    unsafe {
        ffmpeg::ffi::avformat_query_codec(
            output_format.as_ptr(),
            codec.id().into(),
            ffmpeg::ffi::FF_COMPLIANCE_NORMAL,
        ) > 0
    }
}

fn codec_is_lossless(codec: ffmpeg::Codec) -> bool {
    let descriptor = unsafe { ffmpeg::ffi::avcodec_descriptor_get(codec.id().into()) };
    !descriptor.is_null()
        && unsafe { (*descriptor).props & ffmpeg::ffi::AV_CODEC_PROP_LOSSLESS != 0 }
}

fn codec_is_experimental(codec: ffmpeg::Codec) -> bool {
    codec
        .capabilities()
        .contains(ffmpeg::codec::capabilities::Capabilities::EXPERIMENTAL)
}

fn find_encoder(
    output_format: &ffmpeg::format::Output,
    default_codec_id: ffmpeg::codec::Id,
    buffer: &GenericAudioBuffer,
) -> Result<(ffmpeg::Codec, Sample), Box<dyn Error>> {
    if let Some(codec) = ffmpeg::encoder::find(default_codec_id)
        && container_supports_codec(output_format, codec)
        && let Some(sample_format) = encoder_sample_format(codec, buffer)
    {
        return Ok((codec, sample_format));
    }

    let mut opaque = std::ptr::null_mut();
    let mut first_compatible = None;
    let mut first_lossless = None;
    let mut first_pcm = None;
    let mut first_experimental = None;
    loop {
        let codec_ptr = unsafe { ffmpeg::ffi::av_codec_iterate(&mut opaque) };
        if codec_ptr.is_null() {
            break;
        }

        let codec = unsafe { ffmpeg::Codec::wrap(codec_ptr) };
        if !codec.is_encoder()
            || !codec.is_audio()
            || !container_supports_codec(output_format, codec)
        {
            continue;
        }
        if let Some(sample_format) = encoder_sample_format(codec, buffer) {
            let candidate = (codec, sample_format);
            if codec_is_experimental(codec) {
                first_experimental.get_or_insert(candidate);
            } else {
                first_compatible.get_or_insert(candidate);
                if codec_is_lossless(codec) {
                    first_lossless.get_or_insert(candidate);
                }
                if codec.name().starts_with("pcm_") {
                    first_pcm.get_or_insert(candidate);
                }
            }
        }
    }

    first_pcm
        .or(first_lossless)
        .or(first_compatible)
        .or(first_experimental)
        .ok_or_else(|| "No compatible audio encoder for the output format and sample type".into())
}

fn write_encoded_packets(
    encoder: &mut ffmpeg::encoder::Audio,
    output: &mut ffmpeg::format::context::Output,
    stream_index: usize,
    output_time_base: ffmpeg::Rational,
    encoder_time_base: ffmpeg::Rational,
) -> Result<(), ffmpeg::Error> {
    loop {
        let mut packet = ffmpeg::Packet::empty();
        match encoder.receive_packet(&mut packet) {
            Ok(()) => {
                packet.set_stream(stream_index);
                packet.rescale_ts(encoder_time_base, output_time_base);
                packet.write_interleaved(output)?;
            }
            Err(ffmpeg::Error::Other {
                errno: ffmpeg::error::EAGAIN,
            })
            | Err(ffmpeg::Error::Eof) => return Ok(()),
            Err(error) => return Err(error),
        }
    }
}

impl Encoder for Ffmpeg {
    fn supported_sample_format() -> &'static [SampleFormat] {
        &[
            SampleFormat::U8,
            SampleFormat::S16,
            SampleFormat::S32,
            SampleFormat::F32,
            SampleFormat::F64,
        ]
    }

    fn write(path: &Path, buffer: &GenericAudioBuffer) -> Result<(), Box<dyn std::error::Error>> {
        ensure_init()?;

        let mut octx = ffmpeg::format::output(&path)?;

        let output_format = octx.format();
        let default_codec_id = output_format.codec(path, Audio);
        let (codec, encoder_format) = find_encoder(&output_format, default_codec_id, buffer)?;

        let global = octx
            .format()
            .flags()
            .contains(ffmpeg::format::flag::Flags::GLOBAL_HEADER);

        let mut output = octx.add_stream(codec)?;

        let context = ffmpeg::codec::context::Context::from_parameters(output.parameters())?;

        let mut encoder = context.encoder().audio()?;

        if global {
            encoder.set_flags(ffmpeg::codec::flag::Flags::GLOBAL_HEADER);
        }
        if codec_is_experimental(codec) {
            encoder.compliance(ffmpeg::codec::Compliance::Experimental);
        }

        encoder.set_rate(buffer.spec().rate() as i32);
        encoder.set_channel_layout(ffmpeg::channel_layout::ChannelLayout::default(
            buffer.spec().channels().count() as i32,
        ));
        encoder.set_format(encoder_format);
        let encoder_time_base: ffmpeg::Rational = (1, buffer.spec().rate() as i32).into();
        encoder.set_time_base(encoder_time_base);
        output.set_time_base(encoder_time_base);
        let stream_index = output.index();

        let mut encoder = encoder.open_as(codec)?;
        output.set_parameters(&encoder);

        octx.write_header()?;

        let output_time_base = octx
            .stream(stream_index)
            .ok_or("output audio stream disappeared")?
            .time_base();
        let frame_size = match encoder.frame_size() {
            0 => 4096,
            frame_size => frame_size as usize,
        };
        let samples = buffer.frames();
        let mut frame_start = 0;
        while frame_start < samples {
            let frame_end = (frame_start + frame_size).min(samples);
            let frame_samples = frame_end - frame_start;
            let mut frame = ffmpeg::frame::Audio::new(
                encoder.format(),
                frame_samples,
                encoder.channel_layout(),
            );
            frame.set_rate(encoder.rate());
            frame.set_pts(Some(frame_start as i64));
            let audio_slice = buffer.slice(frame_start..frame_end);
            match audio_slice {
                GenericAudioSlice::U8(audio_slice) => {
                    if frame.is_packed() {
                        audio_slice.copy_to_slice_interleaved(frame.plane_mut::<u8>(0));
                    } else {
                        for plane in 0..frame.channels() {
                            frame
                                .plane_mut::<u8>(plane as usize)
                                .copy_from_slice(audio_slice.plane(plane as usize).unwrap());
                        }
                    }
                }
                GenericAudioSlice::S16(audio_slice) => {
                    if frame.is_packed() {
                        audio_slice.copy_to_slice_interleaved(frame.plane_mut::<i16>(0));
                    } else {
                        for plane in 0..frame.channels() {
                            frame
                                .plane_mut::<i16>(plane as usize)
                                .copy_from_slice(audio_slice.plane(plane as usize).unwrap());
                        }
                    }
                }
                GenericAudioSlice::S32(audio_slice) => {
                    if frame.is_packed() {
                        audio_slice.copy_to_slice_interleaved(frame.plane_mut::<i32>(0));
                    } else {
                        for plane in 0..frame.channels() {
                            frame
                                .plane_mut::<i32>(plane as usize)
                                .copy_from_slice(audio_slice.plane(plane as usize).unwrap());
                        }
                    }
                }
                GenericAudioSlice::F32(audio_slice) => {
                    if frame.is_packed() {
                        audio_slice.copy_to_slice_interleaved(frame.plane_mut::<f32>(0));
                    } else {
                        for plane in 0..frame.channels() {
                            frame
                                .plane_mut::<f32>(plane as usize)
                                .copy_from_slice(audio_slice.plane(plane as usize).unwrap());
                        }
                    }
                }
                GenericAudioSlice::F64(audio_slice) => {
                    if frame.is_packed() {
                        audio_slice.copy_to_slice_interleaved(frame.plane_mut::<f64>(0));
                    } else {
                        for plane in 0..frame.channels() {
                            frame
                                .plane_mut::<f64>(plane as usize)
                                .copy_from_slice(audio_slice.plane(plane as usize).unwrap());
                        }
                    }
                }
                _ => return Err("unsupported audio slice format".into()),
            }
            encoder.send_frame(&frame)?;
            write_encoded_packets(
                &mut encoder,
                &mut octx,
                stream_index,
                output_time_base,
                encoder_time_base,
            )?;
            frame_start = frame_end;
        }

        encoder.send_eof()?;
        write_encoded_packets(
            &mut encoder,
            &mut octx,
            stream_index,
            output_time_base,
            encoder_time_base,
        )?;

        octx.write_trailer()?;

        Ok(())
    }
}

#[test]
fn test_stereo_sine_s16_wav() {
    let path = Path::new("music/stereo-sine-s16.wav");
    let audio = crate::audio::Wav::read(path).unwrap();
    assert!(matches!(audio, GenericAudioBuffer::S16(_)));
    assert_eq!(audio.spec().channels().count(), 2);
    assert_eq!(audio.spec().rate(), 44100);
    assert_eq!(audio.frames(), 30 * 44_100);
    let directory = tempfile::tempdir().unwrap();
    let round_trip_path = directory.path().join("round-trip.wav");
    Ffmpeg::write(&round_trip_path, &audio).unwrap();
    let wav_reader = Ffmpeg::read(&round_trip_path).unwrap();
    assert_eq!(wav_reader.spec().channels().count(), 2);
    assert_eq!(wav_reader.spec().rate(), 44100);
    assert_eq!(wav_reader.frames(), 30 * 44_100);
}

#[test]
fn test_supported_sample_formats_encode_wav() {
    let directory = tempfile::tempdir().unwrap();
    for sample_format in Ffmpeg::supported_sample_format() {
        let output = directory
            .path()
            .join(format!("output-{sample_format:?}.wav"));
        let audio = super::test_buffer_f64();
        let audio = super::export_buffer(&audio, *sample_format);
        Ffmpeg::write(&output, &audio).unwrap();
        let decoded = Ffmpeg::read(&output).unwrap();
        assert_eq!(decoded.spec().channels().count(), 2);
        assert_eq!(decoded.spec().rate(), 44100);
        assert_eq!(decoded.frames(), 3);
    }
}
