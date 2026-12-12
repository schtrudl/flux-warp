use std::error::Error;
#[cfg(feature = "ffmpeg")]
use std::path::Path;

use ffmpeg::frame::audio::Sample as FfmpegSample;
use ffmpeg_next as ffmpeg;
use ffmpeg_next::media::Type::Audio;
use symphonia::core::audio::sample::SampleFormat;
use symphonia::core::audio::{AudioMut, AudioSpec, Channels, GenericAudioBuffer};

use crate::audio::{Decoder, Encoder};

thread_local! {
    static FFMPEG_INITIALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub struct Ffmpeg;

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
    fn is_supported(path: &Path) -> bool {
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

        let sample_format = match decoder.format() {
            ffmpeg_next::format::Sample::None => return Err("No sample type".into()),
            ffmpeg_next::format::Sample::U8(_) => SampleFormat::U8,
            ffmpeg_next::format::Sample::I16(_) => SampleFormat::S16,
            ffmpeg_next::format::Sample::I32(_) => SampleFormat::S32,
            ffmpeg_next::format::Sample::I64(_) => {
                return Err("I64 sample type not supported".into());
            }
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

        let codec = ffmpeg::encoder::find(octx.format().codec(path, Audio))
            .ok_or("Failed to find suitable audio encoder for the specified format")?
            .audio()?;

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

        encoder.set_rate(buffer.spec().rate() as i32);
        encoder.set_channel_layout(ffmpeg::channel_layout::ChannelLayout::default(
            buffer.spec().channels().count() as i32,
        ));
        encoder.set_format(
            codec
                .formats()
                .expect("unknown supported formats")
                .next()
                .unwrap(),
        );

        let encoder = encoder.open_as(codec)?;
        output.set_parameters(&encoder);

        octx.write_header()?;

        octx.write_trailer()?;

        Ok(())
    }
}

#[test]
fn test_stereo_sine_s16_wav() {
    let path = Path::new("music/stereo-sine-s16.wav");
    let audio = Ffmpeg::read(path).unwrap();
    assert!(matches!(audio, GenericAudioBuffer::S16(_)));
    assert_eq!(audio.spec().channels().count(), 2);
    assert_eq!(audio.spec().rate(), 44100);
    assert_eq!(audio.frames(), 30 * 44_100);
    let directory = tempfile::tempdir().unwrap();
    let round_trip_path = directory.path().join("round-trip.wav");
    Ffmpeg::write(&round_trip_path, &audio).unwrap();
    let round_trip_audio = Ffmpeg::read(&round_trip_path).unwrap();
    assert!(matches!(round_trip_audio, GenericAudioBuffer::S16(_)));
    assert_eq!(round_trip_audio.spec().channels().count(), 2);
    assert_eq!(round_trip_audio.spec().rate(), 44100);
    assert_eq!(round_trip_audio.frames(), 30 * 44_100);
}

#[test]
fn test_supported_sample_format_round_trips_wav() {
    let directory = tempfile::tempdir().unwrap();
    for sample_format in Ffmpeg::supported_sample_format() {
        let input = directory
            .path()
            .join(format!("input-{sample_format:?}.wav"));
        let output = directory
            .path()
            .join(format!("output-{sample_format:?}.wav"));
        let audio = super::test_buffer_f64();
        let audio = super::export_buffer(&audio, *sample_format);
        Ffmpeg::write(&input, &audio).unwrap();
        let audio = Ffmpeg::read(&input).unwrap();
        Ffmpeg::write(&output, &audio).unwrap();
        let audio = Ffmpeg::read(&output).unwrap();
        super::assert_generic_buffer(&audio);
    }
}
