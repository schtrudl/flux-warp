use std::error::Error;
use std::path::Path;

use crate::audio::*;

fn read_wav(path: &Path) -> Result<GenericAudioBuffer, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = AudioSpec::new(
        reader.spec().sample_rate,
        Channels::Discrete(reader.spec().channels),
    );
    let n_frames = reader.len() as usize / reader.spec().channels as usize;

    let buffer = match reader.spec().sample_format {
        hound::SampleFormat::Int => match reader.spec().bits_per_sample {
            32 => {
                let interleaved_samples = reader.samples::<i32>().collect::<Result<Vec<_>, _>>()?;
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                GenericAudioBuffer::S32(audio_buffer)
            }
            16 => {
                let interleaved_samples = reader.samples::<i16>().collect::<Result<Vec<_>, _>>()?;
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                GenericAudioBuffer::S16(audio_buffer)
            }
            8 => {
                let interleaved_samples = reader.samples::<i8>().collect::<Result<Vec<_>, _>>()?;
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                GenericAudioBuffer::S8(audio_buffer)
            }
            24 => {
                let interleaved_samples = reader
                    .samples::<i32>()
                    .map(|s| s.map(i24::from))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut audio_buffer = AudioBuffer::new(spec, n_frames);
                audio_buffer.resize_uninit(n_frames);
                audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
                GenericAudioBuffer::S24(audio_buffer)
            }
            _ => return Err(invalid_data("unsupported bits per sample").into()),
        },
        hound::SampleFormat::Float => {
            let interleaved_samples = reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?;
            assert_eq!(reader.spec().bits_per_sample, 32);
            let mut audio_buffer = AudioBuffer::new(spec, n_frames);
            audio_buffer.resize_uninit(n_frames);
            audio_buffer.copy_from_slice_interleaved(&interleaved_samples);
            GenericAudioBuffer::F32(audio_buffer)
        }
    };
    Ok(buffer)
}

fn write_wav(path: &Path, audio: &GenericAudioBuffer) -> Result<(), Box<dyn Error>> {
    let (format, bits) = match audio {
        GenericAudioBuffer::S8(_) => (hound::SampleFormat::Int, 8),
        GenericAudioBuffer::S16(_) => (hound::SampleFormat::Int, 16),
        GenericAudioBuffer::S24(_) => (hound::SampleFormat::Int, 24),
        GenericAudioBuffer::S32(_) => (hound::SampleFormat::Int, 32),
        GenericAudioBuffer::F32(_) => (hound::SampleFormat::Float, 32),
        _ => return Err("unsupported audio buffer type".into()),
    };
    let spec = hound::WavSpec {
        channels: audio.spec().channels().count() as u16,
        sample_rate: audio.spec().rate(),
        bits_per_sample: bits,
        sample_format: format,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    match audio {
        GenericAudioBuffer::S8(audio_buffer) => {
            for sample in audio_buffer.iter_interleaved() {
                writer.write_sample(sample)?;
            }
        }
        GenericAudioBuffer::S16(audio_buffer) => {
            for sample in audio_buffer.iter_interleaved() {
                writer.write_sample(sample)?;
            }
        }
        GenericAudioBuffer::S24(audio_buffer) => {
            for sample in audio_buffer.iter_interleaved() {
                writer.write_sample(sample.inner())?;
            }
        }
        GenericAudioBuffer::S32(audio_buffer) => {
            for sample in audio_buffer.iter_interleaved() {
                writer.write_sample(sample)?;
            }
        }
        GenericAudioBuffer::F32(audio_buffer) => {
            for sample in audio_buffer.iter_interleaved() {
                writer.write_sample(sample)?;
            }
        }
        _ => unreachable!("unsupported audio buffer type"),
    }
    writer.finalize()?;
    Ok(())
}

#[test]
fn test_stereo_sine_s16_wav() {
    let path = Path::new("music/stereo-sine-s16.wav");
    let audio = read_wav(path).unwrap();
    assert!(matches!(audio, GenericAudioBuffer::S16(_)));
    assert_eq!(audio.spec().channels().count(), 2);
    assert_eq!(audio.spec().rate(), 44100);
    assert_eq!(audio.frames(), 30 * 44_100);
    let directory = tempfile::tempdir().unwrap();
    let round_trip_path = directory.path().join("round-trip.wav");
    write_wav(&round_trip_path, &audio).unwrap();
    let round_trip_audio = read_wav(&round_trip_path).unwrap();
    assert!(matches!(round_trip_audio, GenericAudioBuffer::S16(_)));
    assert_eq!(round_trip_audio.spec().channels().count(), 2);
    assert_eq!(round_trip_audio.spec().rate(), 44100);
    assert_eq!(round_trip_audio.frames(), 30 * 44_100);
}

#[test]
fn wav_samples_preserve_bit_depth_and_channels() {
    let directory = tempfile::tempdir().unwrap();
    for bits in [8, 16, 24, 32] {
        let input = directory.path().join(format!("input-{bits}.wav"));
        let output = directory.path().join(format!("output-{bits}.wav"));
        let audio = test_buffer_f64();
        let audio = export_buffer(
            &audio,
            match bits {
                8 => SampleFormat::S8,
                16 => SampleFormat::S16,
                24 => SampleFormat::S24,
                32 => SampleFormat::S32,
                _ => panic!("unsupported bit depth"),
            },
        );
        write_wav(&input, &audio).unwrap();
        let audio = read_wav(&input).unwrap();
        write_wav(&output, &audio).unwrap();
        let audio = read_wav(&output).unwrap();
        assert_generic_buffer(&audio);
    }
}
