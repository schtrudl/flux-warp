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
