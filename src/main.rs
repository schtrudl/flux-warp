use std::error::Error;
use std::path::PathBuf;

use clap::Parser;

use crate::audio::{
    apply_start_start_aligned, pack_export_buffer, processing_buffer, read_audio_file,
    sample_format, write_audio_file,
};
use crate::markers::read_marker_file;
use crate::methods::Method as _;

mod audio;
mod mapper;
mod markers;
mod methods;

/// Simple program to greet a person
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    /// Path to the time marker file of the audio,
    /// typically in Audacity label format (*.txt)
    /// but also supports .vtt and .srt (not recommended because of limited precision)
    input_time_markers: PathBuf,

    /// Path to the input audio file
    input_audio: PathBuf,

    /// Path to the target time marker file of the audio,
    /// typically in Audacity label format (*.txt)
    /// but also supports .vtt and .srt (not recommended because of limited precision)
    target_time_markers: PathBuf,

    /// Path to the target audio file to be generated
    /// if not provided, the program may generate a default output path based on the input files
    target_audio: Option<PathBuf>,

    /// Method to use for processing the audio
    #[clap(subcommand)]
    method: Method,

    /// Strategy to align the start of the audio
    #[arg(default_value_t)]
    start_align: mapper::StartAlign,
}

#[derive(clap::Subcommand, Debug)]
enum Method {
    Identity,
    #[cfg(feature = "rubberband")]
    RubberBand,
}

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();
    let cli = Args::parse();
    main_pipeline(cli)?;
    Ok(())
}

fn main_pipeline(mut cli: Args) -> Result<(), Box<dyn Error>> {
    if cli.target_audio.is_none() {
        // make .warp.extended filename for the target audio if not provided
        let mut out = cli.input_audio.file_stem().unwrap().to_owned();
        out.push(".warped.");
        out.push(cli.input_audio.extension().unwrap());
        cli.target_audio = Some(cli.input_audio.with_file_name(out));
    }
    log::trace!("CLI arguments: {cli:?}");
    let cli_target_audio = cli
        .target_audio
        .as_ref()
        .expect("Target audio file should be set by this point");
    assert_eq!(cli.input_audio.extension(), cli_target_audio.extension());
    let input_time_markers = read_marker_file(&cli.input_time_markers)?;
    let target_time_markers = read_marker_file(&cli.target_time_markers)?;
    let mapper = mapper::Mapper::from_time_markers(
        &input_time_markers,
        &target_time_markers,
        cli.start_align,
    )?;
    let input_audio = read_audio_file(&cli.input_audio)?;
    let processed_audio = match cli.method {
        Method::Identity => pack_export_buffer(
            &methods::IdentityMethod::process(
                &(),
                &input_time_markers,
                input_audio.spec().clone(),
                &apply_start_start_aligned(
                    mapper.start_aligned(),
                    input_audio.spec(),
                    processing_buffer(&input_audio),
                ),
                &target_time_markers,
            ),
            input_audio.spec().clone(),
            sample_format(&input_audio),
        ),
        #[cfg(feature = "rubberband")]
        Method::RubberBand => methods::RubberBand::process(
            &(),
            &input_time_markers,
            input_audio.spec().clone(),
            processing_buffer(&input_audio),
            &target_time_markers,
        ),
    };

    write_audio_file(cli_target_audio, &processed_audio)?;
    Ok(())
}

#[test]
fn test_identity() {
    let directory = tempfile::tempdir().unwrap();
    let input_audio = directory.path().join("stereo-sine-s16.flac");
    let output_audio = directory.path().join("stereo-sine-s16.warped.flac");
    std::fs::copy("music/stereo-sine-s16.flac", &input_audio).unwrap();
    let cli = Args {
        input_audio: input_audio.clone(),
        input_time_markers: PathBuf::from("src/markers/ex_markers.txt"),
        target_time_markers: PathBuf::from("src/markers/ex_markers.txt"),
        target_audio: None,
        method: Method::Identity,
        start_align: mapper::StartAlign::None,
    };
    let result = main_pipeline(cli);
    assert!(result.is_ok());
    let inn = read_audio_file(&input_audio).unwrap();
    let out = read_audio_file(&output_audio).unwrap();

    audio::assert_generic_buffer_approx_eq(&inn, &out);
}
