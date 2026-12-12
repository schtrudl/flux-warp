mod audio;
mod markers;

use std::path::PathBuf;

use clap::Parser;

use crate::audio::{
    export_buffer, processing_buffer, read_audio_file, sample_format, write_audio_file,
};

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
}

#[derive(clap::Subcommand, Debug)]
enum Method {
    None,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let mut cli = Args::parse();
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
    let input_audio = read_audio_file(&cli.input_audio)?;
    let mut processing_audio = processing_buffer(&input_audio);
    match cli.method {
        Method::None => {
            log::info!("No processing method selected, using raw input audio");
        }
    }
    write_audio_file(
        cli_target_audio,
        &export_buffer(&processing_audio, sample_format(&input_audio)),
    )?;
    Ok(())
}
