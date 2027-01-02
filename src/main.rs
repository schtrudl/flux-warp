use std::error::Error;
use std::path::PathBuf;

use clap::Parser;

use crate::audio::{read_audio_file, write_audio_file};
use crate::markers::read_marker_file;
use crate::methods::{Method, apply_method};

mod audio;
mod mapper;
mod markers;
mod methods;
mod sonogram;

/// Time warping/stretching of audio based on (possibly fluctuating) time markers
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Create a sonogram of an audio file, optionally plotting a marker file.
    Analyze(AnalyzeArgs),
    /// Time-warp audio from input markers to target markers.
    Warp(WarpArgs),
}

#[derive(clap::Args, Debug)]
struct AnalyzeArgs {
    /// Path to the input audio file
    audio: PathBuf,

    /// Optional marker file to plot (*.txt, *.vtt, or *.srt).
    #[arg(short, long)]
    markers: Option<PathBuf>,

    /// PNG path (default: <audio name>_sonogram.png).
    #[arg(short, long)]
    output: Option<PathBuf>,
}

/// Time warping/stretching of audio based on (possibly fluctuating) time markers
#[derive(clap::Args, Debug)]
struct WarpArgs {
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

    /// Strategy to align the start of the audio
    #[arg(value_enum, default_value_t)]
    start_align: mapper::StartAlign,

    /// Method to use for processing the audio
    #[clap(subcommand)]
    method: Method,
}

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();
    let cli = Args::parse();
    match cli.command {
        Command::Warp(warp_args) => main_pipeline(warp_args)?,
        Command::Analyze(analyze_args) => analyze_pipeline(analyze_args)?,
    }
    Ok(())
}

fn analyze_pipeline(args: AnalyzeArgs) -> Result<(), Box<dyn Error>> {
    let markers = args
        .markers
        .as_ref()
        .map(|path| read_marker_file(path))
        .transpose()?
        .unwrap_or_default();
    let audio = read_audio_file(&args.audio)?;
    let output = args
        .output
        .unwrap_or_else(|| sonogram::output_path(&args.audio));
    if !output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
    {
        return Err("sonogram output path must have a .png extension".into());
    }
    sonogram::save(&audio, &markers, &args.audio, &output)?;
    println!("Saved sonogram to {}", output.display());
    Ok(())
}

fn main_pipeline(mut cli: WarpArgs) -> Result<(), Box<dyn Error>> {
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
    let processed_audio = apply_method(&cli.method, mapper, input_audio);

    write_audio_file(cli_target_audio, &processed_audio)?;
    let sonogram_path = sonogram::output_path(cli_target_audio);
    sonogram::save(
        &processed_audio,
        &target_time_markers,
        cli_target_audio,
        &sonogram_path,
    )?;
    println!("Saved sonogram to {}", sonogram_path.display());
    Ok(())
}

#[test]
fn test_identity_pipeline() {
    let directory = tempfile::tempdir().unwrap();
    let input_audio = directory.path().join("stereo-sine-s16.flac");
    let output_audio = directory.path().join("stereo-sine-s16.warped.flac");
    std::fs::copy("music/stereo-sine-s16.flac", &input_audio).unwrap();
    let cli = WarpArgs {
        input_audio: input_audio.clone(),
        input_time_markers: PathBuf::from("src/markers/ex_markers.txt"),
        target_time_markers: PathBuf::from("src/markers/ex_markers.txt"),
        target_audio: None,
        method: Method::Identity,
        start_align: mapper::StartAlign::None,
    };
    let result = main_pipeline(cli);
    assert!(result.is_ok());
    let sonogram_path = sonogram::output_path(&output_audio);
    assert_eq!(
        &std::fs::read(sonogram_path).unwrap()[..8],
        b"\x89PNG\r\n\x1a\n"
    );
    let inn = read_audio_file(&input_audio).unwrap();
    let out = read_audio_file(&output_audio).unwrap();

    audio::assert_generic_buffer_approx_eq(&inn, &out);
}
