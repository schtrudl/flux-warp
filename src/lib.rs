use std::error::Error;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use clap::Parser;

mod audio;
mod mapper;
mod markers;
mod methods;
mod misc;
mod sonogram;

pub use audio::{GenericAudioBuffer, processing_buffer, read_audio_file, write_audio_file};
pub use mapper::StartAlign;
pub use markers::{MarkerType, TimeMarker, read_marker_file};
pub use methods::Method;
pub use sonogram::{output_path as sonogram_output_path, save as save_sonogram};

use crate::methods::apply_method;

/// Time warping/stretching of audio based on (possibly fluctuating) time markers
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
pub struct Args {
    #[command(subcommand)]
    pub command: Command,
}

impl Args {
    pub fn parse() -> Self {
        clap::Parser::parse()
    }

    pub fn mach(&self) -> Result<(), Box<dyn Error>> {
        let _ = env_logger::try_init();
        match &self.command {
            Command::Warp(warp_args) => main_pipeline(warp_args)?,
            Command::Analyze(analyze_args) => analyze_pipeline(analyze_args)?,
        }
        Ok(())
    }
}

#[derive(clap::Subcommand, Debug)]
pub enum Command {
    /// Create a sonogram of an audio file, optionally plotting a marker file.
    Analyze(AnalyzeArgs),
    /// Time-warp audio from input markers to target markers.
    Warp(WarpArgs),
}

#[derive(clap::Args, Debug)]
pub struct AnalyzeArgs {
    /// Path to the input audio file
    pub audio: PathBuf,

    /// Marker file to plot (*.txt, *.vtt, or *.srt). If omitted, tries <audio filename>.txt;
    /// pass an empty value (-m "") to disable automatic marker detection.
    #[arg(short, long, value_parser = clap::builder::OsStringValueParser::new())]
    pub markers: Option<OsString>,

    /// PNG path (default: <audio filename>.png).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

/// Time warping/stretching of audio based on (possibly fluctuating) time markers
#[derive(clap::Args, Debug)]
pub struct WarpArgs {
    /// Path to the input audio file
    pub input_audio: PathBuf,

    /// Path to the target time marker file of the audio,
    /// typically in Audacity label format (*.txt)
    /// but also supports .vtt and .srt (not recommended because of limited precision)
    pub target_time_markers: PathBuf,

    /// Path to the target audio file to be generated
    /// if not provided, the program may generate a default output path based on the input files
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Path to input markers; defaults to the input audio's <filename>.txt sidecar.
    #[arg(short = 'i', long)]
    pub input_time_markers: Option<PathBuf>,

    /// Strategy to align the start of the audio
    #[arg(long, value_enum, default_value_t)]
    pub start_align: mapper::StartAlign,

    /// Method to use for processing the audio
    #[clap(subcommand)]
    pub method: Method,
}

fn analyze_pipeline(args: &AnalyzeArgs) -> Result<(), Box<dyn Error>> {
    let markers = resolve_analyze_markers(&args.audio, args.markers.as_deref().map(Path::new))?;
    let audio = read_audio_file(&args.audio)?;
    let output = args
        .output
        .clone()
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

fn resolve_analyze_markers(
    audio_path: &Path,
    marker_path: Option<&Path>,
) -> Result<Vec<markers::TimeMarker>, Box<dyn Error>> {
    match marker_path {
        Some(path) if path.as_os_str().is_empty() => Ok(Vec::new()),
        Some(path) => Ok(read_marker_file(path)?),
        None => {
            let auto_marker_path = auto_marker_path(audio_path);
            if auto_marker_path.try_exists()? {
                Ok(read_marker_file(&auto_marker_path)?)
            } else {
                Ok(Vec::new())
            }
        }
    }
}

fn auto_marker_path(audio_path: &Path) -> PathBuf {
    let mut filename = audio_path.file_name().unwrap_or_default().to_os_string();
    filename.push(".txt");
    audio_path.with_file_name(filename)
}

fn main_pipeline(cli: &WarpArgs) -> Result<(), Box<dyn Error>> {
    let cli_target_audio = cli.output.clone().unwrap_or_else(|| {
        // make .warp.extended filename for the target audio if not provided
        let mut out = cli.input_audio.file_stem().unwrap().to_owned();
        out.push(".warped.");
        out.push(cli.input_audio.extension().unwrap());
        cli.input_audio.with_file_name(out)
    });
    assert_eq!(cli.input_audio.extension(), cli_target_audio.extension());
    let input_time_markers = cli
        .input_time_markers
        .as_deref()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| auto_marker_path(&cli.input_audio));
    let input_time_markers = read_marker_file(&input_time_markers)?;
    let target_time_markers = read_marker_file(&cli.target_time_markers)?;
    let mut mapper = mapper::Mapper::from_time_markers(
        &input_time_markers,
        &target_time_markers,
        cli.start_align,
    )?;
    let input_audio = read_audio_file(&cli.input_audio)?;
    mapper.maybe_insert_end_marker(&input_audio)?;
    let processed_audio = apply_method(&cli.method, mapper, input_audio);

    write_audio_file(&cli_target_audio, &processed_audio)?;
    let sonogram_path = sonogram::output_path(&cli_target_audio);
    sonogram::save(
        &processed_audio,
        &target_time_markers,
        &cli_target_audio,
        &sonogram_path,
    )?;
    println!("Saved sonogram to {}", sonogram_path.display());
    Ok(())
}
