// This file is AI generated

use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};

use colorous::MAGMA;
use librosa::feature::{MelSpectrogramParams, melspectrogram};
use librosa::filters::MelParams;
use librosa::spectrum::StftParams;
use ndarray17::Array1;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use crate::audio::{GenericAudioBuffer, processing_buffer};
use crate::markers::TimeMarker;

const WINDOW_SIZE: usize = 2048;
const MAX_FREQUENCY_HZ: f64 = 16_000.0;
const FREQUENCY_TICKS_HZ: [u32; 7] = [0, 512, 1_024, 2_048, 4_096, 8_192, 16_384];

pub fn output_path(target_audio: &Path) -> PathBuf {
    let filename = target_audio
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    target_audio.with_file_name(format!("{filename}.png"))
}

pub fn save(
    audio: &GenericAudioBuffer,
    markers: &[TimeMarker],
    audio_path: &Path,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    let sample_rate = audio.spec().rate();
    let channels = processing_buffer::<f64>(audio);
    if sample_rate == 0 || channels.is_empty() || channels[0].is_empty() {
        return Err(io::Error::other("audio must have samples and a positive sample rate").into());
    }

    let sample_count = channels[0].len();
    let mono = Array1::from_iter((0..sample_count).map(|sample| {
        channels.iter().map(|channel| channel[sample]).sum::<f64>() / channels.len() as f64
    }));
    let displayed_frequency = MAX_FREQUENCY_HZ.min(sample_rate as f64 / 2.0);
    let hop_length = WINDOW_SIZE / 4;
    let n_mels = 128.min(WINDOW_SIZE / 2 + 1);
    let mel = melspectrogram(
        &mono,
        sample_rate as f64,
        &MelSpectrogramParams {
            stft: StftParams {
                n_fft: WINDOW_SIZE,
                hop_length: Some(hop_length),
                ..Default::default()
            },
            mel: MelParams {
                n_mels,
                fmax: Some(displayed_frequency),
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let max_power = mel.iter().copied().fold(0.0, f64::max).max(1e-10);
    let max_db = 10.0 * max_power.log10();
    let db = mel.mapv(|power| (10.0 * power.max(1e-10).log10() - max_db).max(-80.0));

    let width = 3200usize;
    let height = 1280usize;
    let plot_left = 170usize;
    let plot_right = width - 210;
    let plot_top = 140usize;
    let plot_bottom = height - 220;
    let plot_width = plot_right - plot_left;
    let plot_height = plot_bottom - plot_top;
    let frame_count = db.ncols().max(1);
    let mut spectrogram_pixels = vec![255u8; plot_width * plot_height * 3];

    for py in 0..plot_height {
        let mel_index = (((plot_height - 1 - py) as f64 / plot_height as f64) * n_mels as f64)
            .floor()
            .min((n_mels - 1) as f64) as usize;
        for px in 0..plot_width {
            let frame = ((px as f64 / plot_width as f64) * frame_count as f64)
                .floor()
                .min((frame_count - 1) as f64) as usize;
            let color = magma_color(db[[mel_index, frame]]);
            let offset = (py * plot_width + px) * 3;
            spectrogram_pixels[offset..offset + 3].copy_from_slice(&[color.r, color.g, color.b]);
        }
    }

    let root = BitMapBackend::new(output, (width as u32, height as u32)).into_drawing_area();
    root.fill(&WHITE)?;
    let raster = BitMapElement::with_owned_buffer(
        (plot_left as i32, plot_top as i32),
        (plot_width as u32, plot_height as u32),
        spectrogram_pixels,
    )
    .ok_or_else(|| io::Error::other("could not construct spectrogram bitmap"))?;
    root.draw(&raster)?;
    root.draw(&Rectangle::new(
        [
            (plot_left as i32, plot_top as i32),
            (plot_right as i32, plot_bottom as i32),
        ],
        BLACK.stroke_width(2),
    ))?;
    let title = audio_path.file_name().unwrap_or_default().to_string_lossy();
    root.draw(&Text::new(
        title.to_string(),
        ((width / 2) as i32, 70),
        ("sans-serif", 80)
            .into_font()
            .style(FontStyle::Bold)
            .into_text_style(&root)
            .pos(Pos::new(HPos::Center, VPos::Center)),
    ))?;

    let duration = sample_count as f64 / sample_rate as f64;
    draw_axes(
        &root,
        plot_left,
        plot_right,
        plot_top,
        plot_bottom,
        displayed_frequency,
        duration,
    )?;
    draw_markers(
        &root,
        markers,
        duration,
        plot_left,
        plot_right,
        plot_top,
        plot_bottom,
        displayed_frequency,
    )?;
    root.present()?;
    Ok(())
}

fn draw_axes(
    root: &DrawingArea<BitMapBackend<'_>, Shift>,
    plot_left: usize,
    plot_right: usize,
    plot_top: usize,
    plot_bottom: usize,
    max_frequency: f64,
    duration: f64,
) -> Result<(), Box<dyn Error>> {
    let frequencies = frequency_ticks(max_frequency);
    let mel_max = hz_to_mel(max_frequency);
    for frequency in frequencies {
        let y =
            plot_bottom as f64 - hz_to_mel(frequency) / mel_max * (plot_bottom - plot_top) as f64;
        let y = y as i32;
        root.draw(&Text::new(
            format_frequency(frequency),
            (plot_left as i32 - 15, y),
            ("sans-serif", 22)
                .into_font()
                .into_text_style(root)
                .pos(Pos::new(HPos::Right, VPos::Center)),
        ))?;
    }

    let step = nice_time_step(duration);
    let mut time = 0.0;
    while time <= duration + step * 0.01 {
        let x = plot_left as f64
            + (time / duration.max(f64::EPSILON)) * (plot_right - plot_left) as f64;
        let x = x as i32;
        root.draw(&Text::new(
            format_time(time),
            (x, plot_bottom as i32 + 28),
            ("sans-serif", 22)
                .into_font()
                .into_text_style(root)
                .pos(Pos::new(HPos::Center, VPos::Top)),
        ))?;
        time += step;
    }
    root.draw(&Text::new(
        "Time (seconds)",
        (
            ((plot_left + plot_right) / 2) as i32,
            plot_bottom as i32 + 135,
        ),
        ("sans-serif", 52).into_font(),
    ))?;
    root.draw(&Text::new(
        "Frequency (Hz)",
        (32, ((plot_top + plot_bottom) / 2) as i32),
        ("sans-serif", 52)
            .into_font()
            .into_text_style(root)
            .transform(FontTransform::Rotate270)
            .pos(Pos::new(HPos::Center, VPos::Center)),
    ))?;

    let colorbar_left = plot_right as i32 + 28;
    let colorbar_top = plot_top as i32;
    let colorbar_height = (plot_bottom - plot_top) as i32;
    for offset in 0..colorbar_height {
        let db = -80.0 + (1.0 - offset as f64 / colorbar_height as f64) * 80.0;
        let color = magma_color(db);
        root.draw(&PathElement::new(
            [
                (colorbar_left, colorbar_top + offset),
                (colorbar_left + 24, colorbar_top + offset),
            ],
            RGBColor(color.r, color.g, color.b).stroke_width(1),
        ))?;
    }
    for db in [-80, -60, -40, -20, 0] {
        let y = colorbar_top + ((-db as f64 / 80.0) * colorbar_height as f64) as i32;
        root.draw(&Text::new(
            db.to_string(),
            (colorbar_left + 34, y),
            ("sans-serif", 18)
                .into_font()
                .into_text_style(root)
                .pos(Pos::new(HPos::Left, VPos::Center)),
        ))?;
    }
    root.draw(&Text::new(
        "Power (dB)",
        (
            plot_right as i32 + 100,
            ((plot_top + plot_bottom) / 2) as i32,
        ),
        ("sans-serif", 48)
            .into_font()
            .into_text_style(root)
            .transform(FontTransform::Rotate270),
    ))?;
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn draw_markers(
    root: &DrawingArea<BitMapBackend<'_>, Shift>,
    markers: &[TimeMarker],
    duration: f64,
    plot_left: usize,
    plot_right: usize,
    plot_top: usize,
    plot_bottom: usize,
    max_frequency: f64,
) -> Result<(), Box<dyn Error>> {
    let frequencies = frequency_ticks(max_frequency);
    let mel_max = hz_to_mel(max_frequency);

    for marker in markers {
        let time = marker.t().as_secs_f64();
        if !(0.0..=duration).contains(&time) {
            continue;
        }
        let x = (plot_left as f64
            + time / duration.max(f64::EPSILON) * (plot_right - plot_left) as f64)
            as i32;
        for &frequency in &frequencies {
            let y = (plot_bottom as f64
                - hz_to_mel(frequency) / mel_max * (plot_bottom - plot_top) as f64)
                as i32;
            let radius = if marker.name() == "B2" { 2 } else { 4 };
            root.draw(&Circle::new((x, y), radius + 1, BLACK.filled()))?;
            root.draw(&Circle::new((x, y), radius, WHITE.filled()))?;
        }
        root.draw(&Text::new(
            marker.name().to_owned(),
            (x, plot_bottom as i32 + 65),
            ("sans-serif", 20)
                .into_font()
                .into_text_style(root)
                .transform(FontTransform::Rotate270)
                .pos(Pos::new(HPos::Center, VPos::Center)),
        ))?;
    }
    Ok(())
}

fn frequency_ticks(max_frequency: f64) -> Vec<f64> {
    FREQUENCY_TICKS_HZ
        .into_iter()
        .map(f64::from)
        .filter(|frequency| *frequency <= max_frequency)
        .collect()
}

fn hz_to_mel(hz: f64) -> f64 {
    if hz < 1000.0 {
        hz / (200.0 / 3.0)
    } else {
        15.0 + (hz / 1000.0).ln() / (6.4_f64.ln() / 27.0)
    }
}

fn format_frequency(hz: f64) -> String {
    format!("{hz:.0}")
}

fn nice_time_step(duration: f64) -> f64 {
    let rough = (duration / 10.0).max(0.1);
    let magnitude = 10_f64.powf(rough.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|scale| scale * magnitude)
        .find(|step| *step >= rough)
        .unwrap_or(magnitude * 10.0)
}

fn format_time(time: f64) -> String {
    if time.fract().abs() < 1e-6 {
        format!("{time:.0}")
    } else {
        format!("{time:.1}")
    }
}

fn magma_color(db: f64) -> colorous::Color {
    MAGMA.eval_continuous(((db + 80.0) / 80.0).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_path_appends_png_to_the_full_audio_filename() {
        assert_eq!(
            output_path(Path::new("music/a.flac")),
            PathBuf::from("music/a.flac.png")
        );
    }
}
