use rubberband::{Options, Stretcher};
use symphonia::core::audio::AudioSpec;

use crate::mapper::MatchedMarker;
use crate::methods::MethodInterface;

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
pub enum TransientMode {
    /// Reset component phases at the peak of each transient (the start of a significant note or percussive event).
    /// This, the default setting, usually results in a clear-sounding output; but it is not always consistent,
    /// and may cause interruptions in stable sounds present at the same time as transient events.
    /// The DETECTOR flags can be used to tune this to some extent.
    #[default]
    Crisp,
    /// Reset component phases at the peak of each transient, outside a frequency range typical
    /// of musical fundamental frequencies. The results may be more regular for mixed stable and
    /// percussive notes than [`Self::Crisp`], but with a "phasier" sound. The
    /// balance may sound very good for certain types of music and fairly bad for others.
    Mixed,
    /// Do not reset component phases at any point. The results will be smoother and more
    /// regular but may be less clear than with either of the other transients flags.
    Smooth,
}

impl TransientMode {
    fn bits(&self) -> Options {
        match self {
            TransientMode::Crisp => Options::TRANSIENTS_CRISP,
            TransientMode::Smooth => Options::TRANSIENTS_SMOOTH,
            TransientMode::Mixed => Options::TRANSIENTS_MIXED,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum DetectorMode {
    /// Use a general-purpose transient detector which is likely to be good for most situations.
    /// This is the default.
    #[default]
    Compound,
    /// Detect percussive transients.
    Percussive,
    /// Use an onset detector with less of a bias toward percussive transients. This may give
    /// better results with certain material (e.g. relatively monophonic piano music).
    Soft,
}

impl DetectorMode {
    fn bits(&self) -> Options {
        match self {
            Self::Compound => Options::DETECTOR_COMPOUND,
            Self::Percussive => Options::DETECTOR_PERCUSSIVE,
            Self::Soft => Options::DETECTOR_SOFT,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum PhaseMode {
    /// Adjust phases when stretching in such a way as to try to retain the continuity of phase
    /// relationships between adjacent frequency bins whose phases are behaving in similar ways.
    /// This, the default setting, should give good results in most situations.
    #[default]
    Laminar,
    /// Adjust the phase in each frequency bin independently from its neighbours. This usually
    /// results in a slightly softer, phasier sound.
    Independent,
}

impl PhaseMode {
    fn bits(&self) -> Options {
        match self {
            Self::Laminar => Options::PHASE_LAMINAR,
            Self::Independent => Options::PHASE_INDEPENDENT,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum WindowMode {
    /// Use the default window size. The actual size will vary depending on other parameters.
    /// This option is expected to produce better results than the other window options in most
    /// situations. In the R3 engine this causes the engine's full multi-resolution processing
    /// scheme to be used.
    #[default]
    Standard,
    /// Use a shorter window. This has different effects with R2 and R3 engines.
    Short,
    /// Use a longer window. With the R2 engine this is likely to result in a smoother sound at
    /// the expense of clarity and timing. The R3 engine currently ignores this option, treating
    /// it like [`Self::Standard`].
    Long,
}

impl WindowMode {
    fn bits(&self) -> Options {
        match self {
            Self::Standard => Options::WINDOW_STANDARD,
            Self::Short => Options::WINDOW_SHORT,
            Self::Long => Options::WINDOW_LONG,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum SmoothingMode {
    /// Do not use time-domain smoothing. This is the default.
    #[default]
    Off,
    /// Use time-domain smoothing. This results in a softer sound with some audible artifacts
    /// around sharp transients, but it may be appropriate for longer stretches of some
    /// instruments and can mix well with [`WindowMode::Short`].
    On,
}

impl SmoothingMode {
    fn bits(&self) -> Options {
        match self {
            Self::Off => Options::SMOOTHING_OFF,
            Self::On => Options::SMOOTHING_ON,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum FormantMode {
    /// Apply no special formant processing. The spectral envelope will be pitch shifted as
    /// normal. This is the default.
    #[default]
    Shifted,
    /// Preserve the spectral envelope of the unshifted signal. This permits shifting the note
    /// frequency without so substantially affecting the perceived pitch profile of the voice or
    /// instrument.
    Preserved,
}

impl FormantMode {
    fn bits(&self) -> Options {
        match self {
            Self::Shifted => Options::FORMANT_SHIFTED,
            Self::Preserved => Options::FORMANT_PRESERVED,
        }
    }
}

#[expect(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum PitchMode {
    /// Favour CPU cost over sound quality. This is the default. Use this when time-stretching
    /// only, or for fixed pitch shifts where CPU usage is of concern. Do not use this for
    /// arbitrarily time-varying pitch shifts (see [`Self::HighConsistency`] below).
    #[default]
    HighSpeed,
    /// Favour sound quality over CPU cost. Use this for fixed pitch shifts where sound quality
    /// is of most concern. Do not use this for arbitrarily time-varying pitch shifts (see
    /// [`Self::HighConsistency`] below).
    HighQuality,
    /// Use a method that supports dynamic pitch changes without discontinuities, including when
    /// crossing the 1.0 pitch scale. This may cost more in CPU than the default, especially when
    /// the pitch scale is exactly 1.0. You should use this option whenever you wish to support
    /// dynamically changing pitch shift during processing.
    HighConsistency,
}

impl PitchMode {
    fn bits(&self) -> Options {
        match self {
            Self::HighSpeed => Options::PITCH_HIGH_SPEED,
            Self::HighQuality => Options::PITCH_HIGH_QUALITY,
            Self::HighConsistency => Options::PITCH_HIGH_CONSISTENCY,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum ChannelsMode {
    /// Channels are handled for maximum individual fidelity, at the expense of synchronisation.
    /// In the R3 engine, this means frequency-bin synchronisation is maintained more closely for
    /// lower-frequency content than higher. In R2, it means the stereo channels are processed
    /// individually and only synchronised at transients. In both engines this gives the highest
    /// quality for the individual channels but a more diffuse stereo image, an unnatural increase
    /// in "width", and generally a loss of mono compatibility (i.e. mono mixes from stereo can
    /// sound phasy). This option is the default.
    #[default]
    Apart,
    /// Channels are handled for higher synchronisation at some expense of individual fidelity.
    /// In particular, a stretcher processing two channels will treat its input as a stereo pair
    /// and aim to maximise clarity at the centre and preserve mono compatibility. This gives
    /// relatively less stereo space and width than the default, as well as slightly lower
    /// fidelity for individual channel content, but the results may be more appropriate for many
    /// situations making use of stereo mixes.
    Together,
}

impl ChannelsMode {
    fn bits(&self) -> Options {
        match self {
            Self::Apart => Options::CHANNELS_APART,
            Self::Together => Options::CHANNELS_TOGETHER,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum EngineMode {
    /// Use the Rubber Band Library R2 (Faster) engine. It uses
    /// substantially less CPU than the R3 engine and there are still many situations in which it
    /// is likely to be the more appropriate choice.
    #[default]
    Faster,
    /// Use the Rubber Band Library R3 (Finer) engine.
    /// It produces higher-quality results than the R2 engine for most material,
    /// especially complex mixes, vocals and other sounds that have soft onsets and smooth pitch
    /// changes, and music with substantial bass content. However, it uses much more CPU power than
    /// the R2 engine.
    Finer,
}

impl EngineMode {
    fn bits(&self) -> Options {
        match self {
            Self::Faster => Options::ENGINE_FASTER,
            Self::Finer => Options::ENGINE_FINER,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, clap::Args)]
pub struct RubberBandOptions {
    #[arg(value_enum, default_value_t)]
    transient: TransientMode,
    #[arg(value_enum, default_value_t)]
    detector: DetectorMode,
    #[arg(value_enum, default_value_t)]
    phase: PhaseMode,
    #[arg(value_enum, default_value_t)]
    window: WindowMode,
    #[arg(value_enum, default_value_t)]
    smoothing: SmoothingMode,
    #[arg(value_enum, default_value_t)]
    formant: FormantMode,
    #[arg(value_enum, default_value_t)]
    pitch: PitchMode,
    #[arg(value_enum, default_value_t)]
    channels: ChannelsMode,
    #[arg(value_enum, default_value_t)]
    engine: EngineMode,
}

impl RubberBandOptions {
    fn bits(&self) -> Options {
        let Self {
            transient,
            detector,
            phase,
            window,
            smoothing,
            formant,
            pitch,
            channels,
            engine,
        } = self;
        Options::PROCESS_OFFLINE
            | Options::THREADING_AUTO
            | transient.bits()
            | detector.bits()
            | phase.bits()
            | window.bits()
            | smoothing.bits()
            | formant.bits()
            | pitch.bits()
            | channels.bits()
            | engine.bits()
    }
}

pub struct RubberBand;

impl MethodInterface for RubberBand {
    type Options = RubberBandOptions;
    type S = f32;

    fn process(
        options: &Self::Options,
        time_markers_map: &[MatchedMarker],
        audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>> {
        let num_channels = audio.len() as u32;
        let first = time_markers_map.first().unwrap();
        let last = time_markers_map.last().unwrap();
        let input_duration = last.0 - first.0;
        let output_duration = last.1.t() - first.1.t();

        let mut stretcher = Stretcher::new(
            audio_spec.rate(),
            num_channels,
            options.bits(),
            // time ratio is used to determine the output size in rubber band
            input_duration.as_secs_f64() / output_duration.as_secs_f64(),
            1.0,
        );
        let audio = audio
            .iter()
            .map(|channel| channel.as_slice())
            .collect::<Vec<_>>();
        stretcher.study(&audio, true);
        stretcher.set_key_frame_map(
            time_markers_map
                .iter()
                .map(|(t, target_marker)| {
                    (
                        (t.as_secs_f64() * audio_spec.rate() as f64) as u32,
                        (target_marker.t().as_secs_f64() * audio_spec.rate() as f64) as u32,
                    )
                })
                .collect(),
        );
        stretcher.process(&audio, true);
        let samples = stretcher.available().unwrap();
        let mut output = vec![vec![0.0; samples as usize]; num_channels as usize];
        let mut slices: Vec<&mut [f32]> = output.iter_mut().map(|v| v.as_mut_slice()).collect();
        stretcher.retrieve(&mut slices);
        output
    }
}
