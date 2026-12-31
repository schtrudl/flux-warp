use symphonia::core::audio::{AudioSpec, GenericAudioBuffer};

use crate::audio::{
    apply_start_start_aligned, pack_export_buffer, processing_buffer, sample_format,
};
use crate::mapper::{Mapper, MatchedMarker};

mod id;
#[cfg(feature = "rubberband")]
mod rubberband;

mod pvtsm;
mod warpcoder;
mod whole_phase_vocoder;

pub(super) trait MethodInterface {
    type Options;
    type S;

    fn process(
        options: &Self::Options,
        time_markers_map: &[MatchedMarker],
        audio_spec: AudioSpec,
        audio: &[Vec<Self::S>],
    ) -> Vec<Vec<Self::S>>;
}

#[derive(clap::Subcommand, Debug)]
pub enum Method {
    Identity,
    WholePhaseVocoder(whole_phase_vocoder::WholePhaseVocoderOptions),
    WarpCoder(warpcoder::WarpCoderOptions),
    PvTsm(pvtsm::PvTsmOptions),
    #[cfg(feature = "rubberband")]
    RubberBand(rubberband::RubberBandOptions),
}

pub fn apply_method(
    method: &Method,
    mapper: Mapper,
    input_audio: GenericAudioBuffer,
) -> GenericAudioBuffer {
    match method {
        Method::Identity => pack_export_buffer(
            &id::IdentityMethod::process(
                &(),
                mapper.matched_markers(),
                input_audio.spec().clone(),
                &apply_start_start_aligned(
                    mapper.start_aligned(),
                    input_audio.spec(),
                    processing_buffer(&input_audio),
                ),
            ),
            input_audio.spec().clone(),
            sample_format(&input_audio),
        ),
        Method::WholePhaseVocoder(options) => pack_export_buffer(
            &whole_phase_vocoder::WholePhaseVocoderMethod::process(
                options,
                mapper.matched_markers(),
                input_audio.spec().clone(),
                &apply_start_start_aligned(
                    mapper.start_aligned(),
                    input_audio.spec(),
                    processing_buffer(&input_audio),
                ),
            ),
            input_audio.spec().clone(),
            sample_format(&input_audio),
        ),
        Method::WarpCoder(options) => pack_export_buffer(
            &warpcoder::WarpCoderMethod::process(
                options,
                mapper.matched_markers(),
                input_audio.spec().clone(),
                &apply_start_start_aligned(
                    mapper.start_aligned(),
                    input_audio.spec(),
                    processing_buffer(&input_audio),
                ),
            ),
            input_audio.spec().clone(),
            sample_format(&input_audio),
        ),
        Method::PvTsm(options) => pack_export_buffer(
            &pvtsm::PvTsmMethod::process(
                options,
                mapper.matched_markers(),
                input_audio.spec().clone(),
                &apply_start_start_aligned(
                    mapper.start_aligned(),
                    input_audio.spec(),
                    processing_buffer(&input_audio),
                ),
            ),
            input_audio.spec().clone(),
            sample_format(&input_audio),
        ),
        #[cfg(feature = "rubberband")]
        Method::RubberBand(options) => pack_export_buffer(
            &rubberband::RubberBand::process(
                options,
                mapper.matched_markers(),
                input_audio.spec().clone(),
                &apply_start_start_aligned(
                    mapper.start_aligned(),
                    input_audio.spec(),
                    processing_buffer(&input_audio),
                ),
            ),
            input_audio.spec().clone(),
            sample_format(&input_audio),
        ),
    }
}
