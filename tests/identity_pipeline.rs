use std::path::Path;

use flux_warp::*;

#[test]
/// This test verifies that warp_pipeline is plugged correctly
fn warp_pipeline_with_identity_method_preserves_audio_and_writes_sonogram() {
    let directory = tempfile::tempdir().unwrap();
    let input_audio = directory.path().join("stereo-sine-s16.flac");
    let output_audio = directory.path().join("stereo-sine-s16.warped.flac");
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let markers = manifest_dir.join("src/markers/ex_markers.txt");
    std::fs::copy(
        manifest_dir.join("music/stereo-sine-s16.flac"),
        &input_audio,
    )
    .unwrap();

    let args = Args {
        command: Command::Warp(WarpArgs {
            input_audio: input_audio.clone(),
            target_time_markers: markers.clone(),
            output: Some(output_audio.clone()),
            input_time_markers: Some(markers.clone()),
            start_align: StartAlign::None,
            method: Method::Identity,
        }),
    };
    args.mach().unwrap();

    let input_audio = read_audio_file(&input_audio).unwrap();
    let input = processing_buffer::<f64>(&input_audio);
    let warped = processing_buffer::<f64>(&read_audio_file(&output_audio).unwrap());

    assert_eq!(input, warped);
}
