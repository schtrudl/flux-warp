use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};
use ruststft::{Complex, StftError, Window};

/// A short-time Fourier transform of frames at any position, instead of at a fixed hop.
///
/// As in a centered STFT, each frame is centered on its position and the signal is zero padded.
pub(crate) struct DynamicStft {
    window: Window<f64>,
    padded: Vec<f64>,
    fft: Arc<dyn RealToComplex<f64>>,
    // buffers reused between frames, so that processing does not allocate
    windowed_frame: Vec<f64>,
    scratch: Vec<Complex<f64>>,
}

impl DynamicStft {
    pub(crate) fn new(window: Window<f64>, signal: &[f64]) -> Self {
        let fft = RealFftPlanner::new().plan_fft_forward(window.len());
        let mut padded = vec![0.0; window.len() / 2];
        padded.extend_from_slice(signal);
        padded.resize(signal.len() + window.len(), 0.0);
        Self {
            window,
            padded,
            windowed_frame: fft.make_input_vec(),
            scratch: fft.make_scratch_vec(),
            fft,
        }
    }

    /// Number of frequency bins in each column
    pub(crate) fn bin_count(&self) -> usize {
        self.window.len() / 2 + 1
    }

    /// Writes the spectrum of the frame centered on `position` in the signal into `out`.
    ///
    /// # Errors
    /// Returns [`StftError::LengthMismatch`] if `out.len() != bin_count`, or
    /// [`StftError::NotEnoughData`] if the position is past the end of the signal.
    pub(crate) fn process_into(
        &mut self,
        position: usize,
        out: &mut [Complex<f64>],
    ) -> Result<(), StftError> {
        if out.len() != self.bin_count() {
            return Err(StftError::LengthMismatch {
                expected: self.bin_count(),
                got: out.len(),
            });
        }
        let frame = self
            .padded
            .get(position..position + self.window.len())
            .ok_or(StftError::NotEnoughData {
                needed: self.window.len(),
                available: self.padded.len().saturating_sub(position),
            })?;
        for ((windowed, &sample), &weight) in self
            .windowed_frame
            .iter_mut()
            .zip(frame)
            .zip(self.window.coefficients())
        {
            *windowed = sample * weight;
        }
        self.fft
            .process_with_scratch(&mut self.windowed_frame, out, &mut self.scratch)
            .map_err(|_| StftError::Fft)
    }
}
