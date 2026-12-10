//! Máscara de la persona (quitar el fondo de la cámara).

use super::cv::PixelBuffer;

pub struct PersonSegmenter {
    _fast: bool,
}

impl PersonSegmenter {
    pub fn new(fast: bool) -> Self {
        Self { _fast: fast }
    }

    /// Máscara (GRAY8) de la persona en `frame`.
    // ponytail: aún sin modelo; WinML + ONNX (DirectML) pendiente: sin máscara la cámara se ve entera.
    pub fn segment(&self, _frame: &PixelBuffer) -> Result<Option<PixelBuffer>, String> {
        Ok(None)
    }
}
