//! Lectura de archivos de vídeo con el Source Reader de Media Foundation:
//! imagen en NV12 y sonido en float estéreo, ya convertidos por el lector.

use super::cv::{ColorMatrix, PixelBuffer};
use super::mf;
use std::cell::RefCell;
use std::time::Duration;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::core::{GUID, PCWSTR};

const VIDEO: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
const AUDIO: u32 = MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32;
const MEDIA_SOURCE: u32 = MF_SOURCE_READER_MEDIASOURCE.0 as u32;

fn create_reader(path: &str) -> windows::core::Result<IMFSourceReader> {
    if !crate::media_foundation() {
        return Err(windows::core::Error::from(MF_E_NOT_INITIALIZED));
    }
    let wide = crate::wide(path);
    // SAFETY: ruta terminada en nulo y atributos locales.
    unsafe {
        let mut attrs = None;
        MFCreateAttributes(&mut attrs, 1)?;
        let attrs = attrs.ok_or_else(windows::core::Error::empty)?;
        attrs.SetUINT32(&MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, 1)?;
        MFCreateSourceReaderFromURL(PCWSTR(wide.as_ptr()), &attrs)
    }
}

fn has_stream(reader: &IMFSourceReader, stream: u32) -> bool {
    // SAFETY: consulta sobre un lector válido.
    unsafe { reader.GetNativeMediaType(stream, 0) }.is_ok()
}

/// Un archivo de vídeo.
pub struct Asset {
    path: String,
    probe: Option<IMFSourceReader>,
}

impl Asset {
    pub fn open(path: &str) -> Self {
        Self { path: path.to_string(), probe: create_reader(path).ok() }
    }

    pub fn duration_secs(&self) -> f64 {
        let Some(reader) = &self.probe else { return 0.0 };
        // SAFETY: atributo de la presentación; PROPVARIANT con VT_UI8 (100 ns).
        unsafe { reader.GetPresentationAttribute(MEDIA_SOURCE, &MF_PD_DURATION) }
            .ok()
            .and_then(|v| u64::try_from(&v).ok())
            .map_or(0.0, |d| d as f64 / 1e7)
    }

    pub fn has_audio(&self) -> bool {
        self.probe.as_ref().is_some_and(|r| has_stream(r, AUDIO))
    }

    /// Tamaño de la imagen y giro en grados (0, 90, 180, 270).
    pub fn video_geometry(&self) -> Option<((f64, f64), u32)> {
        let reader = self.probe.as_ref()?;
        // SAFETY: tipo nativo de un lector válido.
        let native = unsafe { reader.GetNativeMediaType(VIDEO, 0) }.ok()?;
        let (w, h) = mf::get_pair(&native, &MF_MT_FRAME_SIZE)?;
        // SAFETY: clave constante.
        let rotation = unsafe { native.GetUINT32(&MF_MT_VIDEO_ROTATION) }.unwrap_or(0);
        Some(((f64::from(w), f64::from(h)), rotation))
    }

    /// Lector desde `start`, con imagen si `with_video` y sonido a `audio_rate` Hz.
    pub fn reader(&self, start: Duration, with_video: bool, audio_rate: u32, channels: u32) -> Result<Reader, String> {
        let reader = create_reader(&self.path).map_err(|e| format!("No se pudo abrir el vídeo {}: {e}", self.path))?;
        let has_video = with_video && has_stream(&reader, VIDEO);
        let has_audio = has_stream(&reader, AUDIO);
        let mut size = (0, 0);
        let mut matrix = ColorMatrix::Bt709;
        // SAFETY: tipos recién creados sobre un lector válido.
        unsafe {
            let _ = reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false);
            if has_video {
                reader.SetStreamSelection(VIDEO, true).map_err(|e| e.to_string())?;
                let output = mf::media_type(MFMediaType_Video, MFVideoFormat_NV12).map_err(|e| e.to_string())?;
                reader.SetCurrentMediaType(VIDEO, None, &output).map_err(|e| e.to_string())?;
                let current = reader.GetCurrentMediaType(VIDEO).map_err(|e| e.to_string())?;
                size = mf::get_pair(&current, &MF_MT_FRAME_SIZE).unwrap_or_default();
                let declared = current.GetUINT32(&MF_MT_YUV_MATRIX).ok();
                matrix = match declared {
                    Some(m) if m == MFVideoTransferMatrix_BT601.0 as u32 => ColorMatrix::Bt601,
                    Some(m) if m == MFVideoTransferMatrix_BT709.0 as u32 => ColorMatrix::Bt709,
                    _ if size.1 < 720 => ColorMatrix::Bt601,
                    _ => ColorMatrix::Bt709,
                };
            }
            if has_audio {
                reader.SetStreamSelection(AUDIO, true).map_err(|e| e.to_string())?;
                let output = mf::media_type(MFMediaType_Audio, MFAudioFormat_Float).map_err(|e| e.to_string())?;
                output.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, audio_rate).map_err(|e| e.to_string())?;
                output.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels).map_err(|e| e.to_string())?;
                output.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 32).map_err(|e| e.to_string())?;
                output.SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, channels * 4).map_err(|e| e.to_string())?;
                output.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, audio_rate * channels * 4).map_err(|e| e.to_string())?;
                reader.SetCurrentMediaType(AUDIO, None, &output).map_err(|e| e.to_string())?;
            }
            if !start.is_zero() {
                let position = PROPVARIANT::from(start.as_nanos() as i64 / 100);
                reader.SetCurrentPosition(&GUID::zeroed(), &position).map_err(|e| e.to_string())?;
            }
        }
        Ok(Reader { reader, has_video, has_audio, size, matrix, channels: channels as usize, error: RefCell::new(None) })
    }
}

/// Una muestra leída: imagen o bloque de sonido.
pub struct Sample {
    time: f64,
    image: Option<PixelBuffer>,
    pcm: Vec<f32>,
    channels: usize,
}

impl Sample {
    /// Instante de presentación en segundos.
    pub fn pts_secs(&self) -> f64 {
        self.time
    }

    pub fn image(&self) -> Option<PixelBuffer> {
        self.image.clone()
    }

    /// Fotogramas de sonido.
    pub fn sample_count(&self) -> usize {
        self.pcm.len() / self.channels.max(1)
    }

    pub fn copy_f32(&self, out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(&self.pcm);
    }
}

pub struct Reader {
    reader: IMFSourceReader,
    has_video: bool,
    has_audio: bool,
    size: (u32, u32),
    matrix: ColorMatrix,
    channels: usize,
    error: RefCell<Option<String>>,
}

impl Reader {
    pub fn has_audio(&self) -> bool {
        self.has_audio
    }

    pub fn has_video(&self) -> bool {
        self.has_video
    }

    fn read(&self, stream: u32) -> Option<(f64, IMFSample)> {
        loop {
            let (mut flags, mut time, mut sample) = (0u32, 0i64, None);
            // SAFETY: lectura síncrona con salidas locales.
            let result = unsafe { self.reader.ReadSample(stream, 0, None, Some(&mut flags), Some(&mut time), Some(&mut sample)) };
            if let Err(e) = result {
                *self.error.borrow_mut() = Some(e.to_string());
                return None;
            }
            if flags & MF_SOURCE_READERF_ERROR.0 as u32 != 0 {
                *self.error.borrow_mut() = Some(format!("error de lectura ({flags:#x})"));
                return None;
            }
            if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
                return None;
            }
            // Un hueco (sin muestra) no es el final: se sigue leyendo.
            if let Some(sample) = sample {
                return Some((time as f64 / 1e7, sample));
            }
        }
    }

    pub fn next_video(&self) -> Option<Sample> {
        if !self.has_video {
            return None;
        }
        let (time, sample) = self.read(VIDEO)?;
        let image = super::camera::nv12_frame(&sample, self.size, self.matrix);
        Some(Sample { time, image, pcm: Vec::new(), channels: self.channels })
    }

    pub fn next_audio(&self) -> Option<Sample> {
        if !self.has_audio {
            return None;
        }
        let (time, sample) = self.read(AUDIO)?;
        let bytes = mf::sample_bytes(&sample).ok()?;
        let pcm = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Some(Sample { time, image: None, pcm, channels: self.channels })
    }

    /// El error que cortó la lectura, si lo hubo.
    pub fn finish(&self) -> Option<String> {
        self.error.borrow_mut().take()
    }
}
