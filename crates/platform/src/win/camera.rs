//! Cámaras con Media Foundation (Source Reader). Se elige el modo nativo más
//! parecido al lienzo y el lector lo convierte a NV12 (también desde MJPEG).

use super::cv::{ColorMatrix, FORMAT_NV12_VIDEO, PixelBuffer, PixelBufferMut};
use super::mf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::CoTaskMemFree;
use windows::core::{GUID, Interface, PWSTR};

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    /// Enlace simbólico del dispositivo (estable entre reconexiones).
    pub id: String,
    pub name: String,
}

const FIRST_VIDEO: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

fn string(activate: &IMFActivate, key: &GUID) -> Option<String> {
    let mut text = PWSTR::null();
    let mut len = 0u32;
    // SAFETY: cadena reservada por MF (CoTaskMem) que se copia y se libera.
    unsafe {
        activate.GetAllocatedString(key, &mut text, &mut len).ok()?;
        let out = text.to_string().ok();
        CoTaskMemFree(Some(text.0.cast()));
        out
    }
}

fn devices() -> Vec<IMFActivate> {
    if !crate::media_foundation() {
        return Vec::new();
    }
    // SAFETY: atributos locales; MF devuelve un array de `count` activadores
    // reservado con CoTaskMem, que se libera tras tomarlos.
    unsafe {
        let mut attrs = None;
        if MFCreateAttributes(&mut attrs, 1).is_err() {
            return Vec::new();
        }
        let Some(attrs) = attrs else { return Vec::new() };
        if attrs.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID).is_err() {
            return Vec::new();
        }
        let (mut list, mut count) = (std::ptr::null_mut::<Option<IMFActivate>>(), 0u32);
        if MFEnumDeviceSources(&attrs, &mut list, &mut count).is_err() || list.is_null() {
            return Vec::new();
        }
        let found = std::slice::from_raw_parts_mut(list, count as usize).iter_mut().filter_map(Option::take).collect();
        CoTaskMemFree(Some(list.cast()));
        found
    }
}

fn describe(activate: &IMFActivate) -> Option<Camera> {
    Some(Camera {
        id: string(activate, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK)?,
        name: string(activate, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME).unwrap_or_default(),
    })
}

pub fn cameras() -> Vec<Camera> {
    devices().iter().filter_map(describe).collect()
}

/// Id de la cámara `id` si está conectada (o de la primera con `None`).
pub fn connected(id: Option<&str>) -> Option<String> {
    let list = cameras();
    match id {
        Some(id) => list.into_iter().find(|c| c.id == id).map(|c| c.id),
        None => list.into_iter().next().map(|c| c.id),
    }
}

/// Puntuación de un modo nativo para un lienzo de `want_h` px a `want_fps`:
/// primero los fps, luego la altura, y después lo más pequeño que lo cumpla.
fn score((w, h): (u32, u32), fps: f64, want_h: u32, want_fps: u32) -> (bool, bool, i64) {
    let tall = h >= want_h.min(1080);
    let fast = fps + 0.5 >= f64::from(want_fps.min(60));
    // Entre los que cumplen, el más pequeño; entre los que no, el más grande.
    let size = i64::from(w) * i64::from(h);
    (fast, tall, if tall { -size } else { size })
}

struct Opened {
    reader: IMFSourceReader,
    source: IMFMediaSource,
    size: (u32, u32),
}

fn open(id: Option<&str>, want_h: u32, want_fps: u32) -> windows::core::Result<Opened> {
    let activate = devices()
        .into_iter()
        .find(|a| id.is_none_or(|id| describe(a).is_some_and(|c| c.id == id)))
        .ok_or_else(|| windows::core::Error::from(MF_E_NOT_FOUND))?;
    // SAFETY: activador y tipos válidos; índices hasta que MF dice que no hay más.
    unsafe {
        let source: IMFMediaSource = activate.ActivateObject()?;
        let mut attrs = None;
        MFCreateAttributes(&mut attrs, 2)?;
        let attrs = attrs.ok_or_else(windows::core::Error::empty)?;
        attrs.SetUINT32(&MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, 1)?;
        attrs.SetUINT32(&MF_READWRITE_DISABLE_CONVERTERS, 0)?;
        let reader = MFCreateSourceReaderFromMediaSource(&source, &attrs)?;
        let mut best: Option<(IMFMediaType, (bool, bool, i64), (u32, u32))> = None;
        for i in 0.. {
            let Ok(native) = reader.GetNativeMediaType(FIRST_VIDEO, i) else { break };
            let Some(size) = mf::get_pair(&native, &MF_MT_FRAME_SIZE) else { continue };
            let fps = mf::get_pair(&native, &MF_MT_FRAME_RATE).map_or(30.0, |(n, d)| f64::from(n) / f64::from(d.max(1)));
            let s = score(size, fps, want_h, want_fps);
            if best.as_ref().is_none_or(|(_, b, _)| s > *b) {
                best = Some((native, s, size));
            }
        }
        let (native, _, size) = best.ok_or_else(|| windows::core::Error::from(MF_E_INVALIDMEDIATYPE))?;
        reader.SetCurrentMediaType(FIRST_VIDEO, None, &native)?;
        let output = mf::media_type(MFMediaType_Video, MFVideoFormat_NV12)?;
        mf::set_pair(&output, &MF_MT_FRAME_SIZE, size.0, size.1)?;
        reader.SetCurrentMediaType(FIRST_VIDEO, None, &output)?;
        Ok(Opened { reader, source, size })
    }
}

/// Copia una muestra NV12 de MF en un `PixelBuffer`.
pub(crate) fn nv12_frame(sample: &IMFSample, (w, h): (u32, u32), matrix: ColorMatrix) -> Option<PixelBuffer> {
    let mut out = PixelBufferMut::new(w as usize, h as usize, FORMAT_NV12_VIDEO, matrix)?;
    // SAFETY: búfer bloqueado entre Lock y Unlock; se lee dentro de pitch × filas.
    unsafe {
        let buffer = sample.ConvertToContiguousBuffer().ok()?;
        let (mut ptr, mut pitch) = (std::ptr::null_mut::<u8>(), 0i32);
        let two_d = buffer.cast::<IMF2DBuffer>().ok();
        let locked_2d = two_d.as_ref().is_some_and(|b| b.Lock2D(&mut ptr, &mut pitch).is_ok());
        let mut len = 0u32;
        if !locked_2d {
            buffer.Lock(&mut ptr, None, Some(&mut len)).ok()?;
            pitch = w as i32;
        }
        let stride = pitch.unsigned_abs() as usize;
        // NV12: el croma empieza tras las filas de luma (alineadas a la altura del búfer).
        let rows = if locked_2d { h as usize } else { (len as usize / stride.max(1)) * 2 / 3 };
        let luma = std::slice::from_raw_parts(ptr, stride * rows.max(h as usize));
        let chroma = std::slice::from_raw_parts(ptr.add(stride * rows.max(h as usize)), stride * (h as usize).div_ceil(2));
        let ok = out.copy_plane(0, luma, stride) && out.copy_plane(1, chroma, stride);
        if locked_2d {
            let _ = two_d.as_ref().map(|b| b.Unlock2D());
        } else {
            let _ = buffer.Unlock();
        }
        ok.then(|| out.into_shared())
    }
}

/// Una cámara en marcha. Se detiene al soltarla.
pub struct CameraStream {
    stop: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    device_id: String,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct SendOpened(Opened);
// SAFETY: el lector y la fuente de MF son de modelo libre y pasan a un solo hilo.
unsafe impl Send for SendOpened {}

impl SendOpened {
    fn into_inner(self) -> Opened {
        self.0
    }
}

impl CameraStream {
    pub fn start(id: Option<&str>, want_height: u32, want_fps: u32, on_frame: impl Fn(PixelBuffer) + Send + 'static) -> Result<Self, String> {
        let opened = open(id, want_height, want_fps).map_err(|e| e.to_string())?;
        let device_id = connected(id).unwrap_or_default();
        let (stop, alive) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(true)));
        let (stop2, alive2) = (stop.clone(), alive.clone());
        let opened = SendOpened(opened);
        let thread = std::thread::Builder::new()
            .name("midulive-camera".into())
            .spawn(move || {
                crate::com();
                let Opened { reader, source, size } = opened.into_inner();
                while !stop2.load(Ordering::Relaxed) {
                    let (mut flags, mut time, mut sample) = (0u32, 0i64, None);
                    // SAFETY: salidas locales; lectura síncrona.
                    let read = unsafe { reader.ReadSample(FIRST_VIDEO, 0, None, Some(&mut flags), Some(&mut time), Some(&mut sample)) };
                    if read.is_err() || flags & (MF_SOURCE_READERF_ERROR.0 | MF_SOURCE_READERF_ENDOFSTREAM.0) as u32 != 0 {
                        log::warn!("Cámara detenida ({read:?}, flags {flags:#x})");
                        break;
                    }
                    if let Some(sample) = sample
                        && let Some(frame) = nv12_frame(&sample, size, ColorMatrix::Bt601)
                    {
                        crate::from_system_or((), || on_frame(frame));
                    }
                }
                // SAFETY: apaga la fuente (libera la cámara y su piloto).
                let _ = unsafe { source.Shutdown() };
                alive2.store(false, Ordering::Relaxed);
            })
            .map_err(|e| e.to_string())?;
        Ok(Self { stop, alive, device_id, thread: Some(thread) })
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    pub fn device_id(&self) -> &str {
        &self.device_id
    }
}

impl Drop for CameraStream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_the_smallest_mode_that_reaches_the_canvas() {
        let pick = |modes: &[((u32, u32), f64)]| modes.iter().max_by_key(|(s, f)| score(*s, *f, 1080, 30)).unwrap().0;
        assert_eq!(pick(&[((640, 480), 30.0), ((1920, 1080), 30.0), ((3840, 2160), 30.0)]), (1920, 1080));
        assert_eq!(pick(&[((1920, 1080), 5.0), ((1280, 720), 30.0)]), (1280, 720));
        assert_eq!(pick(&[((640, 480), 30.0), ((1280, 720), 30.0)]), (1280, 720));
    }

    #[test]
    #[ignore = "necesita una cámara"]
    fn first_camera_delivers_nv12() {
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        let _stream = CameraStream::start(None, 720, 30, move |f| { let _ = tx.try_send(f); }).expect("cámara");
        let frame = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("frame");
        assert!(frame.is_planar() && frame.height() >= 360, "{frame:?}");
    }
}
