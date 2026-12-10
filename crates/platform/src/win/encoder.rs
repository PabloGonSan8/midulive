//! Codificador de vídeo H.264 / HEVC con Media Foundation.
//!
//! Por hardware usa el MFT del fabricante (NVENC, AMF, Quick Sync), que es
//! asíncrono: pide entrada y avisa de salida con eventos. El de software es el
//! H.264 de Microsoft (síncrono). En ambos casos un hilo propio es dueño del
//! MFT: `encode` sólo encola el frame y la salida llega por el callback, como
//! con VideoToolbox. Entrada NV12 en memoria; salida en Annex B.

use super::cv::{FORMAT_NV12_VIDEO, PixelBuffer};
use super::mf;
use crossbeam_channel::{Receiver, Sender};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Variant::VARIANT;
use windows::core::{GUID, Interface};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Baseline,
    Main,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RateControl {
    /// Bitrate constante.
    Cbr,
    /// Bitrate medio con un pico de `peak` veces la media.
    Average { peak: f64 },
    /// Calidad constante (0.0..=1.0).
    Quality(f32),
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate_bps: u32,
    pub gop_frames: u32,
    pub hevc: bool,
    pub hardware: bool,
    pub profile: Profile,
    pub rate: RateControl,
    pub low_latency: bool,
}

/// Un frame codificado: Annex B, tiempos en unidades de 100 ns.
pub struct Packet {
    pub data: Vec<u8>,
    pub pts: i64,
    pub dts: i64,
    pub keyframe: bool,
}

/// Lo que entrega el codificador: un paquete o un error (HRESULT).
pub type Output = Box<dyn Fn(Result<Packet, i32>) + Send + Sync>;

enum Command {
    Frame { frame: PixelBuffer, pts: i64, duration: i64, keyframe: bool },
    Stop,
}

pub struct Encoder {
    commands: Sender<Command>,
    codec: SendCodec,
    hardware: bool,
    name: String,
    failed: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// `ICodecAPI` del MFT: admite llamadas desde cualquier hilo (MTA).
struct SendCodec(Option<ICodecAPI>);
// SAFETY: los MFT de codificación son objetos de modelo libre.
unsafe impl Send for SendCodec {}
// SAFETY: ver `Send`.
unsafe impl Sync for SendCodec {}

struct SendMft(IMFTransform);
// SAFETY: el MFT pasa al hilo del codificador, que es su único usuario.
unsafe impl Send for SendMft {}

impl SendMft {
    // Un método (no un patrón) para que el cierre capture el envoltorio entero.
    fn into_inner(self) -> IMFTransform {
        self.0
    }
}

fn set(codec: &ICodecAPI, key: &GUID, value: VARIANT) -> bool {
    // SAFETY: clave constante y VARIANT local.
    unsafe { codec.SetValue(key, &value) }.is_ok()
}

fn rate_mode(rate: RateControl) -> u32 {
    match rate {
        RateControl::Cbr => eAVEncCommonRateControlMode_CBR.0 as u32,
        RateControl::Average { .. } => eAVEncCommonRateControlMode_PeakConstrainedVBR.0 as u32,
        RateControl::Quality(_) => eAVEncCommonRateControlMode_Quality.0 as u32,
    }
}

fn apply_bitrate(codec: &ICodecAPI, rate: RateControl, bps: u32) -> bool {
    let ok = set(codec, &CODECAPI_AVEncCommonMeanBitRate, bps.into());
    if let RateControl::Average { peak } = rate {
        set(codec, &CODECAPI_AVEncCommonMaxBitRate, ((f64::from(bps) * peak) as u32).into());
    }
    ok
}

fn configure(mft: &IMFTransform, s: &Settings) -> windows::core::Result<Option<ICodecAPI>> {
    let codec = mft.cast::<ICodecAPI>().ok();
    if let Some(codec) = &codec {
        // Antes de fijar los tipos: algunos MFT sólo lo aceptan entonces.
        set(codec, &CODECAPI_AVEncCommonRateControlMode, rate_mode(s.rate).into());
        match s.rate {
            RateControl::Quality(q) => {
                set(codec, &CODECAPI_AVEncCommonQuality, ((q.clamp(0.0, 1.0) * 100.0) as u32).into());
            }
            rate => {
                apply_bitrate(codec, rate, s.bitrate_bps);
            }
        }
        set(codec, &CODECAPI_AVEncMPVGOPSize, s.gop_frames.into());
        set(codec, &CODECAPI_AVEncMPVDefaultBPictureCount, 0u32.into());
        set(codec, &CODECAPI_AVLowLatencyMode, s.low_latency.into());
        if !s.hevc && s.profile != Profile::Baseline {
            set(codec, &CODECAPI_AVEncH264CABACEnable, true.into());
        }
    }
    let subtype = if s.hevc { MFVideoFormat_HEVC } else { MFVideoFormat_H264 };
    let output = mf::media_type(MFMediaType_Video, subtype)?;
    let input = mf::media_type(MFMediaType_Video, MFVideoFormat_NV12)?;
    let profile = if s.hevc {
        eAVEncH265VProfile_Main_420_8.0 as u32
    } else {
        match s.profile {
            Profile::Baseline => eAVEncH264VProfile_Base.0 as u32,
            Profile::Main => eAVEncH264VProfile_Main.0 as u32,
            Profile::High => eAVEncH264VProfile_High.0 as u32,
        }
    };
    for ty in [&output, &input] {
        mf::set_pair(ty, &MF_MT_FRAME_SIZE, s.width, s.height)?;
        mf::set_pair(ty, &MF_MT_FRAME_RATE, s.fps, 1)?;
        mf::set_pair(ty, &MF_MT_PIXEL_ASPECT_RATIO, 1, 1)?;
        // SAFETY: claves constantes sobre tipos recién creados.
        unsafe {
            ty.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
            ty.SetUINT32(&MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709.0 as u32)?;
            ty.SetUINT32(&MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709.0 as u32)?;
            ty.SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235.0 as u32)?;
        }
    }
    // SAFETY: tipos válidos; los codificadores piden la salida antes que la entrada.
    unsafe {
        output.SetUINT32(&MF_MT_AVG_BITRATE, s.bitrate_bps)?;
        output.SetUINT32(&MF_MT_MPEG2_PROFILE, profile)?;
        mft.SetOutputType(0, &output, 0)?;
        mft.SetInputType(0, &input, 0)?;
    }
    Ok(codec)
}

/// Candidatos para `s`: hardware (si se pide) o el de software de Microsoft.
fn candidates(s: &Settings) -> Vec<IMFActivate> {
    let subtype = if s.hevc { MFVideoFormat_HEVC } else { MFVideoFormat_H264 };
    let flags = if s.hardware { MFT_ENUM_FLAG_HARDWARE } else { MFT_ENUM_FLAG_SYNCMFT };
    mf::find(MFT_CATEGORY_VIDEO_ENCODER, Some(MFVideoFormat_NV12), Some(subtype), flags)
}

impl Encoder {
    pub fn new(s: &Settings, output: Output) -> Result<Self, String> {
        if s.width == 0 || s.height == 0 || s.width % 2 != 0 || s.height % 2 != 0 {
            return Err(format!("tamaño no válido {}×{}", s.width, s.height));
        }
        let mut last_error = String::from("no hay codificador");
        for activate in candidates(s) {
            let name = mf::friendly_name(&activate);
            let opened = (|| -> windows::core::Result<(IMFTransform, Option<ICodecAPI>, bool)> {
                let mft: IMFTransform = mf::activate(&activate)?;
                // SAFETY: atributos del MFT; los asíncronos hay que desbloquearlos antes de usarlos.
                let is_async = unsafe {
                    let attributes = mft.GetAttributes()?;
                    let is_async = attributes.GetUINT32(&MF_TRANSFORM_ASYNC).unwrap_or(0) != 0;
                    if is_async {
                        attributes.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1)?;
                    }
                    let _ = attributes.SetUINT32(&MF_LOW_LATENCY, u32::from(s.low_latency));
                    is_async
                };
                let codec = configure(&mft, s)?;
                // SAFETY: mensajes sin datos.
                unsafe {
                    mft.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)?;
                    mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)?;
                }
                Ok((mft, codec, is_async))
            })();
            let (mft, codec, is_async) = match opened {
                Ok(v) => v,
                Err(e) => {
                    log::warn!("Codificador «{name}»: {e}");
                    last_error = format!("{name}: {e}");
                    continue;
                }
            };
            let (tx, rx) = crossbeam_channel::bounded(8);
            let failed = Arc::new(AtomicBool::new(false));
            let (mft, failed2, s2) = (SendMft(mft), failed.clone(), s.clone());
            let thread = std::thread::Builder::new()
                .name("midulive-encoder".into())
                .spawn(move || {
                    crate::com();
                    let mft = mft.into_inner();
                    let codec = mft.cast::<ICodecAPI>().ok();
                    let result = if is_async { run_async(&mft, codec.as_ref(), &rx, &output) } else { run_sync(&mft, codec.as_ref(), &s2, &rx, &output) };
                    if let Err(e) = result {
                        log::warn!("Codificador de vídeo detenido: {e}");
                        failed2.store(true, Ordering::Relaxed);
                        output(Err(e.code().0));
                    }
                })
                .map_err(|e| e.to_string())?;
            log::info!("Codificador de vídeo: {name} ({})", if s.hardware { "hardware" } else { "software" });
            return Ok(Self { commands: tx, codec: SendCodec(codec), hardware: s.hardware, name, failed, thread: Some(thread) });
        }
        Err(last_error)
    }

    pub fn is_hardware(&self) -> bool {
        self.hardware
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// La sesión ha dejado de funcionar.
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    /// Encola un frame NV12 (rango vídeo). Error si el codificador ya no acepta más.
    pub fn encode(&self, frame: &PixelBuffer, pts: i64, duration: i64, keyframe: bool) -> Result<(), i32> {
        if self.failed() {
            return Err(MF_E_INVALIDREQUEST.0);
        }
        if frame.pixel_format() != FORMAT_NV12_VIDEO {
            return Err(MF_E_INVALIDMEDIATYPE.0);
        }
        let command = Command::Frame { frame: frame.clone(), pts, duration, keyframe };
        // Si el hilo no da abasto se descarta en vez de bloquear la composición.
        self.commands.try_send(command).map_err(|_| MF_E_NOTACCEPTING.0)
    }

    /// Cambia el bitrate en marcha.
    pub fn set_bitrate(&self, bps: u32, rate: RateControl) -> bool {
        self.codec.0.as_ref().is_some_and(|codec| apply_bitrate(codec, rate, bps))
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Copia un frame NV12 en una muestra de MF (filas compactas, como espera el MFT).
fn input_sample(frame: &PixelBuffer, pts: i64, duration: i64) -> windows::core::Result<IMFSample> {
    let (w, h) = (frame.width(), frame.height());
    let mut bytes = Vec::with_capacity(w * h * 3 / 2);
    let lock = frame.lock_read().ok_or_else(|| windows::core::Error::from(MF_E_INVALIDREQUEST))?;
    for index in 0..2 {
        let Some(plane) = lock.plane(index) else { continue };
        let row = if index == 0 { w } else { w.div_ceil(2) * 2 };
        for y in 0..plane.height {
            bytes.extend_from_slice(plane.row(y, row));
        }
    }
    mf::sample(&bytes, pts, duration)
}

fn force_keyframe(codec: Option<&ICodecAPI>) {
    if let Some(codec) = codec {
        set(codec, &CODECAPI_AVEncVideoForceKeyFrame, 1u32.into());
    }
}

fn deliver(sample: &IMFSample, output: &Output) -> windows::core::Result<()> {
    let data = mf::sample_bytes(sample)?;
    // SAFETY: atributos de una muestra válida.
    let (pts, dts, keyframe) = unsafe {
        let pts = sample.GetSampleTime()?;
        let dts = sample.GetUINT64(&MFSampleExtension_DecodeTimestamp).map_or(pts, |d| d as i64);
        let key = sample.GetUINT32(&MFSampleExtension_CleanPoint).unwrap_or(0) != 0;
        (pts, dts, key)
    };
    if !data.is_empty() {
        output(Ok(Packet { data, pts, dts, keyframe }));
    }
    Ok(())
}

fn run_sync(mft: &IMFTransform, codec: Option<&ICodecAPI>, s: &Settings, rx: &Receiver<Command>, output: &Output) -> windows::core::Result<()> {
    let size = mf::output_size(mft)?.map(|n| n.max(s.width * s.height * 2));
    while let Ok(Command::Frame { frame, pts, duration, keyframe }) = rx.recv() {
        if keyframe {
            force_keyframe(codec);
        }
        let sample = input_sample(&frame, pts, duration)?;
        // SAFETY: muestra válida.
        unsafe { mft.ProcessInput(0, &sample, 0)? };
        while let Some(out) = mf::process_output(mft, size)? {
            deliver(&out, output)?;
        }
    }
    Ok(())
}

fn run_async(mft: &IMFTransform, codec: Option<&ICodecAPI>, rx: &Receiver<Command>, output: &Output) -> windows::core::Result<()> {
    let events: IMFMediaEventGenerator = mft.cast()?;
    let mut draining = false;
    loop {
        // SAFETY: espera bloqueante al siguiente evento del MFT.
        let event = unsafe { events.GetEvent(MEDIA_EVENT_GENERATOR_GET_EVENT_FLAGS(0))? };
        // SAFETY: evento válido.
        let kind = unsafe { event.GetType()? };
        if kind == METransformNeedInput.0 as u32 {
            if draining {
                continue;
            }
            match rx.recv() {
                Ok(Command::Frame { frame, pts, duration, keyframe }) => {
                    if keyframe {
                        force_keyframe(codec);
                    }
                    let sample = input_sample(&frame, pts, duration)?;
                    // SAFETY: muestra válida, pedida por el MFT.
                    unsafe { mft.ProcessInput(0, &sample, 0)? };
                }
                Ok(Command::Stop) | Err(_) => {
                    draining = true;
                    // SAFETY: mensaje sin datos; vacía lo pendiente y avisa al acabar.
                    unsafe { mft.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0)? };
                }
            }
        } else if kind == METransformHaveOutput.0 as u32 {
            // Los MFT de hardware reservan sus propias muestras.
            if let Some(out) = mf::process_output(mft, None)? {
                deliver(&out, output)?;
            }
        } else if kind == METransformDrainComplete.0 as u32 {
            return Ok(());
        }
    }
}

/// Hay algún codificador por hardware para H.264 (o HEVC).
pub fn hardware_available(hevc: bool) -> bool {
    let probe = Settings {
        width: 64, height: 64, fps: 30, bitrate_bps: 1_000_000, gop_frames: 60, hevc, hardware: true,
        profile: Profile::High, rate: RateControl::Cbr, low_latency: true,
    };
    !candidates(&probe).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::{BufferPool, ColorMatrix};

    fn encode(hardware: bool, hevc: bool) -> Option<Vec<Packet>> {
        let settings = Settings {
            width: 320, height: 180, fps: 30, bitrate_bps: 800_000, gop_frames: 30, hevc, hardware,
            profile: Profile::High, rate: RateControl::Cbr, low_latency: true,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let tx = std::sync::Mutex::new(tx);
        let encoder = Encoder::new(&settings, Box::new(move |p| { let _ = tx.lock().unwrap().send(p); })).ok()?;
        let pool = BufferPool::new(320, 180, FORMAT_NV12_VIDEO, ColorMatrix::Bt709).unwrap();
        for i in 0..10i64 {
            let mut frame = pool.next_mut().unwrap();
            frame.lock().unwrap().plane_mut(0).unwrap().data.fill((i * 20) as u8);
            let frame = frame.into_shared();
            while encoder.encode(&frame, i * 333_333, 333_333, i == 5).is_err() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        drop(encoder);
        Some(rx.into_iter().map(|p| p.expect("paquete")).collect())
    }

    #[test]
    fn software_h264_emits_annex_b_with_keyframes() {
        let packets = encode(false, false).expect("H.264 de software");
        assert!(packets.len() >= 9, "{}", packets.len());
        assert!(packets[0].keyframe && (packets[0].data.starts_with(&[0, 0, 0, 1]) || packets[0].data.starts_with(&[0, 0, 1])));
        assert!(packets.windows(2).all(|w| w[0].dts < w[1].dts));
    }

    #[test]
    fn hardware_h264_when_present() {
        if !hardware_available(false) {
            eprintln!("sin codificador H.264 por hardware");
            return;
        }
        let packets = encode(true, false).expect("H.264 por hardware");
        assert!(packets.len() >= 9 && packets[0].keyframe, "{}", packets.len());
    }
}
