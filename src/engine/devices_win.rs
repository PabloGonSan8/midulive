//! Dispositivos en Windows: pantallas y ventanas (Windows.Graphics.Capture),
//! sonido del ordenador y micrófonos (WASAPI) y cámaras (Media Foundation).
//! Misma API que la versión de macOS.

use super::audio::{AudioInput, SAMPLE_RATE};
use super::capture::FrameSlot;
use crate::config::VideoSettings;
use parking_lot::Mutex;
use platform::audio::{AudioStream, Source};
use platform::camera::CameraStream;
use platform::capture::{ScreenStream, Target};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Margen compartido para absorber variaciones en la entrega de imagen y sonido.
const CAPTURE_PLAYOUT: Duration = Duration::from_millis(50);

// ---------- Permisos ----------

/// Windows no pide permiso para capturar la pantalla.
pub fn screen_permission() -> bool {
    true
}

pub fn request_screen_permission() -> bool {
    true
}

// ---------- Enumeración ----------

#[derive(Clone, Debug, PartialEq)]
pub struct DisplayInfo {
    pub id: u32,
    pub uuid: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowInfo {
    pub id: u32,
    pub title: String,
    pub app: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShareableContent {
    pub displays: Vec<DisplayInfo>,
    pub windows: Vec<WindowInfo>,
}

pub fn list_shareable() -> ShareableContent {
    ShareableContent {
        displays: platform::cg::monitors()
            .into_iter()
            .map(|m| DisplayInfo { id: m.id, uuid: platform::cg::display_uuid(m.id), width: m.rect.2, height: m.rect.3 })
            .collect(),
        windows: platform::capture::windows()
            .into_iter()
            .map(|w| WindowInfo { id: w.id, title: w.title, app: w.app, width: w.width, height: w.height })
            .collect(),
    }
}

/// Nombre de cada pantalla («DELL U2723QE»…) por id.
pub fn display_names() -> HashMap<u32, String> {
    platform::cg::monitors().into_iter().map(|m| (m.id, m.name)).collect()
}

pub fn main_display_id() -> u32 {
    platform::cg::main_display_id()
}

pub fn list_cameras() -> Vec<DeviceInfo> {
    platform::camera::cameras().into_iter().map(|c| DeviceInfo { id: c.id, name: c.name }).collect()
}

pub fn list_microphones() -> Vec<DeviceInfo> {
    platform::audio::inputs().into_iter().map(|d| DeviceInfo { id: d.id, name: d.name }).collect()
}

pub fn default_microphone() -> Option<DeviceInfo> {
    platform::audio::default_input().map(|d| DeviceInfo { id: d.id, name: d.name })
}

/// Nombre aproximado de un dispositivo que no está conectado, sacado de su id
/// (los de macOS importados: «AppleUSBAudioEngine:Fabricante:Producto:Serie:Canales»).
pub fn name_from_unique_id(id: &str) -> Option<String> {
    let mut parts = id.split(':');
    if parts.next()? != "AppleUSBAudioEngine" {
        return None;
    }
    let product = parts.nth(1)?.trim();
    (!product.is_empty()).then(|| product.to_string())
}

// ---------- Captura de pantalla / ventana / audio del sistema ----------

#[derive(Clone, Debug)]
pub enum ScreenTarget {
    Display { display: super::capture::DisplayRef, cursor: bool },
    Window(u32),
    /// Sólo audio del sistema.
    SystemAudio,
}

/// Una captura abierta: se cierra al soltarla.
enum Opened {
    Screen(ScreenStream),
    Audio(AudioStream),
    Camera(CameraStream),
}

impl Opened {
    fn alive(&self) -> bool {
        match self {
            Opened::Screen(s) => !s.closed(),
            Opened::Audio(a) => a.is_alive(),
            Opened::Camera(c) => c.is_alive(),
        }
    }

    fn device_id(&self) -> String {
        match self {
            Opened::Screen(_) => String::new(),
            Opened::Audio(a) => a.device_id().to_string(),
            Opened::Camera(c) => c.device_id().to_string(),
        }
    }
}

fn frame_interval(fps: u32, active: bool) -> Duration {
    if active { Duration::from_secs_f64(1.0 / f64::from(fps.max(1))) } else { Duration::from_secs(1) }
}

/// Instante del primer frame de un bloque de `frames` muestras que acaba de llegar.
fn audio_deadline(frames: usize) -> Instant {
    let now = Instant::now();
    let duration = Duration::from_secs_f64(frames as f64 / f64::from(SAMPLE_RATE));
    now.checked_sub(duration).unwrap_or(now) + CAPTURE_PLAYOUT
}

fn push_audio(input: &AudioInput, data: &[f32], cancelled: &AtomicBool) {
    if !cancelled.load(Ordering::Relaxed) {
        input.push_interleaved(data, 2, Some(audio_deadline(data.len() / 2)));
    }
}

fn open_screen(
    target: &ScreenTarget,
    slot: &Option<Arc<FrameSlot>>,
    audio: &Option<Arc<AudioInput>>,
    interval: Duration,
    cancelled: &Arc<AtomicBool>,
) -> Result<Opened, String> {
    if let ScreenTarget::SystemAudio = target {
        let (input, cancelled) = (audio.clone().ok_or("sin destino de audio")?, cancelled.clone());
        return AudioStream::start(Source::Loopback, SAMPLE_RATE, move |data| push_audio(&input, data, &cancelled))
            .map(Opened::Audio);
    }
    let (target, cursor) = match target {
        ScreenTarget::Display { display, cursor } => {
            let monitors = platform::cg::monitors();
            // Nunca otra pantalla en lugar de la elegida: si no está, se espera a que vuelva.
            let id = display
                .resolve(monitors.iter().map(|m| m.id), platform::cg::display_uuid)
                .ok_or("pantalla no conectada")?;
            let handle = monitors.iter().find(|m| m.id == id).map(|m| m.handle).ok_or("pantalla no conectada")?;
            (Target::Monitor(handle), *cursor)
        }
        ScreenTarget::Window(id) => {
            if !platform::capture::window_exists(*id) {
                return Err("ventana cerrada".into());
            }
            (Target::Window(*id), false)
        }
        ScreenTarget::SystemAudio => unreachable!(),
    };
    let Some(slot) = slot.clone() else { return Err("sin destino de imagen".into()) };
    let cancelled = cancelled.clone();
    ScreenStream::start(target, cursor, interval, move |frame| {
        if !cancelled.load(Ordering::Relaxed) {
            slot.schedule(Instant::now() + CAPTURE_PLAYOUT, frame);
        }
    })
    .map(Opened::Screen)
}

/// Espera `wait` o hasta que se cancele. `false` si se canceló.
fn sleep_unless(cancelled: &AtomicBool, wait: Duration) -> bool {
    let until = Instant::now() + wait;
    while Instant::now() < until {
        if cancelled.load(Ordering::Relaxed) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    !cancelled.load(Ordering::Relaxed)
}

pub struct ScreenCapture {
    running: Arc<Mutex<Option<Opened>>>,
    cancelled: Arc<AtomicBool>,
}

impl ScreenCapture {
    /// `active`: si alguien usa los frames; sin ellos se captura a 1 fps.
    pub fn start(
        target: ScreenTarget,
        slot: Option<Arc<FrameSlot>>,
        audio: Option<Arc<AudioInput>>,
        video: &VideoSettings,
        active: Option<Arc<AtomicBool>>,
    ) -> Self {
        let running = Arc::new(Mutex::new(None));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (running2, cancelled2) = (running.clone(), cancelled.clone());
        let fps = video.fps.max(1);
        let spawned = std::thread::Builder::new().name("midulive-capture".into()).spawn(move || {
            let (mut warned, mut reopening, mut failed_reopens) = (false, false, 0u32);
            while !cancelled2.load(Ordering::Relaxed) {
                let mut was_active = active.as_ref().is_none_or(|a| a.load(Ordering::Relaxed));
                match open_screen(&target, &slot, &audio, frame_interval(fps, was_active), &cancelled2) {
                    Ok(stream) => {
                        {
                            let mut guard = running2.lock();
                            if cancelled2.load(Ordering::Relaxed) {
                                return;
                            }
                            *guard = Some(stream);
                        }
                        if reopening {
                            log::info!("Captura de {target:?} reabierta");
                        }
                        warned = false;
                        let started_at = Instant::now();
                        // WGC sólo entrega frames cuando algo cambia: no se vigila el
                        // silencio, sólo que el sistema la cierre (ventana o pantalla fuera).
                        while !cancelled2.load(Ordering::Relaxed) {
                            std::thread::sleep(Duration::from_millis(100));
                            if !running2.lock().as_ref().is_some_and(Opened::alive) {
                                log::warn!("La captura de {target:?} se detuvo; se vuelve a abrir");
                                running2.lock().take();
                                break;
                            }
                            let Some(active) = &active else { continue };
                            let now_active = active.load(Ordering::Relaxed);
                            if now_active != was_active {
                                was_active = now_active;
                                if let Some(Opened::Screen(s)) = running2.lock().as_ref() {
                                    s.set_frame_interval(frame_interval(fps, now_active));
                                }
                            }
                        }
                        reopening = true;
                        failed_reopens = if started_at.elapsed() > Duration::from_secs(30) { 0 } else { failed_reopens + 1 };
                        let wait = Duration::from_millis(500 << failed_reopens.min(5)).min(Duration::from_secs(10));
                        if !sleep_unless(&cancelled2, wait) {
                            return;
                        }
                    }
                    Err(e) => {
                        if !warned {
                            warned = true;
                            log::warn!("Origen de captura no disponible todavía ({target:?}: {e}); se reintentará");
                        }
                        if !sleep_unless(&cancelled2, Duration::from_secs(3)) {
                            return;
                        }
                    }
                }
            }
        });
        if let Err(e) = spawned {
            log::error!("No se pudo iniciar el hilo de captura: {e}");
        }
        Self { running, cancelled }
    }
}

impl Drop for ScreenCapture {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.running.lock().take();
    }
}

// ---------- Cámara y micrófono ----------

pub struct AvCapture {
    running: Arc<Mutex<Option<Opened>>>,
    cancelled: Arc<AtomicBool>,
    /// Última muestra recibida (`sys::now_ns`).
    seen: Arc<AtomicU64>,
    /// Cuándo terminó el intento de abrirla, saliera bien o no (0: aún no).
    settled: Arc<AtomicU64>,
    /// Cámara parada a propósito porque nadie usa sus frames.
    paused: Arc<AtomicBool>,
    /// id pedido; None = predeterminado del sistema.
    wanted: Option<String>,
    video: bool,
}

fn connected(video: bool, id: Option<&str>) -> Option<String> {
    if video { platform::camera::connected(id) } else { platform::audio::connected_input(id) }
}

impl AvCapture {
    /// `canvas`: alto y fps del lienzo.
    pub fn camera(device_id: &str, slot: Arc<FrameSlot>, canvas: (u32, u32), active: Arc<AtomicBool>) -> Self {
        let device = Some(device_id.to_string()).filter(|s| !s.is_empty());
        Self::start(true, canvas, device, Some(slot), None, Some(active))
    }

    pub fn microphone(device_id: Option<&str>, input: Arc<AudioInput>) -> Self {
        Self::start(false, (0, 0), device_id.map(str::to_string), None, Some(input), None)
    }

    fn start(
        video: bool,
        (height, fps): (u32, u32),
        device_id: Option<String>,
        slot: Option<Arc<FrameSlot>>,
        audio: Option<Arc<AudioInput>>,
        active: Option<Arc<AtomicBool>>,
    ) -> Self {
        let running = Arc::new(Mutex::new(None));
        let cancelled = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(AtomicU64::new(0));
        let settled = Arc::new(AtomicU64::new(0));
        let paused = Arc::new(AtomicBool::new(false));
        let (running2, cancelled2, seen2, settled2) = (running.clone(), cancelled.clone(), seen.clone(), settled.clone());
        let wanted = device_id.clone();
        let kind = if video { "cámara" } else { "micrófono" };
        let open = move || -> Result<Opened, String> {
            let (seen, cancelled) = (seen2.clone(), cancelled2.clone());
            if video {
                let slot = slot.clone().ok_or("sin destino de imagen")?;
                CameraStream::start(device_id.as_deref(), height, fps, move |frame| {
                    if !cancelled.load(Ordering::Relaxed) {
                        seen.store(super::sys::now_ns(), Ordering::Relaxed);
                        slot.schedule(Instant::now() + CAPTURE_PLAYOUT, frame);
                    }
                })
                .map(Opened::Camera)
            } else {
                let input = audio.clone().ok_or("sin destino de audio")?;
                AudioStream::start(Source::Input(device_id.clone()), SAMPLE_RATE, move |data| {
                    seen.store(super::sys::now_ns(), Ordering::Relaxed);
                    push_audio(&input, data, &cancelled);
                })
                .map(Opened::Audio)
            }
        };
        let (cancelled3, seen3, paused3) = (cancelled.clone(), seen.clone(), paused.clone());
        platform::process::spawn_detached("midulive-av-capture", move || {
            let (cancelled, seen, paused) = (cancelled3, seen3, paused3);
            let opened = open();
            settled2.store(super::sys::now_ns(), Ordering::Relaxed);
            match opened {
                Ok(stream) => {
                    seen.store(super::sys::now_ns(), Ordering::Relaxed);
                    log::info!("Captura de {kind} iniciada");
                    let mut guard = running2.lock();
                    if cancelled.load(Ordering::Relaxed) {
                        return;
                    }
                    *guard = Some(stream);
                }
                Err(e) => {
                    log::warn!("No se pudo preparar la captura de {kind}: {e}");
                    return;
                }
            }
            // Sin nadie que use sus frames durante `CAMERA_IDLE_STOP`, la cámara se
            // para (se apaga su piloto); en cuanto vuelven, se reanuda.
            let Some(active) = active else { return };
            let mut idle_since = None::<Instant>;
            while !cancelled.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(100));
                let in_use = active.load(Ordering::Relaxed);
                if in_use {
                    idle_since = None;
                }
                let since = *idle_since.get_or_insert_with(Instant::now);
                let stopped = paused.load(Ordering::Relaxed);
                if !in_use && !stopped && since.elapsed() >= CAMERA_IDLE_STOP {
                    paused.store(true, Ordering::Relaxed);
                    running2.lock().take();
                    log::info!("Cámara detenida: nadie usa sus frames");
                } else if in_use && stopped {
                    match open() {
                        Ok(stream) => {
                            seen.store(super::sys::now_ns(), Ordering::Relaxed);
                            *running2.lock() = Some(stream);
                            paused.store(false, Ordering::Relaxed);
                            log::info!("Cámara reanudada");
                        }
                        Err(e) => {
                            log::warn!("No se pudo reanudar la cámara: {e}");
                            settled2.store(super::sys::now_ns(), Ordering::Relaxed);
                            paused.store(false, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            }
        });
        Self { running, cancelled, seen, settled, paused, wanted, video }
    }

    /// Hay que reabrir la captura: no se pudo abrir y ya hay un dispositivo,
    /// el abierto se desconectó o dejó de entregar muestras, o el pedido (o,
    /// con `follow_default`, el predeterminado del sistema) es otro.
    pub fn needs_restart(&self, follow_default: bool) -> bool {
        let now = super::sys::now_ns();
        let guard = self.running.lock();
        let Some(running) = guard.as_ref() else {
            if self.paused.load(Ordering::Relaxed) {
                return false;
            }
            let settled = self.settled.load(Ordering::Relaxed);
            let wanted = connected(self.video, self.wanted.as_deref()).is_some();
            // Sin la cámara elegida no se abre otra: sólo cuenta que vuelva la suya.
            let fallback = !(self.video && self.wanted.is_some()) && connected(self.video, None).is_some();
            return settled != 0 && now.saturating_sub(settled) >= REOPEN_AFTER.as_nanos() as u64 && (wanted || fallback);
        };
        if !running.alive() {
            return true;
        }
        let silent = now.saturating_sub(self.seen.load(Ordering::Relaxed));
        if silent >= STALLED_AFTER.as_nanos() as u64 {
            return true;
        }
        let opened = running.device_id();
        let switch = connected(self.video, self.wanted.as_deref()).is_some_and(|id| id != opened);
        switch && (self.wanted.is_some() || follow_default)
    }

    pub fn is_camera(&self) -> bool {
        self.video
    }
}

const REOPEN_AFTER: Duration = Duration::from_secs(3);
const STALLED_AFTER: Duration = Duration::from_secs(3);
const CAMERA_IDLE_STOP: Duration = Duration::from_secs(30);

impl Drop for AvCapture {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        // Cerrar la cámara puede bloquear un momento: en segundo plano.
        if let Some(running) = self.running.lock().take() {
            platform::process::spawn_detached("midulive-av-stop", move || drop(running));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_monitors_with_their_size() {
        let content = list_shareable();
        assert!(content.displays.iter().all(|d| d.width > 0 && d.height > 0 && d.id != 0));
        assert!(content.displays.iter().any(|d| d.id == main_display_id()));
    }
}
