//! Codificador de vídeo con Media Foundation (H.264 / HEVC, hardware o software).
//! Misma API que el de VideoToolbox: los paquetes salen en formato FLV
//! (AVCC / HVCC con su registro de configuración) por el mismo `PacketSink`.

use super::flv::{self, MediaPacket};
use super::sys::{BufferPool, ColorMatrix, PixelBuffer};
use crate::config::{EncoderKind, H264Profile, RateControl};
use anyhow::{Result, bail};
use parking_lot::Mutex;
use platform::cv::FORMAT_NV12_VIDEO;
use platform::encoder::{self as mf, Encoder, Packet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU32, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct VideoEncoderConfig {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate_kbps: u32,
    pub keyframe_sec: u32,
    pub kind: EncoderKind,
    pub profile: H264Profile,
    pub rate_control: RateControl,
    /// `true` en directo (baja latencia); `false` en grabación local (más margen de calidad).
    pub real_time: bool,
    /// Calidad constante (0.0..=1.0) en VideoToolbox: cuando se indica, reemplaza
    /// CBR/ABR para mantener un QP bajo constante incluso en pantallas estáticas.
    pub quality: Option<f32>,
}

pub type PacketSink = Box<dyn Fn(MediaPacket) + Send + Sync>;

/// Para qué hace falta un keyframe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyframeNeed {
    /// Un destino o una grabación empieza (o se resincroniza): en el siguiente frame.
    Now,
    /// Un destino descartó frames por congestión. Basta el siguiente GOP: un
    /// keyframe forzado lo pagarían en calidad todos los destinos del codificador.
    Recovery,
}

/// Pide un keyframe en la pista indicada (`None`: todas).
pub type KeyframeRequester = Arc<dyn Fn(Option<u8>, KeyframeNeed) + Send + Sync>;

/// Momento del lienzo de un frame. Los GOP se cuentan en ticks del lienzo,
/// así todas las calidades de un lienzo ponen el keyframe en el mismo frame
/// (Twitch Enhanced las corta a la vez para cambiar de calidad).
#[derive(Clone, Copy, Debug)]
pub struct FrameTick {
    /// Tick del lienzo desde que empezó la codificación.
    pub index: u64,
    /// Ticks por segundo del lienzo.
    pub fps: u32,
    /// Un GOP sólo empieza en ticks múltiplos de este valor: los que reciben
    /// todos los codificadores del lienzo (mcm de sus divisores).
    pub align: u64,
}

/// Una petición de recuperación sólo adelanta el keyframe si el siguiente GOP
/// tardaría más que esto (intervalos de keyframe largos).
const RECOVERY_MAX_WAIT_SEC: u64 = 3;
/// Sin GOP previo.
const NO_GOP: u64 = u64::MAX;

/// Cuándo va cada keyframe. Las calidades de Twitch Enhanced comparten uno: el
/// primer codificador que pasa por un tick decide por todos. Si no, una
/// petición que llega mientras se codifica un tick (desde el hilo de un
/// destino) caería en ese tick en unas calidades y en el siguiente en otras.
pub struct KeyframeClock(Mutex<ClockState>);

struct ClockState {
    now: bool,
    recovery: bool,
    /// GOP (tick / ticks por GOP) del último keyframe programado.
    last_gop: u64,
    last_key_tick: u64,
    /// Último tick decidido y si llevaba keyframe.
    decided: Option<(u64, bool)>,
}

impl KeyframeClock {
    pub fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(ClockState {
            now: true,
            recovery: false,
            last_gop: NO_GOP,
            last_key_tick: NO_GOP,
            decided: None,
        })))
    }

    fn request(&self, need: KeyframeNeed) {
        let mut state = self.0.lock();
        match need {
            KeyframeNeed::Now => state.now = true,
            KeyframeNeed::Recovery => state.recovery = true,
        }
    }

    /// ¿Va un keyframe en este tick? Al empezar cada GOP, cuando se pidió uno
    /// para ya o cuando una recuperación esperaría demasiado al siguiente GOP.
    fn decide(&self, tick: FrameTick, keyframe_sec: u32) -> bool {
        let mut state = self.0.lock();
        if let Some((index, keyframe)) = state.decided
            && index == tick.index
        {
            return keyframe;
        }
        if !tick.index.is_multiple_of(tick.align.max(1)) {
            return false;
        }
        let fps = u64::from(tick.fps.max(1));
        let gop_ticks = (fps * u64::from(keyframe_sec.clamp(1, 10))).max(1);
        let gop = tick.index / gop_ticks;
        let scheduled = std::mem::replace(&mut state.last_gop, gop) != gop;
        let now = std::mem::take(&mut state.now);
        let recovery = state.recovery && {
            let max_wait = RECOVERY_MAX_WAIT_SEC * fps;
            let until_next = gop_ticks - tick.index % gop_ticks;
            let last = state.last_key_tick;
            until_next > max_wait && (last == NO_GOP || tick.index.saturating_sub(last) >= max_wait)
        };
        let keyframe = scheduled || now || recovery;
        if keyframe {
            state.recovery = false;
            state.last_key_tick = tick.index;
        }
        state.decided = Some((tick.index, keyframe));
        keyframe
    }
}

/// Lo que comparte la salida del codificador con `VideoEncoder`.
struct CallbackCtx {
    sink: PacketSink,
    hevc: bool,
    track: u8,
    last_config: Mutex<Vec<u8>>,
    encoded: AtomicU64,
    failed: AtomicU64,
    /// Sesión vigente: lo que entregue una sesión ya sustituida se descarta.
    generation: AtomicU64,
    /// Última vez (`sys::now_ns`) que la sesión vigente entregó algo.
    last_output_ns: AtomicU64,
}

struct Shared {
    encoder: Mutex<Arc<Encoder>>,
    keyframes: Arc<KeyframeClock>,
    rejected: AtomicU32,
    rebuilding: AtomicBool,
    last_rebuild: Mutex<Option<Instant>>,
    rebuilds: AtomicU64,
    hardware: AtomicBool,
    last_submit_ns: AtomicU64,
    stall_from_ns: AtomicU64,
}

pub struct VideoEncoder {
    shared: Arc<Shared>,
    cfg: VideoEncoderConfig,
    ctx: Arc<CallbackCtx>,
    bitrate_kbps: AtomicU32,
}

const REBUILD_COOLDOWN: Duration = Duration::from_secs(2);
const OUTPUT_STALL_NS: u64 = 3_000_000_000;

fn stall_reference(now: u64, previous: u64, from: u64) -> u64 {
    if now.saturating_sub(previous) > OUTPUT_STALL_NS / 2 { now } else { from }
}

fn rate_control(cfg: &VideoEncoderConfig) -> mf::RateControl {
    if let Some(q) = cfg.quality {
        return mf::RateControl::Quality(q);
    }
    match (cfg.rate_control, cfg.real_time) {
        (RateControl::Cbr, _) => mf::RateControl::Cbr,
        (RateControl::Abr, true) => mf::RateControl::Average { peak: 1.5 },
        (RateControl::Abr, false) => mf::RateControl::Average { peak: 2.0 },
    }
}

fn settings(cfg: &VideoEncoderConfig, kbps: u32) -> mf::Settings {
    let fps = cfg.fps.clamp(1, 1000);
    mf::Settings {
        width: cfg.width & !1,
        height: cfg.height & !1,
        fps,
        bitrate_bps: (u64::from(kbps.clamp(100, 500_000)) * 1000).min(u32::MAX as u64) as u32,
        // El codificador sólo pone uno por su cuenta si pasa un segundo más sin
        // ninguno: los keyframes los decide `KeyframeClock` en ticks del lienzo.
        gop_frames: fps * (cfg.keyframe_sec.clamp(1, 10) + 1),
        hevc: cfg.kind.is_hevc(),
        hardware: cfg.kind != EncoderKind::H264Software,
        profile: match cfg.profile {
            H264Profile::Baseline => mf::Profile::Baseline,
            H264Profile::Main => mf::Profile::Main,
            H264Profile::High => mf::Profile::High,
        },
        rate: rate_control(cfg),
        low_latency: cfg.real_time,
    }
}

fn open_session(cfg: &VideoEncoderConfig, kbps: u32, ctx: &Arc<CallbackCtx>) -> Result<(Encoder, u64)> {
    let generation = ctx.generation.load(Ordering::Acquire) + 1;
    let callback = ctx.clone();
    let output = Box::new(move |packet: std::result::Result<Packet, i32>| on_output(&callback, generation, packet));
    match Encoder::new(&settings(cfg, kbps), output) {
        Ok(encoder) => Ok((encoder, generation)),
        Err(e) => bail!(
            "{}",
            trf!(
                "No se pudo crear el codificador {} (Media Foundation: {e})",
                "Could not create the {} encoder (Media Foundation: {e})",
                cfg.kind.label()
            )
        ),
    }
}

fn install(shared: &Shared, ctx: &CallbackCtx, (encoder, generation): (Encoder, u64)) -> Arc<Encoder> {
    let mut current = shared.encoder.lock();
    shared.hardware.store(encoder.is_hardware(), Ordering::Relaxed);
    shared.stall_from_ns.store(super::sys::now_ns(), Ordering::Relaxed);
    ctx.generation.store(generation, Ordering::Release);
    shared.rejected.store(0, Ordering::Relaxed);
    shared.keyframes.request(KeyframeNeed::Now);
    std::mem::replace(&mut *current, Arc::new(encoder))
}

impl VideoEncoder {
    pub fn new(cfg: &VideoEncoderConfig, sink: PacketSink) -> Result<Self> {
        Self::new_track(cfg, 0, (cfg.width, cfg.height), sink)
    }

    /// Acepta frames de cualquier tamaño: se escalan al de la sesión.
    pub fn new_track(cfg: &VideoEncoderConfig, track: u8, input_size: (u32, u32), sink: PacketSink) -> Result<Self> {
        Self::new_in_group(cfg, track, input_size, sink, KeyframeClock::new())
    }

    pub fn new_in_group(
        cfg: &VideoEncoderConfig,
        track: u8,
        _input_size: (u32, u32),
        sink: PacketSink,
        keyframes: Arc<KeyframeClock>,
    ) -> Result<Self> {
        let ctx = Arc::new(CallbackCtx {
            sink,
            hevc: cfg.kind.is_hevc(),
            track,
            last_config: Mutex::new(Vec::new()),
            encoded: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            last_output_ns: AtomicU64::new(0),
        });
        let kbps = cfg.bitrate_kbps.max(100);
        let (encoder, generation) = open_session(cfg, kbps, &ctx)?;
        ctx.generation.store(generation, Ordering::Release);
        let hardware = AtomicBool::new(encoder.is_hardware());
        Ok(Self {
            shared: Arc::new(Shared {
                encoder: Mutex::new(Arc::new(encoder)),
                keyframes,
                rejected: AtomicU32::new(0),
                rebuilding: AtomicBool::new(false),
                last_rebuild: Mutex::new(None),
                rebuilds: AtomicU64::new(0),
                hardware,
                last_submit_ns: AtomicU64::new(0),
                stall_from_ns: AtomicU64::new(super::sys::now_ns()),
            }),
            cfg: cfg.clone(),
            ctx,
            bitrate_kbps: AtomicU32::new(kbps),
        })
    }

    pub fn hardware(&self) -> Option<bool> {
        Some(self.shared.hardware.load(Ordering::Relaxed))
    }

    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps.load(Ordering::Relaxed)
    }

    pub fn set_bitrate(&self, kbps: u32) -> bool {
        let kbps = kbps.clamp(100, 500_000);
        let encoder = self.shared.encoder.lock().clone();
        let ok = encoder.set_bitrate(kbps * 1000, rate_control(&self.cfg));
        if ok {
            self.bitrate_kbps.store(kbps, Ordering::Relaxed);
        }
        ok
    }

    pub fn request(&self, need: KeyframeNeed) {
        self.shared.keyframes.request(need);
    }

    fn keyframe_at(&self, tick: FrameTick) -> bool {
        self.shared.keyframes.decide(tick, self.cfg.keyframe_sec)
    }

    #[cfg(test)]
    pub fn encode(&self, frame: &PixelBuffer, pts_ms: u64, duration_ms: u64) -> bool {
        let fps = self.cfg.fps.max(1);
        let tick = FrameTick { index: pts_ms * u64::from(fps) / 1000, fps, align: 1 };
        self.encode_at(frame, pts_ms, duration_ms, tick)
    }

    pub fn encode_at(&self, frame: &PixelBuffer, pts_ms: u64, duration_ms: u64, tick: FrameTick) -> bool {
        let shared = &self.shared;
        let keyframe = self.keyframe_at(tick);
        let (w, h) = (self.cfg.width & !1, self.cfg.height & !1);
        let scaled;
        let frame = if (frame.width() as u32, frame.height() as u32) == (w, h) {
            frame
        } else {
            match scale_nv12(frame, w, h) {
                Some(f) => {
                    scaled = f;
                    &scaled
                }
                None => return false,
            }
        };
        let encoder = shared.encoder.lock().clone();
        let result = encoder.encode(frame, pts_ms as i64 * 10_000, duration_ms as i64 * 10_000, keyframe);
        let stalled = result.is_ok() && self.output_stalled();
        let rejected = if result.is_ok() {
            shared.rejected.store(0, Ordering::Relaxed);
            0
        } else {
            if keyframe {
                shared.keyframes.request(KeyframeNeed::Now);
            }
            self.ctx.failed.fetch_add(1, Ordering::Relaxed);
            shared.rejected.fetch_add(1, Ordering::Relaxed) + 1
        };
        let lost = if encoder.failed() {
            Some("la sesión de Media Foundation falló".to_string())
        } else if stalled {
            Some(format!("sin salida en {} s", OUTPUT_STALL_NS / 1_000_000_000))
        } else {
            (rejected >= self.cfg.fps.max(10)).then(|| format!("{rejected} envíos rechazados"))
        };
        if let Some(reason) = lost {
            self.recover(reason);
        }
        result.is_ok()
    }

    fn output_stalled(&self) -> bool {
        let shared = &self.shared;
        let now = super::sys::now_ns();
        let previous = shared.last_submit_ns.swap(now, Ordering::Relaxed);
        let from = stall_reference(now, previous, shared.stall_from_ns.load(Ordering::Relaxed));
        shared.stall_from_ns.store(from, Ordering::Relaxed);
        now.saturating_sub(from.max(self.ctx.last_output_ns.load(Ordering::Relaxed))) > OUTPUT_STALL_NS
    }

    /// Sustituye la sesión por otra igual, creada en otro hilo.
    fn recover(&self, reason: String) {
        let shared = &self.shared;
        {
            let mut last = shared.last_rebuild.lock();
            let now = Instant::now();
            if last.is_some_and(|t| now.saturating_duration_since(t) < REBUILD_COOLDOWN) {
                return;
            }
            if shared.rebuilding.swap(true, Ordering::AcqRel) {
                return;
            }
            *last = Some(now);
        }
        let (w, h) = (self.cfg.width, self.cfg.height);
        log::warn!("Codificador {} {w}×{h} sin respuesta ({reason}): se recrea la sesión", self.cfg.kind.label());
        let (shared, ctx, cfg) = (self.shared.clone(), self.ctx.clone(), self.cfg.clone());
        let kbps = self.bitrate_kbps();
        let rebuild = move || {
            platform::process::set_thread_qos(platform::process::ThreadQos::UserInitiated);
            match open_session(&cfg, kbps, &ctx) {
                Ok(opened) => {
                    let old = install(&shared, &ctx, opened);
                    shared.rebuilds.fetch_add(1, Ordering::Relaxed);
                    log::info!("Codificador {w}×{h} recreado");
                    *shared.last_rebuild.lock() = Some(Instant::now());
                    shared.rebuilding.store(false, Ordering::Release);
                    drop(old);
                }
                Err(e) => {
                    log::error!("No se pudo recrear el codificador {w}×{h}: {e:#}");
                    *shared.last_rebuild.lock() = Some(Instant::now());
                    shared.rebuilding.store(false, Ordering::Release);
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name("midulive-mf-rebuild".into()).spawn(rebuild) {
            log::error!("No se pudo lanzar la recreación del codificador: {e}");
            self.shared.rebuilding.store(false, Ordering::Release);
        }
    }

    pub fn frames_encoded(&self) -> u64 {
        self.ctx.encoded.load(Ordering::Relaxed)
    }

    pub fn frames_failed(&self) -> u64 {
        self.ctx.failed.load(Ordering::Relaxed)
    }
}

/// Cada paquete de la sesión: Annex B → AVCC/HVCC, con su registro de
/// configuración delante de cada keyframe que lo cambie.
fn on_output(ctx: &CallbackCtx, generation: u64, packet: std::result::Result<Packet, i32>) {
    if ctx.generation.load(Ordering::Acquire) != generation {
        return;
    }
    ctx.last_output_ns.store(super::sys::now_ns(), Ordering::Relaxed);
    let Ok(packet) = packet else {
        ctx.failed.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let nalus = annex_b_units(&packet.data);
    let pts_ms = packet.pts / 10_000;
    let dts_ms = packet.dts / 10_000;
    let ts_ms = dts_ms.max(0) as u32;
    let keyframe = packet.keyframe || nalus.iter().any(|n| is_idr(n, ctx.hevc));
    if keyframe && let Some(config) = config_record(&nalus, ctx.hevc) {
        let mut last = ctx.last_config.lock();
        if *last != config {
            let mut header = flv::video_sequence_header_track(&config, ctx.hevc, ctx.track);
            header.ts_ms = ts_ms;
            (ctx.sink)(header);
            *last = config;
        }
    }
    // Los parámetros van en el registro; en los frames, sólo las unidades de vídeo.
    let frame: Vec<&[u8]> = nalus.into_iter().filter(|n| !is_parameter_set(n, ctx.hevc)).collect();
    let len: usize = frame.iter().map(|n| n.len() + 4).sum();
    if len == 0 {
        return;
    }
    let cts = (pts_ms - dts_ms).clamp(0, 10_000) as i32;
    let packet = flv::video_frame_track(len, keyframe, ts_ms, cts, ctx.hevc, ctx.track, |body| {
        for nalu in &frame {
            body.extend_from_slice(&(nalu.len() as u32).to_be_bytes());
            body.extend_from_slice(nalu);
        }
        true
    });
    if let Some(packet) = packet {
        ctx.encoded.fetch_add(1, Ordering::Relaxed);
        (ctx.sink)(packet);
    }
}

// ---------- Annex B, AVCC y HVCC ----------

/// Unidades NAL de un flujo Annex B (sin los códigos de inicio).
fn annex_b_units(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    starts
        .iter()
        .enumerate()
        .map(|(k, &begin)| {
            let mut end = starts.get(k + 1).map_or(data.len(), |&next| next - 3);
            // El cero de un código de inicio de 4 bytes es del siguiente.
            while end > begin && data[end - 1] == 0 {
                end -= 1;
            }
            &data[begin..end]
        })
        .filter(|n| !n.is_empty())
        .collect()
}

fn nal_type(nalu: &[u8], hevc: bool) -> u8 {
    let first = nalu.first().copied().unwrap_or(0);
    if hevc { (first >> 1) & 0x3F } else { first & 0x1F }
}

fn is_parameter_set(nalu: &[u8], hevc: bool) -> bool {
    let t = nal_type(nalu, hevc);
    if hevc { (32..=34).contains(&t) } else { t == 7 || t == 8 }
}

fn is_idr(nalu: &[u8], hevc: bool) -> bool {
    let t = nal_type(nalu, hevc);
    if hevc { (16..=21).contains(&t) } else { t == 5 }
}

/// RBSP sin los bytes de prevención de emulación (00 00 03).
fn rbsp(nalu: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nalu.len());
    let mut zeros = 0;
    for &b in nalu {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// `AVCDecoderConfigurationRecord` o `HEVCDecoderConfigurationRecord`.
fn config_record(nalus: &[&[u8]], hevc: bool) -> Option<Vec<u8>> {
    let find = |t: u8| nalus.iter().copied().find(|n| nal_type(n, hevc) == t);
    if !hevc {
        let (sps, pps) = (find(7)?, find(8)?);
        if sps.len() < 4 {
            return None;
        }
        let mut out = vec![1, sps[1], sps[2], sps[3], 0xFF, 0xE1];
        out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        out.extend_from_slice(sps);
        out.push(1);
        out.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        out.extend_from_slice(pps);
        if matches!(sps[1], 100 | 110 | 122 | 144) {
            // 4:2:0 a 8 bits, sin extensiones de SPS.
            out.extend_from_slice(&[0xFD, 0xF8, 0xF8, 0x00]);
        }
        return Some(out);
    }
    let (vps, sps, pps) = (find(32)?, find(33)?, find(34)?);
    // profile_tier_level empieza tras la cabecera NAL (2 bytes) y 1 byte de campos.
    let ptl = rbsp(sps);
    let ptl = ptl.get(3..15)?;
    let mut out = vec![1];
    out.extend_from_slice(ptl); // espacio/tier/perfil, compatibilidad (4), restricciones (6), nivel
    out.extend_from_slice(&[0xF0, 0x00, 0xFC, 0xFD, 0xF8, 0xF8, 0x00, 0x00, 0x0F, 3]);
    for (t, nalu) in [(32u8, vps), (33, sps), (34, pps)] {
        out.push(0x80 | t);
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&(nalu.len() as u16).to_be_bytes());
        out.extend_from_slice(nalu);
    }
    Some(out)
}

/// Escala un frame NV12 a `w`×`h`: bilineal, o la media de cada bloque al reducir más de 2×.
// ponytail: en CPU; escalar en la GPU (compositor) si las calidades de Twitch Enhanced pesan.
fn scale_nv12(frame: &PixelBuffer, w: u32, h: u32) -> Option<PixelBuffer> {
    let pool = BufferPool::new(w, h, FORMAT_NV12_VIDEO, ColorMatrix::Bt709)?;
    let mut out = pool.next_mut()?;
    let src = frame.lock_read()?;
    {
        let mut dst = out.lock()?;
        for (index, bpp) in [(0usize, 1usize), (1, 2)] {
            let Some(s) = src.plane(index) else { return None };
            let Some(d) = dst.plane_mut(index) else { return None };
            let (sw, sh, dw, dh) = (s.width, s.height, d.width, d.height);
            let (fx, fy) = (sw as f32 / dw.max(1) as f32, sh as f32 / dh.max(1) as f32);
            let (bx, by) = (fx.floor().max(1.0) as usize, fy.floor().max(1.0) as usize);
            let px = |xx: usize, yy: usize, c: usize| f32::from(s.data[yy.min(sh - 1) * s.stride + xx.min(sw - 1) * bpp + c]);
            for y in 0..dh {
                let sy = ((y as f32 + 0.5) * fy - 0.5).max(0.0);
                for x in 0..dw {
                    let sx = ((x as f32 + 0.5) * fx - 0.5).max(0.0);
                    for c in 0..bpp {
                        let value = if bx > 1 || by > 1 {
                            let (x0, y0) = ((x as f32 * fx) as usize, (y as f32 * fy) as usize);
                            let mut sum = 0.0;
                            for j in 0..by {
                                for i in 0..bx {
                                    sum += px(x0 + i, y0 + j, c);
                                }
                            }
                            sum / (bx * by) as f32
                        } else {
                            let (x0, y0) = (sx as usize, sy as usize);
                            let (ax, ay) = (sx - x0 as f32, sy - y0 as f32);
                            let top = px(x0, y0, c) * (1.0 - ax) + px(x0 + 1, y0, c) * ax;
                            let bottom = px(x0, y0 + 1, c) * (1.0 - ax) + px(x0 + 1, y0 + 1, c) * ax;
                            top * (1.0 - ay) + bottom * ay
                        };
                        d.data[y * d.stride + x * bpp + c] = value.round() as u8;
                    }
                }
            }
        }
    }
    drop(src);
    Some(out.into_shared())
}

#[cfg(test)]
mod format_tests {
    use super::*;

    #[test]
    fn splits_annex_b_and_builds_avcc() {
        let sps = [0x67, 0x64, 0x00, 0x1F, 0xAC];
        let pps = [0x68, 0xEE, 0x3C, 0x80];
        let idr = [0x65, 0x88, 0x84, 0x00, 0x10];
        let mut stream = vec![0, 0, 0, 1];
        stream.extend_from_slice(&sps);
        stream.extend_from_slice(&[0, 0, 1]);
        stream.extend_from_slice(&pps);
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(&idr);
        let units = annex_b_units(&stream);
        assert_eq!(units, [&sps[..], &pps[..], &idr[..]]);
        assert!(is_idr(units[2], false) && is_parameter_set(units[0], false));
        let avcc = config_record(&units, false).unwrap();
        assert_eq!(&avcc[..6], &[1, 0x64, 0x00, 0x1F, 0xFF, 0xE1]);
        assert_eq!(&avcc[avcc.len() - 4..], &[0xFD, 0xF8, 0xF8, 0x00]);
    }

    #[test]
    fn removes_emulation_prevention() {
        assert_eq!(rbsp(&[0, 0, 3, 1, 0, 0, 3]), [0, 0, 1, 0, 0]);
    }

    #[test]
    fn scales_nv12_keeping_flat_color() {
        let pool = BufferPool::new(64, 32, FORMAT_NV12_VIDEO, ColorMatrix::Bt709).unwrap();
        let mut f = pool.next_mut().unwrap();
        {
            let mut lock = f.lock().unwrap();
            lock.plane_mut(0).unwrap().data.fill(100);
            lock.plane_mut(1).unwrap().data.fill(128);
        }
        let out = scale_nv12(&f.into_shared(), 20, 10).unwrap();
        let lock = out.lock_read().unwrap();
        assert!(lock.plane(0).unwrap().row(5, 20).iter().all(|&v| v == 100));
    }

    #[test]
    fn encodes_flv_packets_with_a_config_header() {
        let cfg = VideoEncoderConfig {
            width: 320, height: 180, fps: 30, bitrate_kbps: 800, keyframe_sec: 1,
            kind: EncoderKind::H264Software, profile: H264Profile::High, rate_control: RateControl::Cbr,
            real_time: true, quality: None,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let tx = std::sync::Mutex::new(tx);
        let encoder = VideoEncoder::new(&cfg, Box::new(move |pkt| tx.lock().unwrap().send(pkt).unwrap())).unwrap();
        let pool = BufferPool::new(640, 360, FORMAT_NV12_VIDEO, ColorMatrix::Bt709).unwrap();
        for i in 0..10 {
            let frame = pool.next().unwrap();
            while !encoder.encode(&frame, i * 33, 33) {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        drop(encoder);
        let packets: Vec<_> = rx.try_iter().collect();
        assert!(packets[0].header, "primero el registro AVCC");
        assert!(packets[1].keyframe && !packets[1].header);
        assert!(packets.iter().filter(|p| !p.header).count() >= 9);
    }
}

#[cfg(test)]
#[test]
fn a_session_that_accepts_frames_but_never_answers_is_lost() {
    const S: u64 = 1_000_000_000;
    let stalled = |now: u64, previous: u64, from: u64, output: u64| {
        let from = stall_reference(now, previous, from);
        now.saturating_sub(from.max(output)) > OUTPUT_STALL_NS
    };
    // Envíos cada 33 ms y el callback calla desde hace más de 3 s.
    assert!(stalled(100 * S, 100 * S - S / 30, 90 * S, 96 * S));
    // Responde (aunque sea descartando frames): sigue viva.
    assert!(!stalled(100 * S, 100 * S - S / 30, 90 * S, 99 * S));
    // Tras un hueco de envíos (la composición falló un rato) la cuenta vuelve a empezar.
    assert!(!stalled(100 * S, 98 * S, 90 * S, 50 * S));
    // Recién creada, antes de su primera respuesta.
    assert!(!stalled(100 * S, 0, 0, 0));
}

#[cfg(test)]
#[test]
fn keyframes_align_across_tracks_and_recovery_waits_for_the_next_gop() {
    let open = |fps, keyframe_sec, clock: &Arc<KeyframeClock>| {
        let cfg = VideoEncoderConfig {
            width: 320, height: 180, fps, bitrate_kbps: 400, keyframe_sec,
            kind: EncoderKind::H264Hardware, profile: H264Profile::High, rate_control: RateControl::Cbr,
            real_time: true, quality: None,
        };
        VideoEncoder::new_in_group(&cfg, 0, (320, 180), Box::new(|_| {}), clock.clone()).unwrap()
    };
    // Lienzo a 60 fps: una calidad a 60 y otra a 30 (divisor 2), GOP de 2 s.
    // Empiezan en un tick impar y se salta el tick del GOP: las dos lo ponen en el mismo.
    let clock = KeyframeClock::new();
    let (full, half) = (open(60, 2, &clock), open(30, 2, &clock));
    let mut keys: [Vec<u64>; 2] = [vec![], vec![]];
    for index in (1001..1500).filter(|&i| i != 1080) {
        let tick = FrameTick { index, fps: 60, align: 2 };
        if full.keyframe_at(tick) { keys[0].push(index); }
        if index == 1300 {
            full.request(KeyframeNeed::Recovery);
        }
        // Una petición urgente llega (desde otro hilo) entre la primera calidad y la
        // segunda del mismo tick: las dos la atienden en el siguiente, no cada una en uno.
        if index == 1402 {
            half.request(KeyframeNeed::Now);
        }
        if index % 2 == 0 && half.keyframe_at(tick) { keys[1].push(index); }
    }
    // La recuperación de 1300 espera al GOP de 1320; la petición urgente, al tick 1404.
    assert_eq!(keys[0], [1002, 1082, 1200, 1320, 1404, 1440]);
    assert_eq!(keys[0], keys[1]);

    // Con un GOP de 10 s, una recuperación no espera al siguiente: va en cuanto
    // han pasado 3 s desde el último keyframe.
    let long = open(30, 10, &KeyframeClock::new());
    let mut keys = vec![];
    for index in 0..400 {
        if index == 30 { long.request(KeyframeNeed::Recovery); }
        if long.keyframe_at(FrameTick { index, fps: 30, align: 1 }) { keys.push(index); }
    }
    assert_eq!(keys, [0, 90, 300]);
}
