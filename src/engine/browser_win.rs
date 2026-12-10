//! Fuente de navegador en Windows: una página de WebView2 fuera de pantalla de
//! la que se toman instantáneas (PNG con transparencia) a los fps de la fuente.
//!
//! Como en macOS, sólo existe mientras alguna escena que se ve la usa, y sólo
//! se capturan instantáneas mientras algo consume frames. Si la página muere o
//! deja de responder, se vuelve a abrir.

use super::capture::FrameSlot;
use super::sys::PixelBuffer;
use crate::config::BrowserSource;
use parking_lot::Mutex;
use platform::web::WebPage;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Una instantánea que no termina en este tiempo: la página está colgada.
const SNAPSHOT_STUCK: Duration = Duration::from_secs(5);
/// Segundos seguidos de instantáneas fallidas tras los que se rehace la página.
const FAILING_SECS: u64 = 3;
/// Entre dos reaperturas de la misma página; si sigue sin dibujarse, el doble cada vez.
const RECREATE_EVERY: Duration = Duration::from_secs(10);
const RECREATE_MAX: Duration = Duration::from_secs(300);

/// Lo que comparten la página vigente y su reloj.
#[derive(Clone, Default)]
struct PageHealth {
    /// Hay una instantánea en curso.
    busy: Arc<AtomicBool>,
    /// Instantáneas fallidas seguidas.
    failures: Arc<AtomicU32>,
    /// Instantáneas que salieron bien.
    drawn: Arc<AtomicU64>,
}

/// Sesión de captura de una página. Al soltarla se cierra la página.
pub struct BrowserCapture {
    stop: Arc<AtomicBool>,
}

impl BrowserCapture {
    /// `active`: hay alguien consumiendo frames (preview visible o emisión).
    pub fn start(source: &BrowserSource, slot: Arc<FrameSlot>, active: Arc<AtomicBool>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let (source, flag) = (source.clone(), stop.clone());
        let spawned = std::thread::Builder::new().name("midulive-browser".into()).spawn(move || run(&source, &slot, &active, &flag));
        if let Err(e) = spawned {
            log::warn!("No se pudo crear el hilo de la fuente de navegador: {e}");
        }
        Self { stop }
    }
}

impl Drop for BrowserCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn run(source: &BrowserSource, slot: &Arc<FrameSlot>, active: &AtomicBool, stop: &AtomicBool) {
    let fps = u64::from(source.fps.clamp(1, 60));
    let interval = Duration::from_nanos(1_000_000_000 / fps);
    let mut health = PageHealth::default();
    let mut page = open_page(source, slot, &health);
    let (mut next, mut awake, mut requested_at) = (Instant::now(), true, Instant::now());
    let (mut recreated_at, mut recreate_wait, mut drawn_then) = (None::<Instant>, RECREATE_EVERY, 0);
    while !stop.load(Ordering::Relaxed) {
        next += interval;
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        } else {
            next = now;
        }
        let consuming = active.load(Ordering::Relaxed);
        if consuming != awake {
            awake = consuming;
            if let Some(page) = &page {
                page.set_awake(consuming);
            }
        }
        let now = Instant::now();
        if !consuming {
            requested_at = now;
            continue;
        }
        let crashed = page.as_ref().is_none_or(|p| p.terminated_flag().load(Ordering::Acquire));
        let stuck = health.busy.load(Ordering::Acquire) && now.saturating_duration_since(requested_at) >= SNAPSHOT_STUCK;
        let failing = u64::from(health.failures.load(Ordering::Relaxed)) >= FAILING_SECS * fps;
        let cooldown = if crashed { Duration::from_secs(2) } else { recreate_wait };
        if (crashed || stuck || failing) && recreated_at.is_none_or(|t| now.saturating_duration_since(t) >= cooldown) {
            let drawn_now = health.drawn.load(Ordering::Relaxed);
            recreate_wait = if recreated_at.is_some() && drawn_now == drawn_then {
                (recreate_wait * 2).min(RECREATE_MAX)
            } else {
                RECREATE_EVERY
            };
            drawn_then = drawn_now;
            recreated_at = Some(now);
            requested_at = now;
            let why = if crashed { "cerró su proceso web" } else if stuck { "no responde" } else { "dejó de dibujarse" };
            log::warn!("La fuente de navegador de {} {why}: se vuelve a abrir", host_of(&source.url));
            drop(page.take());
            health = PageHealth { drawn: health.drawn.clone(), ..PageHealth::default() };
            page = open_page(source, slot, &health);
            continue;
        }
        let Some(page) = &page else { continue };
        // Una instantánea en curso como mucho.
        if health.busy.swap(true, Ordering::AcqRel) {
            continue;
        }
        requested_at = now;
        page.snapshot();
    }
}

/// Sólo el servidor de una URL: las de los overlays llevan su clave en la ruta
/// o en los parámetros, y el registro no debe guardarla.
fn host_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    rest.split(['/', '?', '#']).next().unwrap_or_default()
}

/// JavaScript que añade `css` a la página como hoja de estilos en cuanto existe el documento.
fn css_script(css: &str) -> String {
    let literal = serde_json::to_string(css).unwrap_or_else(|_| "\"\"".into());
    format!(
        "(function(){{function add(){{var s=document.createElement('style');s.textContent={literal};\
         (document.head||document.documentElement).appendChild(s);}}\
         if(document.documentElement){{add();}}else{{document.addEventListener('DOMContentLoaded',add);}}}})();"
    )
}

fn open_page(source: &BrowserSource, slot: &Arc<FrameSlot>, health: &PageHealth) -> Option<WebPage> {
    let url = source.resolved_url()?;
    let size = (source.width.clamp(16, 4096), source.height.clamp(16, 4096));
    let script = (!source.css.trim().is_empty()).then(|| css_script(&source.css));
    let data_dir = dirs::data_local_dir()?.join("Midulive").join("WebView2");
    let last = Arc::new(Mutex::new(None::<Vec<u8>>));
    let (slot, health2) = (slot.clone(), health.clone());
    let on_snapshot = Box::new(move |json: Option<String>| {
        let frame = json.as_deref().and_then(png_of).and_then(|png| {
            // Una página quieta da la misma imagen: no se publica.
            let mut last = last.lock();
            if last.as_deref() == Some(png.as_slice()) {
                return Some(None);
            }
            let frame = decode(&png)?;
            *last = Some(png);
            Some(Some(frame))
        });
        match frame {
            Some(frame) => {
                health2.failures.store(0, Ordering::Relaxed);
                health2.drawn.fetch_add(1, Ordering::Relaxed);
                if let Some(frame) = frame {
                    slot.publish(frame);
                }
            }
            None => {
                health2.failures.fetch_add(1, Ordering::Relaxed);
            }
        }
        health2.busy.store(false, Ordering::Release);
    });
    match WebPage::open(size, script, &data_dir.to_string_lossy(), on_snapshot) {
        Ok(page) => {
            page.load(&url);
            Some(page)
        }
        Err(e) => {
            log::warn!("No se pudo abrir la fuente de navegador de {}: {e}", host_of(&source.url));
            None
        }
    }
}

/// El PNG de la respuesta de `Page.captureScreenshot`.
fn png_of(json: &str) -> Option<Vec<u8>> {
    let value: serde_json::Value = serde_json::from_str(json).ok()?;
    base64(value.get("data")?.as_str()?)
}

fn base64(text: &str) -> Option<Vec<u8>> {
    let value = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };
    let bytes: Vec<u8> = text.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=').collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            acc |= u32::from(value(c)?) << (18 - 6 * i);
        }
        let n = chunk.len().saturating_sub(1);
        out.extend_from_slice(&acc.to_be_bytes()[1..1 + n]);
    }
    Some(out)
}

/// PNG → BGRA premultiplicado.
fn decode(png: &[u8]) -> Option<PixelBuffer> {
    let image = image::load_from_memory_with_format(png, image::ImageFormat::Png).ok()?.into_rgba8();
    let (w, h) = image.dimensions();
    let mut bgra = image.into_raw();
    for p in bgra.chunks_exact_mut(4) {
        let a = u16::from(p[3]);
        let (r, g, b) = (u16::from(p[0]), u16::from(p[1]), u16::from(p[2]));
        p[0] = ((b * a + 127) / 255) as u8;
        p[1] = ((g * a + 127) / 255) as u8;
        p[2] = ((r * a + 127) / 255) as u8;
    }
    let mut buffer = platform::cv::PixelBufferMut::new(w as usize, h as usize, platform::cv::FORMAT_BGRA, super::sys::ColorMatrix::Bt709)?;
    buffer.copy_plane(0, &bgra, w as usize * 4).then(|| buffer.into_shared())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logs_never_keep_an_overlay_key() {
        assert_eq!(host_of("https://streamlabs.com/alert-box/v3/SECRET?x=1"), "streamlabs.com");
        assert_eq!(host_of("localhost:3000/overlay#k"), "localhost:3000");
    }

    #[test]
    fn decodes_base64() {
        assert_eq!(base64("SG9sYQ==").unwrap(), b"Hola");
        assert_eq!(base64("SG9sYSE").unwrap(), b"Hola!");
        assert!(base64("@@").is_none());
    }

    #[test]
    fn css_waits_for_the_document() {
        let js = css_script("body { color: red }");
        assert!(js.contains("DOMContentLoaded") && js.contains(r#"s.textContent="body { color: red }""#), "{js}");
    }
}
