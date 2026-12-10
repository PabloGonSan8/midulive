//! Pintado de textos e imágenes en Windows (cosmic-text + tiny-skia), con los
//! mismos nombres que usa el código de macOS (CoreGraphics / AppKit): así las
//! tarjetas del chat, las alertas y la cuenta atrás se maquetan con el mismo código.
#![allow(non_snake_case)]

use cosmic_text::{Attrs, Buffer, Color, Family, FeatureTag, FontFeatures, FontSystem, Metrics, Shaping, SwashCache, Weight};
use parking_lot::Mutex;
use std::cell::RefCell;
use std::sync::{Arc, LazyLock};
use tiny_skia::{FillRule, FilterQuality, Paint, PathBuilder, Pattern, Pixmap, SpreadMode, Transform};

pub type Retained<T> = T;
pub type CFRetained<T> = Arc<T>;

// ---------- Geometría (origen abajo a la izquierda, como CoreGraphics) ----------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CGPoint {
    pub x: f64,
    pub y: f64,
}

impl CGPoint {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CGSize {
    pub width: f64,
    pub height: f64,
}

impl CGSize {
    pub const fn new(width: f64, height: f64) -> Self {
        Self { width, height }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CGRect {
    pub origin: CGPoint,
    pub size: CGSize,
}

impl CGRect {
    pub const fn new(origin: CGPoint, size: CGSize) -> Self {
        Self { origin, size }
    }
}

// ---------- Imágenes ----------

/// Imagen RGBA premultiplicada.
pub struct CGImage {
    pub pixmap: Pixmap,
}

impl CGImage {
    pub fn width(&self) -> usize {
        self.pixmap.width() as usize
    }

    pub fn height(&self) -> usize {
        self.pixmap.height() as usize
    }
}

/// PNG, JPEG, GIF, WebP… ya girada según su EXIF.
pub fn decode_image(bytes: &[u8]) -> Option<Arc<CGImage>> {
    use image::ImageDecoder;
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().ok()?.into_decoder().ok()?;
    let orientation = decoder.orientation().ok();
    let mut image = image::DynamicImage::from_decoder(decoder).ok()?;
    if let Some(orientation) = orientation {
        image.apply_orientation(orientation);
    }
    let rgba = image.into_rgba8();
    let (w, h) = rgba.dimensions();
    let mut pixmap = Pixmap::new(w, h)?;
    for (dst, src) in pixmap.data_mut().chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
        let a = u16::from(src[3]);
        for c in 0..3 {
            dst[c] = ((u16::from(src[c]) * a + 127) / 255) as u8;
        }
        dst[3] = src[3];
    }
    Some(Arc::new(CGImage { pixmap }))
}

/// Imagen de disco.
pub fn load_image(path: &str) -> Option<Arc<CGImage>> {
    decode_image(&std::fs::read(path).ok()?)
}

/// RGBA premultiplicado → BGRA premultiplicado.
pub fn to_bgra(pixmap: &Pixmap) -> Vec<u8> {
    let mut out = pixmap.data().to_vec();
    out.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
    out
}

// ---------- Fuentes ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Design {
    Default,
    Mono,
    Rounded,
    Serif,
}

pub fn NSFontDescriptorSystemDesignMonospaced() -> &'static Design {
    &Design::Mono
}

pub fn NSFontDescriptorSystemDesignRounded() -> &'static Design {
    &Design::Rounded
}

pub fn NSFontDescriptorSystemDesignSerif() -> &'static Design {
    &Design::Serif
}

pub fn NSFontWeightRegular() -> f64 {
    0.0
}

pub fn NSFontWeightMedium() -> f64 {
    0.23
}

pub fn NSFontWeightSemibold() -> f64 {
    0.3
}

pub fn NSFontWeightBold() -> f64 {
    0.4
}

pub fn NSFontWeightBlack() -> f64 {
    0.62
}

/// Fuente del sistema: tamaño, grosor (escala de AppKit), diseño y cifras de ancho fijo.
#[derive(Clone, Debug, PartialEq)]
pub struct NSFont {
    size: f64,
    weight: f64,
    design: Design,
    tabular: bool,
}

impl NSFont {
    pub fn systemFontOfSize_weight(size: f64, weight: f64) -> Self {
        Self { size, weight, design: Design::Default, tabular: false }
    }

    pub fn boldSystemFontOfSize(size: f64) -> Self {
        Self::systemFontOfSize_weight(size, NSFontWeightBold())
    }

    pub fn monospacedDigitSystemFontOfSize_weight(size: f64, weight: f64) -> Self {
        Self { tabular: true, ..Self::systemFontOfSize_weight(size, weight) }
    }

    pub fn monospacedSystemFontOfSize_weight(size: f64, weight: f64) -> Self {
        Self { design: Design::Mono, ..Self::systemFontOfSize_weight(size, weight) }
    }

    pub fn fontDescriptor(&self) -> Self {
        self.clone()
    }

    pub fn fontDescriptorWithDesign(&self, design: &Design) -> Option<Self> {
        Some(Self { design: *design, ..self.clone() })
    }

    pub fn fontWithDescriptor_size(descriptor: &Self, size: f64) -> Option<Self> {
        Some(Self { size, ..descriptor.clone() })
    }
}

/// Fuente para textos de una línea (el chat).
pub struct LineFont(NSFont);

impl LineFont {
    pub fn system(size: f64, bold: bool, design: Option<&Design>) -> Option<Self> {
        let weight = if bold { NSFontWeightBold() } else { NSFontWeightRegular() };
        let font = NSFont::systemFontOfSize_weight(size, weight);
        Some(Self(NSFont { design: design.copied().unwrap_or(Design::Default), ..font }))
    }

    pub fn font(&self) -> &NSFont {
        &self.0
    }
}

struct Fonts {
    system: FontSystem,
    cache: SwashCache,
}

static FONTS: LazyLock<Mutex<Fonts>> = LazyLock::new(|| {
    let mut system = FontSystem::new();
    let db = system.db_mut();
    db.set_sans_serif_family("Segoe UI");
    db.set_serif_family("Georgia");
    db.set_monospace_family("Consolas");
    Mutex::new(Fonts { system, cache: SwashCache::new() })
});

fn weight(appkit: f64) -> Weight {
    // Escala de AppKit (-1…1) → CSS (100…900).
    let css = [(-0.8, 100), (-0.6, 200), (-0.4, 300), (0.0, 400), (0.23, 500), (0.3, 600), (0.4, 700), (0.56, 800), (0.62, 900)];
    let nearest = css.iter().min_by(|a, b| (a.0 - appkit).abs().total_cmp(&(b.0 - appkit).abs())).map_or(400, |w| w.1);
    Weight(nearest)
}

/// Texto maquetado con su color, listo para pintar.
pub struct Layout {
    buffer: RefCell<Buffer>,
    rgb: u32,
    pub width: f64,
    pub height: f64,
}

impl Layout {
    pub fn new(text: &str, font: &NSFont, rgb: u32) -> Option<Self> {
        let size = font.size.clamp(1.0, 4000.0) as f32;
        let mut fonts = FONTS.lock();
        let mut buffer = Buffer::new(&mut fonts.system, Metrics::new(size, (size * 1.2).ceil()));
        let family = match font.design {
            // ponytail: Windows no trae una «redondeada» del sistema; la normal.
            Design::Default | Design::Rounded => Family::SansSerif,
            Design::Mono => Family::Monospace,
            Design::Serif => Family::Serif,
        };
        let mut attrs = Attrs::new().family(family).weight(weight(font.weight));
        if font.tabular {
            let mut features = FontFeatures::new();
            features.enable(FeatureTag::new(b"tnum"));
            attrs = attrs.font_features(features);
        }
        buffer.set_size(None, None);
        buffer.set_text(text, &attrs, Shaping::Advanced, None);
        buffer.shape_until_scroll(&mut fonts.system, false);
        let (mut width, mut height) = (0f32, 0f32);
        for run in buffer.layout_runs() {
            width = width.max(run.line_w);
            height += run.line_height;
        }
        Some(Self { buffer: RefCell::new(buffer), rgb, width: f64::from(width), height: f64::from(height) })
    }

    /// Pinta el texto con su esquina superior izquierda en (`x`, `y`) px.
    pub fn draw(&self, pixmap: &mut Pixmap, x: f64, y: f64) {
        let (pw, ph) = (pixmap.width() as i32, pixmap.height() as i32);
        let stride = pixmap.width() as usize * 4;
        let data = pixmap.data_mut();
        let (dx, dy) = (x.round() as i32, y.round() as i32);
        let color = Color::rgb((self.rgb >> 16) as u8, (self.rgb >> 8) as u8, self.rgb as u8);
        let mut fonts = FONTS.lock();
        let Fonts { system, cache } = &mut *fonts;
        self.buffer.borrow_mut().draw(system, cache, color, |gx, gy, w, h, c| {
            let a = u32::from(c.a());
            if a == 0 {
                return;
            }
            let src = [c.r(), c.g(), c.b()].map(|v| (u32::from(v) * a + 127) / 255);
            for py in (gy + dy).max(0)..(gy + dy + h as i32).min(ph) {
                for px in (gx + dx).max(0)..(gx + dx + w as i32).min(pw) {
                    let i = py as usize * stride + px as usize * 4;
                    let p = &mut data[i..i + 4];
                    let keep = 255 - a;
                    for k in 0..3 {
                        p[k] = (src[k] + (u32::from(p[k]) * keep + 127) / 255).min(255) as u8;
                    }
                    p[3] = (a + (u32::from(p[3]) * keep + 127) / 255).min(255) as u8;
                }
            }
        });
    }
}

// ---------- Dibujo ----------

/// Lienzo de una tarjeta (lo que en macOS es un `CGContext`).
pub struct Canvas(pub RefCell<Pixmap>);

impl Canvas {
    pub fn new(width: usize, height: usize) -> Option<Self> {
        Some(Self(RefCell::new(Pixmap::new(width as u32, height as u32)?)))
    }
}

/// Rectángulo de esquinas redondeadas (px, origen arriba).
pub fn rounded_rect((x, y, w, h): (f32, f32, f32, f32), radius: f32) -> Option<tiny_skia::Path> {
    let r = radius.clamp(0.0, w.min(h) / 2.0);
    if r <= 0.0 {
        return PathBuilder::from_rect(tiny_skia::Rect::from_xywh(x, y, w, h)?).into();
    }
    // Arcos de un cuarto con cúbicas (k = 0,5523).
    let k = r * 0.552_284_8;
    let mut p = PathBuilder::new();
    p.move_to(x + r, y);
    p.line_to(x + w - r, y);
    p.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    p.line_to(x + w, y + h - r);
    p.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    p.line_to(x + r, y + h);
    p.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    p.line_to(x, y + r);
    p.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    p.close();
    p.finish()
}

pub fn fill(pixmap: &mut Pixmap, rect: (f32, f32, f32, f32), rgb: u32, alpha: f64, radius: f32) {
    let Some(path) = rounded_rect(rect, radius) else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, (alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
}

/// `image` estirada a `rect`, recortada a sus esquinas redondeadas.
pub fn draw_image(pixmap: &mut Pixmap, image: &CGImage, rect: (f32, f32, f32, f32), radius: f32) {
    let (x, y, w, h) = rect;
    let (iw, ih) = (image.pixmap.width() as f32, image.pixmap.height() as f32);
    let Some(path) = rounded_rect(rect, radius) else { return };
    let transform = Transform::from_row(w / iw, 0.0, 0.0, h / ih, x, y);
    let mut paint = Paint::default();
    paint.shader = Pattern::new(image.pixmap.as_ref(), SpreadMode::Pad, FilterQuality::Bicubic, 1.0, transform);
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
}

/// Sombra negra (opacidad `alpha`) de lo que hay en `layer`, desenfocada `blur`
/// px y bajada `dy` px.
pub fn shadow_of(layer: &Pixmap, blur: f64, dy: f64, alpha: f64) -> Option<Pixmap> {
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let mut a: Vec<f32> = layer.data().chunks_exact(4).map(|p| f32::from(p[3])).collect();
    // Tres cajas seguidas ≈ gaussiana de sigma blur/2.
    let radius = ((blur / 2.0) * 0.87).round().max(1.0) as usize;
    let mut tmp = vec![0f32; a.len()];
    for _ in 0..3 {
        box_blur(&a, &mut tmp, w, h, radius, true);
        box_blur(&tmp, &mut a, w, h, radius, false);
    }
    let mut out = Pixmap::new(w as u32, h as u32)?;
    let shift = dy.round() as isize;
    for (i, px) in out.data_mut().chunks_exact_mut(4).enumerate() {
        let (x, y) = (i % w, (i / w) as isize - shift);
        if (0..h as isize).contains(&y) {
            px[3] = (a[y as usize * w + x] * alpha as f32).round().clamp(0.0, 255.0) as u8;
        }
    }
    Some(out)
}

fn box_blur(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize, horizontal: bool) {
    let (len, lines) = if horizontal { (w, h) } else { (h, w) };
    let at = |line: usize, i: usize| if horizontal { line * w + i } else { i * w + line };
    let norm = 1.0 / (2 * r + 1) as f32;
    for line in 0..lines {
        let mut sum = 0.0;
        for i in 0..=r.min(len.saturating_sub(1)) {
            sum += src[at(line, i)];
        }
        for i in 0..len {
            dst[at(line, i)] = sum * norm;
            if i + r + 1 < len {
                sum += src[at(line, i + r + 1)];
            }
            if i >= r {
                sum -= src[at(line, i - r)];
            }
        }
    }
}

/// Mapa de bits BGRA premultiplicado (una fila del chat ya pintada).
pub struct Bitmap {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl Bitmap {
    pub fn draw(width: usize, height: usize, paint: impl FnOnce(&Canvas)) -> Option<Self> {
        let canvas = Canvas::new(width.max(1), height.max(1))?;
        paint(&canvas);
        let pixmap = canvas.0.into_inner();
        Some(Self { width: pixmap.width() as usize, height: pixmap.height() as usize, data: to_bgra(&pixmap) })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn row(&self, y: usize) -> Option<&[u8]> {
        (y < self.height).then(|| &self.data[y * self.width * 4..(y + 1) * self.width * 4])
    }
}

// ---------- Lo que en macOS da el sistema ----------

pub enum DispatchQoS {
    Utility,
}

pub enum GlobalQueueIdentifier {
    QualityOfService(DispatchQoS),
}

/// Cola de trabajo en segundo plano: un hilo por tarea.
// ponytail: un hilo por tarea; un pool si el chat pide demasiadas.
pub struct DispatchQueue;

impl DispatchQueue {
    pub fn global_queue(_: GlobalQueueIdentifier) -> Self {
        Self
    }

    pub fn exec_async(&self, work: impl FnOnce() + Send + 'static) {
        if let Err(e) = std::thread::Builder::new().name("midulive-paint".into()).spawn(work) {
            log::warn!("No se pudo lanzar un trabajo de pintado: {e}");
        }
    }
}

pub mod objc2 {
    pub mod rc {
        pub fn autoreleasepool<R>(work: impl FnOnce(()) -> R) -> R {
            work(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lays_out_and_paints_text() {
        let font = NSFont::boldSystemFontOfSize(40.0);
        let layout = Layout::new("Hola 123", &font, 0xFFFFFF).unwrap();
        assert!(layout.width > 60.0 && layout.height >= 40.0, "{} × {}", layout.width, layout.height);
        let mut pixmap = Pixmap::new(layout.width.ceil() as u32, layout.height.ceil() as u32).unwrap();
        layout.draw(&mut pixmap, 0.0, 0.0);
        assert!(pixmap.data().chunks_exact(4).any(|p| p[3] == 255 && p[0] == 255));
    }

    #[test]
    fn tabular_digits_have_the_same_width() {
        let font = NSFont::monospacedDigitSystemFontOfSize_weight(40.0, NSFontWeightBold());
        let one = Layout::new("11:11", &font, 0).unwrap().width;
        let eight = Layout::new("88:88", &font, 0).unwrap().width;
        assert!((one - eight).abs() < 0.5, "{one} vs {eight}");
    }

    #[test]
    fn shadow_spreads_and_moves_down() {
        let mut layer = Pixmap::new(40, 40).unwrap();
        fill(&mut layer, (15.0, 15.0, 10.0, 10.0), 0xFFFFFF, 1.0, 0.0);
        let shadow = shadow_of(&layer, 6.0, 4.0, 1.0).unwrap();
        let alpha = |x: usize, y: usize| shadow.data()[(y * 40 + x) * 4 + 3];
        assert!(alpha(20, 30) > 0 && alpha(20, 12) < alpha(20, 28));
    }
}
