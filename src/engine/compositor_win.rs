//! Composición de la escena en la GPU con wgpu (Direct3D 12).
//!
//! Mismo diseño que la versión Metal: cada capa es un quad y el mismo shader
//! escribe en los planos Y y CbCr del destino. Los frames de las fuentes se
//! suben a texturas y el resultado se lee a un buffer NV12:
//! - salida de programa: NV12 rango vídeo BT.709 a resolución de lienzo → codificador
//! - preview: NV12 rango completo BT.601 a resolución de pantalla
//!
//! Textos e imágenes se rasterizan una vez (al cambiar) con cosmic-text y tiny-skia.

#[path = "compositor/chat_feed.rs"]
mod chat_feed;
#[path = "compositor/twitch_alerts.rs"]
mod twitch_alerts;

use super::paint::*;
use tiny_skia::{Pixmap, PixmapPaint, Transform};
use super::sys::{BufferPool, ColorMatrix, PixelBuffer};
use crate::config::{
    ChatHighlight, ChatMessage, ChatOverlayStyle, Countdown, CountdownFont, CountdownStyle, CountdownWeight, Mask, Scene, Source,
    SourceKind, TwitchAlert, contain,
};
use platform::cv::{
    FORMAT_BGRA as kCVPixelFormatType_32BGRA, FORMAT_GRAY8, FORMAT_NV12_FULL as kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    FORMAT_NV12_VIDEO as kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
};
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Mismo shader que el de Metal (ver `compositor.rs`), en WGSL.
const LAYER_SHADER: &str = r#"
struct Uniforms {
    rect: vec4<f32>,
    color: vec4<f32>,
    decode: vec4<f32>,
    region: vec4<f32>,
    modes: vec4<i32>,
    shape: vec4<f32>,
    quad: vec4<f32>,
    border: vec4<f32>,
    fx: vec4<i32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var tex0: texture_2d<f32>;
@group(0) @binding(2) var tex1: texture_2d<f32>;
@group(0) @binding(3) var person: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local: vec2<f32>,
};

@vertex
fn layer_vertex(@builtin(vertex_index) vid: u32) -> VertexOut {
    var unit = array<vec2<f32>, 6>(
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0),
    );
    let p = unit[vid];
    var out: VertexOut;
    out.position = vec4(mix(u.rect.x, u.rect.z, p.x), mix(u.rect.y, u.rect.w, p.y), 0.0, 1.0);
    out.uv = mix(u.region.xy, u.region.zw, p);
    out.local = p;
    return out;
}

fn inside(uv: vec2<f32>, size: vec2<f32>) -> vec2<f32> {
    if (u.fx.w == 0) { return uv; }
    let half_texel = 0.5 / size;
    let mid = (u.region.xy + u.region.zw) * 0.5;
    let lo = min(u.region.xy + half_texel, mid);
    let hi = max(u.region.zw - half_texel, mid);
    return clamp(uv, lo, hi);
}

fn sample_filtered(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(t));
    let dst_step = (u.region.zw - u.region.xy) / max(u.quad.xy, vec2(1.0));
    let scale = dst_step * size;
    if (max(scale.x, scale.y) <= 1.25) {
        return textureSampleLevel(t, smp, inside(uv, size), 0.0);
    }
    var off = array<f32, 4>(-1.25, -0.4167, 0.4167, 1.25);
    var w = array<f32, 4>(-0.0704, 0.5704, 0.5704, -0.0704);
    var sum = vec4(0.0);
    for (var j = 0; j < 4; j++) {
        var row = vec4(0.0);
        for (var i = 0; i < 4; i++) {
            let p = inside(uv + vec2(off[i], off[j]) * dst_step, size);
            row += textureSampleLevel(t, smp, p, 0.0) * w[i];
        }
        sum += row * w[j];
    }
    return sum;
}

fn rounded_box(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = clamp(radius, 0.0, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + r;
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn matte(uv: vec2<f32>) -> f32 {
    return smoothstep(0.3, 0.7, textureSampleLevel(person, smp, uv, 0.0).r);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, c <= vec3(0.04045));
}

fn linear_to_srgb(x: vec3<f32>) -> vec3<f32> {
    let c = saturate(x);
    return select(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3(0.0031308));
}

fn p3_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lin = srgb_to_linear(saturate(c));
    let out = vec3(
         1.2249401 * lin.r - 0.2249401 * lin.g,
        -0.0420569 * lin.r + 1.0420569 * lin.g,
        -0.0196376 * lin.r - 0.0786361 * lin.g + 1.0982737 * lin.b,
    );
    return linear_to_srgb(out);
}

fn to_target(rgb: vec3<f32>, alpha: f32) -> vec4<f32> {
    let bt709 = (u.modes.w & 1) != 0;
    let video_range = (u.modes.w & 2) != 0;
    let k = select(vec3(0.299, 0.587, 0.114), vec3(0.2126, 0.7152, 0.0722), bt709);
    let luma = dot(k, rgb);
    if (u.modes.z == 1) {
        let value = select(luma, (16.0 / 255.0) * alpha + luma * (219.0 / 255.0), video_range);
        return vec4(value, 0.0, 0.0, alpha);
    }
    let cb = (rgb.b - luma) / select(1.772, 1.8556, bt709);
    let cr = (rgb.r - luma) / select(1.402, 1.5748, bt709);
    let scale = select(1.0, 224.0 / 255.0, video_range);
    let center = select(0.5, 128.0 / 255.0, video_range);
    return vec4(center * alpha + cb * scale, center * alpha + cr * scale, 0.0, alpha);
}

@fragment
fn layer_fragment(input: VertexOut) -> @location(0) vec4<f32> {
    let opacity = u.decode.w;

    if (u.fx.z == 1) {
        var a: f32;
        if (u.fx.y == 1) {
            let step = u.quad.z / max(u.quad.xy, vec2(1.0)) * (u.region.zw - u.region.xy);
            var sum = 0.0;
            for (var i = -1; i <= 1; i++) {
                for (var j = -1; j <= 1; j++) {
                    sum += matte(input.uv + vec2(f32(i), f32(j)) * step);
                }
            }
            a = sum / 9.0;
        } else {
            let p = (input.local - 0.5) * u.quad.xy;
            let d = rounded_box(p, u.shape.xy * 0.5, u.shape.z);
            let blur = max(u.quad.z, 0.5);
            a = 1.0 - smoothstep(-blur, blur, d);
        }
        a *= u.quad.w * opacity;
        return to_target(vec3(0.0), a);
    }

    var rgb: vec3<f32>;
    var alpha: f32;
    if (u.modes.x == 0) {
        rgb = u.color.rgb * opacity;
        alpha = opacity;
    } else if (u.modes.x == 1) {
        var c = saturate(sample_filtered(tex0, input.uv));
        c = vec4(min(c.rgb, vec3(c.a)), c.a);
        if ((u.modes.y & 2) != 0 && c.a > 0.0001) {
            c = vec4(p3_to_srgb(c.rgb / c.a) * c.a, c.a);
        }
        rgb = c.rgb * opacity;
        alpha = c.a * opacity;
    } else {
        let y = (saturate(sample_filtered(tex0, input.uv).r) - u.decode.x) * u.decode.y;
        let c_center = select(0.5, 128.0 / 255.0, u.decode.x > 0.0);
        let c = (saturate(sample_filtered(tex1, input.uv).rg) - c_center) * u.decode.z;
        var v: vec3<f32>;
        if ((u.modes.y & 1) != 0) {
            v = vec3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
        } else {
            v = vec3(y + 1.402 * c.y, y - 0.3441 * c.x - 0.7141 * c.y, y + 1.772 * c.x);
        }
        if ((u.modes.y & 2) != 0) {
            v = p3_to_srgb(v);
        }
        rgb = saturate(v) * opacity;
        alpha = opacity;
    }

    if (u.fx.y == 1) {
        let m = matte(input.uv);
        rgb *= m;
        alpha *= m;
    }

    if (u.fx.x == 1) {
        let p = (input.local - 0.5) * u.quad.xy;
        let d = rounded_box(p, u.shape.xy * 0.5, u.shape.z);
        let outer = saturate(0.5 - d);
        let bw = u.shape.w;
        if (bw > 0.0) {
            let inner = saturate(0.5 - (d + bw));
            let ring = outer - inner;
            rgb = rgb * inner + u.border.rgb * ring * opacity;
            alpha = alpha * inner + ring * opacity;
        } else {
            rgb *= outer;
            alpha *= outer;
        }
    }
    return to_target(rgb, alpha);
}
"#;

/// Reducción previa por bloques (ver `box_fragment` en `compositor.rs`).
const BOX_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> params: vec4<f32>;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

@vertex
fn box_vertex(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    return vec4(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn box_fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let out_size = params.yz;
    let block = 1.0 / out_size;
    let origin = floor(position.xy) * block;
    let m = max(i32(params.x) / 2, 1);
    var sum = vec4(0.0);
    for (var j = 0; j < m; j++) {
        for (var i = 0; i < m; i++) {
            sum += textureSampleLevel(src, smp, origin + (vec2(f32(i), f32(j)) + 0.5) / f32(m) * block, 0.0);
        }
    }
    return sum / f32(m * m);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Uniforms {
    rect: [f32; 4],
    color: [f32; 4],
    decode: [f32; 4],
    region: [f32; 4],
    modes: [i32; 4],
    shape: [f32; 4],
    quad: [f32; 4],
    border: [f32; 4],
    fx: [i32; 4],
}

const UNIFORMS_SIZE: u64 = 144;

impl Uniforms {
    fn set_nv12(&mut self, bt601: bool, video_range: bool, p3: bool) {
        self.modes[0] = 2;
        self.modes[1] = i32::from(!bt601) | (i32::from(p3) << 1);
        if video_range {
            self.decode[0] = 16.0 / 255.0;
            self.decode[1] = 255.0 / 219.0;
            self.decode[2] = 255.0 / 224.0;
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        for v in [self.rect, self.color, self.decode, self.region].iter().flatten() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend(self.modes.iter().flat_map(|v| v.to_le_bytes()));
        for v in [self.shape, self.quad, self.border].iter().flatten() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend(self.fx.iter().flat_map(|v| v.to_le_bytes()));
    }
}

#[derive(Clone)]
enum LayerContent {
    Color(u32),
    Frame(LayerFrame),
    /// Planos recién renderizados en el mismo comando Metal.
    Rendered([Texture; 2], Format),
}

#[derive(Clone)]
enum LayerFrame {
    Live(PixelBuffer),
    Raster(std::rc::Rc<Raster>),
}

impl LayerFrame {
    fn buffer(&self) -> &PixelBuffer {
        match self {
            Self::Live(frame) => frame,
            Self::Raster(image) => &image.buffer,
        }
    }
}

/// Una textura Metal por imagen visible, compartida entre los dos lienzos.
/// Vive exactamente lo que la imagen rasterizada, nunca retiene una captura.
struct Raster {
    buffer: PixelBuffer,
    texture: std::cell::OnceCell<Texture>,
}

/// Frame de una fuente y, si se le quita el fondo, la máscara de la persona.
pub struct SourceFrame {
    pub frame: PixelBuffer,
    pub person: Option<PixelBuffer>,
}

/// Forma a la que se recorta una capa (px de lienzo).
#[derive(Clone, Copy)]
struct Shape {
    w: f32,
    h: f32,
    radius: f32,
    border: f32,
    border_rgb: u32,
}

#[derive(Clone, Default)]
struct LayerFx {
    /// Máscara de la persona (quitar el fondo).
    person: Option<PixelBuffer>,
    /// Recorta a esta forma (y dibuja su borde).
    shape: Option<Shape>,
    /// Capa de sombra: desenfoque (px de lienzo) y opacidad. Usa `shape` (o la
    /// silueta de `person`) como forma.
    shadow: Option<(f32, f32)>,
}

/// Una capa ya resuelta: contenido + rectángulo de destino en coordenadas de lienzo.
#[derive(Clone)]
pub struct Layer {
    content: LayerContent,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    opacity: f32,
    /// Parte del contenido que se dibuja (u0, v0, u1, v1).
    region: [f32; 4],
    fx: LayerFx,
}

const FULL_REGION: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// Formato de color del buffer de destino.
#[derive(Clone, Copy)]
struct Format {
    matrix: ColorMatrix,
    video_range: bool,
}

impl Format {
    /// El mismo color opaco que escribe to_target, para el clear de cada plano.
    fn background(self, rgb: u32) -> [f64; 3] {
        let r = ((rgb >> 16) & 255) as f32 / 255.0;
        let g = ((rgb >> 8) & 255) as f32 / 255.0;
        let b = (rgb & 255) as f32 / 255.0;
        let (y, cb, cr) = match self.matrix {
            ColorMatrix::Bt709 => {
                let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                (y, (b - y) / 1.8556, (r - y) / 1.5748)
            }
            ColorMatrix::Bt601 => {
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                (y, (b - y) / 1.772, (r - y) / 1.402)
            }
        };
        if self.video_range {
            [16.0 / 255.0 + y * (219.0 / 255.0), 128.0 / 255.0 + cb * (224.0 / 255.0), 128.0 / 255.0 + cr * (224.0 / 255.0)].map(f64::from)
        } else {
            [y, 0.5 + cb, 0.5 + cr].map(f64::from)
        }
    }
}

/// Dónde se renderiza: la salida de programa (lienzo completo, para el
/// codificador) o el preview (al tamaño exacto en pantalla).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    Program,
    Preview(u32, u32),
}

impl Target {
    fn format(self) -> Format {
        match self {
            Target::Program => Format { matrix: ColorMatrix::Bt709, video_range: true },
            Target::Preview(..) => Format { matrix: ColorMatrix::Bt601, video_range: false },
        }
    }
}

struct CachedImage {
    kind: SourceKind,
    detail: ImageDetail,
    raster: Option<std::rc::Rc<Raster>>,
    /// Desde cuándo no se ve en ningún lienzo (ver `Compositor::retain_sources`).
    hidden_since: Option<std::time::Instant>,
    /// Imagen de archivo que se está preparando en otro hilo (ver `Compositor::file_image`).
    loading: Option<std::sync::mpsc::Receiver<Option<PixelBuffer>>>,
}

/// Memoria para imágenes y textos que ya no se ven. Volver a su escena no los
/// rasteriza otra vez en el hilo de composición (un archivo grande costaba
/// varios frames al cambiar de escena en directo). Se sueltan los que llevan
/// más tiempo ocultos.
const HIDDEN_IMAGES_BYTES: u64 = 256 * 1024 * 1024;

/// Suelta las imágenes ocultas más antiguas hasta que las ocultas ocupen como
/// mucho `budget` bytes.
fn evict_hidden(cache: &mut HashMap<u64, Vec<CachedImage>>, budget: u64) {
    let mut hidden: Vec<(std::time::Instant, u64, u64)> = cache.iter()
        .flat_map(|(id, entries)| entries.iter().filter_map(move |e| {
            let raster = e.raster.as_ref()?;
            Some((e.hidden_since?, *id, raster.buffer.width() as u64 * raster.buffer.height() as u64 * 4))
        }))
        .collect();
    let mut bytes: u64 = hidden.iter().map(|(.., size)| size).sum();
    hidden.sort_by_key(|(since, ..)| *since);
    for (_, id, size) in hidden {
        if bytes <= budget {
            break;
        }
        if let Some(entries) = cache.get_mut(&id) {
            entries.retain(|e| e.hidden_since.is_none());
            if entries.is_empty() {
                cache.remove(&id);
            }
        }
        bytes = bytes.saturating_sub(size);
    }
}

// Estado visible que no forma parte de la configuración de la fuente.
#[derive(PartialEq)]
enum ImageDetail {
    Static,
    Countdown { seconds: u64, finished: bool },
    Chat(std::sync::Arc<ChatHighlight>, f32),
    TwitchAlert(std::sync::Arc<TwitchAlert>, f32),
}


/// Imágenes ya rasterizadas (archivos, textos, cuentas atrás, chat) por fuente.
/// La comparten los dos lienzos: una imagen no se rasteriza ni se guarda dos
/// veces. `loaded_seq` sube cuando termina una carga en segundo plano para que
/// ambos lienzos se enteren aunque el primero ya consumiera el receptor.
#[derive(Default)]
struct SharedImages {
    entries: HashMap<u64, Vec<CachedImage>>,
    loaded_seq: u64,
}

impl std::ops::Deref for SharedImages {
    type Target = HashMap<u64, Vec<CachedImage>>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl std::ops::DerefMut for SharedImages {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.entries
    }
}

type ImageCache = std::rc::Rc<std::cell::RefCell<SharedImages>>;

type Texture = wgpu::Texture;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    layout: wgpu::BindGroupLayout,
    pipeline_y: wgpu::RenderPipeline,
    pipeline_cbcr: wgpu::RenderPipeline,
    reduce_layout: wgpu::BindGroupLayout,
    /// `box_fragment` para BGRA, luma y croma.
    reduce: [(wgpu::TextureFormat, wgpu::RenderPipeline); 3],
    sampler: wgpu::Sampler,
    /// Para las texturas que una capa no usa.
    dummy: wgpu::TextureView,
    /// Separación entre los uniformes de cada dibujo (offset dinámico).
    align: usize,
}

/// Dispositivo y pipelines de la GPU (el nombre es el de la versión Metal).
#[derive(Clone)]
pub struct MetalResources {
    gpu: Arc<Gpu>,
}

/// Las texturas de un frame en vivo ya subido.
struct Upload {
    /// Mantiene vivo el buffer: su id no se reutiliza mientras esté aquí.
    _buffer: PixelBuffer,
    textures: Vec<Texture>,
    used: u64,
}

/// Un plano renderizado que se lee de la GPU al acabar.
struct Readback {
    buffer: wgpu::Buffer,
    stride: usize,
}

/// Envío a la GPU ya encolado, pendiente de terminar y leerse.
pub struct PendingRender {
    index: wgpu::SubmissionIndex,
    output: (platform::cv::PixelBufferMut, [Readback; 2]),
    preview: Option<(platform::cv::PixelBufferMut, [Readback; 2])>,
    textures: Vec<Texture>,
}

pub struct Compositor {
    metal: MetalResources,
    canvas: (u32, u32),
    out_pool: Option<BufferPool>,
    preview_pool: Option<BufferPool>,
    card_pool: Option<BufferPool>,
    /// Frames en vivo ya subidos a la GPU, por buffer.
    uploads: HashMap<usize, Upload>,
    /// Texturas libres para reutilizar (subidas y destinos).
    free_textures: Vec<Texture>,
    /// Texturas de destino del envío en curso.
    in_flight: Vec<Texture>,
    frame_no: u64,
    cache: ImageCache,
    seen_loaded_seq: u64,
    /// Copias reducidas de las texturas que se reducen mucho (ver `reduce_strong_downscales`).
    reduced_pool: Vec<Texture>,
    warned_format: bool,
    /// Tamaño nativo de cada fuente (según el último frame o recurso cargado).
    pub native_sizes: HashMap<u64, (f32, f32)>,
    sizes_changed: bool,
    /// Mensaje del chat que pintan las fuentes «Chat individual»; sin él no se ven.
    chat: Option<std::sync::Arc<ChatHighlight>>,
    /// Cuándo empieza a entrar ese mensaje (al acabar de irse el anterior).
    chat_since: Option<std::time::Instant>,
    /// Mensaje que se está yendo, desde cuándo y dónde estaba.
    chat_leaving: Option<(std::sync::Arc<ChatHighlight>, std::time::Instant, ChatPose)>,
    /// Instante del fotograma que se compone.
    clock: std::time::Instant,
    /// Queda por renderizar al menos el fotograma final reposado.
    chat_settling: bool,
    /// Dónde queda la tarjeta de ese mensaje en el lienzo (x, y, ancho, alto), ya reposada.
    pub chat_rect: Option<(f32, f32, f32, f32)>,
    /// Fuentes «Chat» que se ven en este lienzo y los mensajes que muestran.
    feeds: HashMap<u64, chat_feed::Feed>,
    feed_messages: std::sync::Arc<Vec<ChatMessage>>,
    /// En directo no se enseñan los mensajes de ejemplo.
    feed_live: bool,
    /// Alerta que pintan las fuentes «Alertas de Twitch».
    alert: twitch_alerts::Shown,
    /// Capas de esas fuentes del último `compose` (ver `take_twitch_layers`).
    twitch_layers: Vec<Layer>,
    twitch_preview_only: bool,
}

/// Texturas libres que se guardan como mucho.
const FREE_TEXTURES_MAX: usize = 48;

fn layer_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    (vertex, fragment): (&str, &str),
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vertex),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn uniform_entry(dynamic: bool, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: std::num::NonZeroU64::new(size),
        },
        count: None,
    }
}

impl MetalResources {
    pub fn prepare() -> Option<Self> {
        let start = std::time::Instant::now();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::DX12, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| log::warn!("GPU: no hay adaptador Direct3D 12: {e}"))
        .ok()?;
        let name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("midulive"),
            ..Default::default()
        }))
        .map_err(|e| log::warn!("GPU: no se pudo abrir {name}: {e}"))
        .ok()?;
        device.on_uncaptured_error(Arc::new(|error| log::error!("GPU: {error}")));
        let shader = |source: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) })
        };
        let (layer_module, box_module) = (shader(LAYER_SHADER), shader(BOX_SHADER));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("capa"),
            entries: &[uniform_entry(true, UNIFORMS_SIZE), texture_entry(1), texture_entry(2), texture_entry(3), sampler_entry(4)],
        });
        let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reducción"),
            entries: &[uniform_entry(false, 16), texture_entry(1), sampler_entry(2)],
        });
        let pipeline_layout = |layout: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(layout)],
                ..Default::default()
            })
        };
        let (layers_layout, box_layout) = (pipeline_layout(&layout), pipeline_layout(&reduce_layout));
        let blend = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let entry = ("layer_vertex", "layer_fragment");
        let pipeline_y = layer_pipeline(&device, &layers_layout, &layer_module, wgpu::TextureFormat::R8Unorm, blend, entry);
        let pipeline_cbcr = layer_pipeline(&device, &layers_layout, &layer_module, wgpu::TextureFormat::Rg8Unorm, blend, entry);
        let reduce = [wgpu::TextureFormat::Bgra8Unorm, wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm]
            .map(|format| (format, layer_pipeline(&device, &box_layout, &box_module, format, None, ("box_vertex", "box_fragment"))));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let dummy = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                Default::default(),
                &[0, 0, 0, 0],
            )
            .create_view(&Default::default());
        let align = (device.limits().min_uniform_buffer_offset_alignment as usize).max(UNIFORMS_SIZE as usize).next_power_of_two();
        if super::frame_timings_enabled() {
            log::info!("Preparación de la GPU ({name}): {:.2} ms", start.elapsed().as_secs_f64() * 1000.0);
        }
        let gpu = Gpu { device, queue, name, layout, pipeline_y, pipeline_cbcr, reduce_layout, reduce, sampler, dummy, align };
        Some(Self { gpu: Arc::new(gpu) })
    }
}

impl Compositor {
    pub fn new(metal: MetalResources) -> Self {
        Self {
            metal,
            canvas: (0, 0),
            out_pool: None,
            preview_pool: None,
            card_pool: None,
            uploads: HashMap::new(),
            free_textures: Vec::new(),
            in_flight: Vec::new(),
            frame_no: 0,
            cache: ImageCache::default(),
            seen_loaded_seq: 0,
            reduced_pool: Vec::new(),
            warned_format: false,
            native_sizes: HashMap::new(),
            sizes_changed: false,
            chat: None,
            chat_since: None,
            chat_leaving: None,
            clock: std::time::Instant::now(),
            chat_settling: false,
            chat_rect: None,
            feeds: HashMap::new(),
            feed_messages: Default::default(),
            feed_live: false,
            alert: Default::default(),
            twitch_layers: Vec::new(),
            twitch_preview_only: false,
        }
    }

    /// Tarjeta gráfica con la que compone.
    pub fn renderer(&self) -> super::gpu::Renderer {
        super::gpu::Renderer::Metal { name: self.metal.gpu.name.clone(), registry_id: 0 }
    }

    pub fn set_canvas(&mut self, width: u32, height: u32) {
        if self.canvas != (width, height) {
            self.canvas = (width, height);
            self.out_pool = None;
        }
    }

    pub fn release_unused_pools(&mut self, program: bool, preview: bool) {
        if !program {
            self.out_pool = None;
        }
        if !preview {
            self.preview_pool = None;
        }
        if !program && !preview {
            self.card_pool = None;
            self.feeds.clear();
            self.uploads.clear();
            self.free_textures.clear();
            self.reduced_pool.clear();
        }
    }

    /// Al acabar el fundido sólo sobran los buffers intermedios. CoreVideo
    /// conserva las superficies que sigue usando el preview o VideoToolbox.
    pub fn finish_transition(&self) {
        for pool in self.out_pool.iter().chain(&self.preview_pool) {
            pool.release_unused();
        }
    }

    /// Usa la caché de imágenes de `other` (deben componer en el mismo hilo).
    pub fn share_images(&mut self, other: &Compositor) {
        self.cache = other.cache.clone();
    }

    /// Ambos lienzos están inactivos. Al despertar se resolverá la escena actual.
    pub fn clear_images(&self) {
        self.cache.borrow_mut().clear();
    }

    /// Conserva el tamaño de las fuentes de ambas escenas para el editor.
    /// Sólo los ids con valor true siguen mostrando una imagen en algún lienzo.
    pub fn retain_sources(&mut self, keep: &HashMap<u64, bool>, chat: Option<std::sync::Arc<ChatHighlight>>) {
        self.feeds.retain(|id, _| keep.get(id) == Some(&true));
        let chat_changed = self.chat != chat;
        let now = std::time::Instant::now();
        let same_message = matches!((&self.chat, &chat), (Some(old), Some(new)) if old.key == new.key);
        if chat_changed && !same_message {
            let pose = self.chat_entrance();
            if let Some(old) = self.chat.take().filter(|_| pose.opacity > 0.0) {
                self.chat_leaving = Some((old, self.clock, pose));
            }
            let free = self.chat_leaving.as_ref().map_or(self.clock, |(_, since, _)| self.clock.max(*since + CHAT_EXIT));
            self.chat_since = chat.is_some().then_some(free);
            self.chat_settling = true;
        }
        self.chat = chat;
        let mut cache = self.cache.borrow_mut();
        cache.retain(|id, entries| {
            if keep.get(id) == Some(&true) {
                entries.iter_mut().for_each(|e| e.hidden_since = None);
                return true;
            }
            // Las cuentas atrás y el chat cambian solos: no merece la pena guardarlos.
            entries.retain(|e| e.detail == ImageDetail::Static && e.raster.is_some());
            entries.iter_mut().for_each(|e| _ = e.hidden_since.get_or_insert(now));
            !entries.is_empty()
        });
        evict_hidden(&mut cache, HIDDEN_IMAGES_BYTES);
        drop(cache);
        let previous = self.native_sizes.len();
        self.native_sizes.retain(|id, _| keep.contains_key(id));
        self.sizes_changed |= self.native_sizes.len() != previous;
    }

    fn note_size(&mut self, id: u64, size: (f32, f32)) {
        self.sizes_changed |= self.native_sizes.insert(id, size) != Some(size);
    }

    pub fn take_sizes_changed(&mut self) -> bool {
        std::mem::take(&mut self.sizes_changed)
    }

    /// Resuelve la escena en una lista de capas (no renderiza aún).
    #[cfg(test)]
    pub fn compose(&mut self, scene: &Scene, frame_for: impl FnMut(usize) -> Option<SourceFrame>) -> Vec<Layer> {
        self.compose_at(scene, crate::config::now_ms(), frame_for)
    }

    pub fn compose_at(
        &mut self,
        scene: &Scene,
        now_ms: u64,
        mut frame_for: impl FnMut(usize) -> Option<SourceFrame>,
    ) -> Vec<Layer> {
        self.seen_loaded_seq = self.cache.borrow().loaded_seq;
        self.chat_rect = None;
        let mut layers = Vec::with_capacity(scene.sources.len());
        for (index, source) in scene.sources.iter().enumerate() {
            if !source.visible || source.w < 1.0 || source.h < 1.0 || source.opacity <= 0.001 {
                // Puede seguir viéndose en el otro lienzo: aquí ya no hay que prepararla.
                self.feeds.remove(&source.id);
                continue;
            }
            let frame = match &source.kind {
                SourceKind::TwitchAlerts(style) => {
                    self.compose_twitch_alerts(source, style);
                    continue;
                }
                SourceKind::ChatFeed(style) => {
                    self.note_size(source.id, (source.w, source.h));
                    let feed = self.feeds.entry(source.id).or_insert_with(|| chat_feed::Feed::new(style));
                    feed.draw(source, style, self.feed_live, &mut layers);
                    continue;
                }
                SourceKind::Color { rgb } => {
                    self.note_size(source.id, (source.w, source.h));
                    layers.push(Layer {
                        content: LayerContent::Color(*rgb),
                        x: source.x,
                        y: source.y,
                        w: source.w,
                        h: source.h,
                        opacity: source.opacity,
                        region: FULL_REGION,
                        fx: LayerFx::default(),
                    });
                    continue;
                }
                SourceKind::Image { path } => {
                    let loaded = self.file_image(source, path);
                    self.seen_loaded_seq = self.cache.borrow().loaded_seq;
                    loaded.map(|image| (LayerFrame::Raster(image), None))
                }
                SourceKind::Text { text, size, rgb } => {
                    self.cached(source, ImageDetail::Static, |this| {
                        appkit_text(|| this.rasterize_card_pooled(&text_card(text, *size, *rgb)?))
                    })
                    .map(|image| (LayerFrame::Raster(image), None))
                }
                SourceKind::Countdown(countdown) => {
                    let detail = ImageDetail::Countdown {
                        seconds: countdown.remaining_secs(now_ms),
                        finished: countdown.is_finished(now_ms),
                    };
                    self.cached(source, detail, |this| {
                        appkit_text(|| {
                            this.rasterize_card_pooled(&countdown_card(&countdown.display_text(now_ms), &countdown.style)?)
                        })
                    })
                    .map(|image| (LayerFrame::Raster(image), None))
                }
                SourceKind::Chat(style) => {
                    let Some((chat, pose)) = self.shown_chat() else {
                        // Ya se ha ido (o no había): sobra su tarjeta.
                        self.cache.borrow_mut().remove(&source.id);
                        continue;
                    };
                    let wrap = source.w.max(120.0);
                    let drawing = std::time::Instant::now();
                    let mut drawn = false;
                    let image = self.cached(source, ImageDetail::Chat(chat.clone(), wrap), |this| {
                        drawn = true;
                        appkit_text(|| this.rasterize_card_pooled(&chat_card(&chat, style, wrap)?))
                    });
                    // Lo que tarda en dibujarse no se descuenta de su entrada: no la empieza a saltos.
                    if drawn && let Some(since) = &mut self.chat_since {
                        *since += drawing.elapsed();
                    }
                    let Some(frame) = image else { continue };
                    let (iw, ih) = (frame.buffer.width() as f32, frame.buffer.height() as f32);
                    if iw < 1.0 || ih < 1.0 {
                        continue;
                    }
                    self.note_size(source.id, (iw, ih));
                    // Si no cabe en su rectángulo, se reduce.
                    let fit = (source.w / iw).min(source.h / ih).min(1.0);
                    // Sólo se desplaza: cambiar el tamaño del texto en cada fotograma lo hace temblar.
                    let opacity = source.opacity * pose.opacity;
                    // En horizontal va pegado al borde inferior izquierdo del rectángulo (crece
                    // hacia arriba); en vertical, centrado en él.
                    let vertical = self.canvas.1 > self.canvas.0;
                    let place = |w: f32, h: f32| {
                        if vertical {
                            (source.x + (source.w - w) / 2.0, source.y + (source.h - h) / 2.0)
                        } else {
                            (source.x, source.y + source.h - h)
                        }
                    };
                    let (w, h) = (iw * fit, ih * fit);
                    let (x, y) = place(w, h);
                    if self.chat.is_some() {
                        self.chat_rect = Some((x, y, w, h));
                    }
                    let y = y + pose.drop * (h * 0.4).clamp(16.0, 64.0);
                    // Sombra suave con la forma de la tarjeta, para que se lea sobre lo que tape.
                    let size = style.size.clamp(8.0, 400.0) * fit;
                    let radius = (size as f64 * CHAT_RADIUS) as f32;
                    let blur = (size * 0.6).clamp(6.0, 48.0);
                    layers.push(Layer {
                        content: LayerContent::Color(0),
                        x: x - blur * 1.5,
                        y: y - blur * 1.5 + blur * 0.45,
                        w: w + blur * 3.0,
                        h: h + blur * 3.0,
                        opacity,
                        region: FULL_REGION,
                        fx: LayerFx {
                            shape: Some(Shape { w, h, radius, border: 0.0, border_rgb: 0 }),
                            shadow: Some((blur, 0.45)),
                            ..LayerFx::default()
                        },
                    });
                    layers.push(Layer {
                        content: LayerContent::Frame(LayerFrame::Raster(frame)),
                        x,
                        y,
                        w,
                        h,
                        opacity,
                        region: FULL_REGION,
                        fx: LayerFx::default(),
                    });
                    continue;
                }
                SourceKind::Display { .. }
                | SourceKind::Window { .. }
                | SourceKind::Camera { .. }
                | SourceKind::Video { .. }
                | SourceKind::Browser(_) => frame_for(index).map(|s| (LayerFrame::Live(s.frame), s.person)),
            };
            let Some((frame, person)) = frame else { continue };
            let (iw, ih) = (frame.buffer().width() as f32, frame.buffer().height() as f32);
            if iw < 1.0 || ih < 1.0 {
                continue;
            }
            // Se guarda el tamaño sin recortar: es la referencia del recorte.
            self.note_size(source.id, (iw, ih));
            // "Contain": la parte visible nunca se deforma dentro de su rectángulo.
            let ((x, y, w, h), _) = contain(source.rect(), source.crop.visible((iw, ih)));
            let region = source.crop.uv((iw, ih));
            let effects = &source.effects;
            let person = person.filter(|_| effects.remove_background);
            let radius = match effects.mask {
                Mask::None => 0.0,
                Mask::Rounded => effects.radius.max(0.0),
                Mask::Circle => 1.0e6,
            };
            let border = effects.border_width.clamp(0.0, w.min(h) / 2.0);
            // El círculo es de verdad un círculo, centrado en la imagen (no una cápsula).
            let (shape_w, shape_h) = if effects.mask == Mask::Circle { (w.min(h), w.min(h)) } else { (w, h) };
            let shape = Shape { w: shape_w, h: shape_h, radius, border, border_rgb: effects.border_rgb };
            if effects.shadow {
                let blur = (w.min(h) * 0.05).clamp(6.0, 48.0);
                let dy = blur * 0.45;
                // La silueta de la persona proyecta su sombra en el mismo rectángulo;
                // la forma, en uno ampliado para que quepa el desenfoque.
                let (sx, sy, sw, sh) = if person.is_some() {
                    (x, y + dy, w, h)
                } else {
                    (x - blur * 1.5, y - blur * 1.5 + dy, w + blur * 3.0, h + blur * 3.0)
                };
                layers.push(Layer {
                    content: LayerContent::Color(0),
                    x: sx,
                    y: sy,
                    w: sw,
                    h: sh,
                    opacity: source.opacity,
                    region,
                    fx: LayerFx { person: person.clone(), shape: Some(shape), shadow: Some((blur, 0.5)) },
                });
            }
            let shaped = effects.mask != Mask::None || border > 0.0;
            layers.push(Layer {
                content: LayerContent::Frame(frame),
                x,
                y,
                w,
                h,
                opacity: source.opacity,
                region,
                fx: LayerFx { person, shape: shaped.then_some(shape), shadow: None },
            });
        }
        // Con la animación acabada, esto ya es su estado final.
        self.chat_settling &= self.chat_animating();
        self.alert.settling &= self.alert.animating(self.clock);
        layers
    }

    fn cached(
        &mut self,
        source: &Source,
        detail: ImageDetail,
        make: impl FnOnce(&mut Self) -> Option<PixelBuffer>,
    ) -> Option<std::rc::Rc<Raster>> {
        if let Some(entries) = self.cache.borrow_mut().get_mut(&source.id) {
            if let Some(hit) = entries.iter().find(|e| e.kind == source.kind && e.detail == detail) {
                return hit.raster.clone();
            }
            // Sólo el chat y las alertas tienen dos variantes simultáneas (ancho por lienzo).
            // Suelta el mensaje o el segundo de la cuenta atrás anterior antes de rasterizar el nuevo.
            entries.retain(|e| match (&e.detail, &detail) {
                (ImageDetail::Chat(old, _), ImageDetail::Chat(new, _)) => old == new && e.kind == source.kind,
                (ImageDetail::TwitchAlert(old, _), ImageDetail::TwitchAlert(new, _)) => {
                    old == new && e.kind == source.kind
                }
                _ => false,
            });
            if entries.len() == 2 {
                entries.remove(0);
            }
        }
        let raster = make(self).map(|buffer| std::rc::Rc::new(Raster { buffer, texture: Default::default() }));
        self.cache.borrow_mut().entry(source.id).or_default().push(CachedImage {
            kind: source.kind.clone(), detail, raster: raster.clone(), hidden_since: None, loading: None,
        });
        raster
    }

    /// Imagen de archivo. Decodificarla tarda decenas de ms (una 4K, unos 70):
    /// se hace en otro hilo para que su primera aparición no se coma frames del
    /// directo. Mientras tanto no se dibuja y `waiting_for_images` pide seguir componiendo.
    fn file_image(&mut self, source: &Source, path: &str) -> Option<std::rc::Rc<Raster>> {
        let mut cache = self.cache.borrow_mut();
        let mut finished = false;
        let out = 'lookup: {
            let entries = cache.entry(source.id).or_default();
            if let Some(entry) = entries.iter_mut().find(|e| e.kind == source.kind && e.detail == ImageDetail::Static) {
                if let Some(loading) = &entry.loading {
                    match loading.try_recv() {
                        Ok(buffer) => {
                            entry.raster =
                                buffer.map(|buffer| std::rc::Rc::new(Raster { buffer, texture: Default::default() }));
                            finished = true;
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break 'lookup None,
                        // No se pudo leer: como un archivo que no existe.
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => finished = true,
                    }
                    entry.loading = None;
                }
                break 'lookup entry.raster.clone();
            }
            // Otra imagen en esta fuente: la anterior ya no sirve.
            entries.clear();
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let path = path.to_string();
            DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(DispatchQoS::Utility)).exec_async(move || {
                let _ = tx.send(load_raster(&path));
            });
            entries.push(CachedImage {
                kind: source.kind.clone(),
                detail: ImageDetail::Static,
                raster: None,
                hidden_since: None,
                loading: Some(rx),
            });
            None
        };
        if finished {
            cache.loaded_seq = cache.loaded_seq.wrapping_add(1);
        }
        out
    }

    /// ¿Falta por llegar alguna imagen de archivo? Hasta entonces hay que
    /// volver a componer aunque no cambie nada más.
    pub fn waiting_for_images(&self) -> bool {
        self.cache.borrow().values().flatten().any(|e| e.loading.is_some())
    }

    /// ¿Llegó alguna imagen en segundo plano que este lienzo aún no ha compuesto?
    pub fn has_fresh_images(&self) -> bool {
        self.cache.borrow().loaded_seq != self.seen_loaded_seq
    }

    /// Pone en hora las animaciones del mensaje del chat: `tick` es el instante del fotograma.
    pub fn set_clock(&mut self, tick: std::time::Instant) {
        self.clock = tick;
    }

    /// Por dónde va la entrada del mensaje del chat.
    fn chat_entrance(&self) -> ChatPose {
        self.chat_since.map_or(ChatPose::RESTED, |since| ChatPose::entering(self.clock.saturating_duration_since(since)))
    }

    /// El mensaje del chat que toca pintar y dónde: el que se está yendo o, en
    /// cuanto deja el sitio, el actual.
    fn shown_chat(&self) -> Option<(std::sync::Arc<ChatHighlight>, ChatPose)> {
        if let Some((chat, since, from)) = &self.chat_leaving
            && let Some(pose) = from.leaving(self.clock.saturating_duration_since(*since))
        {
            return Some((chat.clone(), pose));
        }
        self.chat.as_ref().map(|chat| (chat.clone(), self.chat_entrance()))
    }

    /// El mensaje del chat o la alerta de Twitch siguen entrando o saliendo: hay
    /// que componer cada frame aunque no cambie nada más.
    pub fn animating(&self) -> bool {
        self.chat_animating() || self.alert.animating(self.clock)
    }

    fn chat_animating(&self) -> bool {
        match &self.chat {
            Some(_) => self.chat_since.is_some_and(|since| self.clock < since + CHAT_ENTRANCE),
            None => self.chat_leaving.as_ref().is_some_and(|(_, since, _)| self.clock < *since + CHAT_EXIT),
        }
    }

    /// Pone al día las fuentes «Chat» con los últimos mensajes. Devuelve si hay
    /// que volver a componer. Se llama en cada tick: sin novedades no hace nada.
    pub fn update_feeds(&mut self, messages: &std::sync::Arc<Vec<ChatMessage>>, live: bool) -> bool {
        let changed = live != self.feed_live || !std::sync::Arc::ptr_eq(messages, &self.feed_messages);
        if changed {
            self.feed_messages = messages.clone();
            self.feed_live = live;
        }
        let mut render = false;
        for feed in self.feeds.values_mut() {
            render |= feed.update(messages, live, changed);
        }
        render
    }

    /// Sigue pendiente de componer el estado final reposado (dentro o fuera del todo).
    pub fn needs_chat_settle(&self) -> bool {
        self.chat_settling || self.alert.settling
    }

    fn rasterize_card_pooled(&mut self, card: &Card) -> Option<PixelBuffer> {
        rasterize_card_with_pool(card, &mut self.card_pool)
    }
}

/// Imagen de disco en un buffer BGRA premultiplicado.
fn load_raster(path: &str) -> Option<PixelBuffer> {
    let image = load_image(path)?;
    buffer_from(&image.pixmap)
}

fn buffer_from(pixmap: &Pixmap) -> Option<PixelBuffer> {
    let (w, h) = (pixmap.width(), pixmap.height());
    if w > 16384 || h > 16384 {
        return None;
    }
    let mut buffer = platform::cv::PixelBufferMut::new(w as usize, h as usize, kCVPixelFormatType_32BGRA, ColorMatrix::Bt709)?;
    buffer.copy_plane(0, &to_bgra(pixmap), w as usize * 4).then(|| buffer.into_shared())
}

fn load_image(path: &str) -> Option<Arc<CGImage>> {
    if path.is_empty() || !std::path::Path::new(path).is_file() {
        return None;
    }
    super::paint::load_image(path)
}

/// Tamaño en píxeles de una imagen en disco (ya girada según su EXIF).
pub fn image_size(path: &str) -> Option<(f32, f32)> {
    use image::ImageDecoder;
    use image::metadata::Orientation;
    if path.is_empty() || !std::path::Path::new(path).is_file() {
        return None;
    }
    let mut decoder = image::ImageReader::open(path).ok()?.with_guessed_format().ok()?.into_decoder().ok()?;
    let (w, h) = decoder.dimensions();
    let turned = matches!(
        decoder.orientation(),
        Ok(Orientation::Rotate90 | Orientation::Rotate270 | Orientation::Rotate90FlipH | Orientation::Rotate270FlipH)
    );
    Some(if turned { (h as f32, w as f32) } else { (w as f32, h as f32) })
}

/// Frame NV12 (el preview) como imagen BGRA para la interfaz.
pub fn bgra_frame(frame: &PixelBuffer) -> Option<image::Frame> {
    let (w, h) = (frame.width(), frame.height());
    let lock = frame.lock_read()?;
    let (luma, chroma) = (lock.plane(0)?, lock.plane(1)?);
    let video = frame.pixel_format() == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    let bt601 = frame.is_bt601();
    // Coeficientes en punto fijo (×1024).
    let (rv, gu, gv, bu) = if bt601 { (1436, 352, 731, 1815) } else { (1613, 192, 479, 1900) };
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        let (ys, cs) = (luma.row(y, w), chroma.row(y / 2, w.div_ceil(2) * 2));
        for x in 0..w {
            let mut l = i32::from(ys[x]) * 1024;
            let (mut u, mut v) = (i32::from(cs[x & !1]) - 128, i32::from(cs[x | 1]) - 128);
            if video {
                l = (i32::from(ys[x]) - 16) * 1192;
                u = u * 1167 / 1024;
                v = v * 1167 / 1024;
            }
            let px = &mut out[(y * w + x) * 4..][..4];
            px[0] = ((l + bu * u) >> 10).clamp(0, 255) as u8;
            px[1] = ((l - gu * u - gv * v) >> 10).clamp(0, 255) as u8;
            px[2] = ((l + rv * v) >> 10).clamp(0, 255) as u8;
            px[3] = 255;
        }
    }
    Some(image::Frame::new(image::RgbaImage::from_raw(w as u32, h as u32, out)?))
}

/// Guarda un frame (NV12 o BGRA) como PNG.
pub fn write_png(frame: &PixelBuffer, path: &str) -> Result<(), String> {
    let (w, h) = (frame.width(), frame.height());
    let lock = frame.lock_read().ok_or("buffer ilegible")?;
    let mut rgb = vec![0u8; w * h * 3];
    let format = frame.pixel_format();
    if format == kCVPixelFormatType_32BGRA {
        let plane = lock.plane(0).ok_or("sin plano")?;
        for y in 0..h {
            for (x, p) in plane.row(y, w * 4).chunks_exact(4).enumerate() {
                let a = u32::from(p[3]).max(1);
                for (c, v) in [p[2], p[1], p[0]].into_iter().enumerate() {
                    rgb[(y * w + x) * 3 + c] = (u32::from(v) * 255 / a).min(255) as u8;
                }
            }
        }
    } else {
        let (luma, chroma) = (lock.plane(0).ok_or("sin luma")?, lock.plane(1).ok_or("sin croma")?);
        let video = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        let bt601 = frame.is_bt601();
        for y in 0..h {
            let (ys, cs) = (luma.row(y, w), chroma.row(y / 2, w.div_ceil(2) * 2));
            for x in 0..w {
                let mut l = f32::from(ys[x]) / 255.0;
                let (mut cb, mut cr) = (f32::from(cs[x / 2 * 2]) / 255.0 - 0.5, f32::from(cs[x / 2 * 2 + 1]) / 255.0 - 0.5);
                if video {
                    l = (l - 16.0 / 255.0) * 255.0 / 219.0;
                    cb *= 255.0 / 224.0;
                    cr *= 255.0 / 224.0;
                }
                let v = if bt601 {
                    [l + 1.402 * cr, l - 0.3441 * cb - 0.7141 * cr, l + 1.772 * cb]
                } else {
                    [l + 1.5748 * cr, l - 0.1873 * cb - 0.4681 * cr, l + 1.8556 * cb]
                };
                for (c, v) in v.into_iter().enumerate() {
                    rgb[(y * w + x) * 3 + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
    }
    image::save_buffer(path, &rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())
}

impl Compositor {
    fn gpu(&self) -> Arc<Gpu> {
        self.metal.gpu.clone()
    }

    /// Renderiza las capas en `target`: la salida de programa a resolución de
    /// lienzo (NV12 rango vídeo BT.709, para el codificador) o el preview a su
    /// tamaño en pantalla (NV12 rango completo BT.601).
    pub fn render(&mut self, layers: &[Layer], target: Target) -> Option<PixelBuffer> {
        self.render_frame(layers, target, None).map(|(frame, _)| frame)
    }

    /// La previsualización opcional lee los mismos planos que acaba de escribir
    /// la GPU. Ambos trabajos se completan antes de publicar cualquiera de los dos.
    pub fn render_frame(
        &mut self,
        layers: &[Layer],
        target: Target,
        preview_size: Option<(u32, u32)>,
    ) -> Option<(PixelBuffer, Option<PixelBuffer>)> {
        let frame = self.submit_frame(layers, target, preview_size).and_then(|p| self.complete_render(p));
        // Un fallo en la conversión opcional no debe estropear el fotograma de emisión.
        frame.or_else(|| preview_size.and_then(|_| self.render(layers, target).map(|frame| (frame, None))))
    }

    /// Encola la composición de un fotograma en la GPU sin esperar aún.
    pub fn submit_frame(
        &mut self,
        layers: &[Layer],
        target: Target,
        preview_size: Option<(u32, u32)>,
    ) -> Option<PendingRender> {
        let encoder = self.gpu().device.create_command_encoder(&Default::default());
        self.commit_frame(layers, target, preview_size, encoder)
    }

    /// Las escenas intermedias, el fundido y su preview comparten un envío.
    #[cfg(test)]
    pub fn render_transition(
        &mut self,
        first: &[Layer],
        second: Option<&[Layer]>,
        opacity: f32,
        target: Target,
        preview_size: Option<(u32, u32)>,
    ) -> Option<(PixelBuffer, Option<PixelBuffer>)> {
        let pending = self.submit_transition(first, second, opacity, target, preview_size)?;
        self.complete_render(pending)
    }

    pub fn submit_transition(
        &mut self,
        first: &[Layer],
        second: Option<&[Layer]>,
        opacity: f32,
        target: Target,
        preview_size: Option<(u32, u32)>,
    ) -> Option<PendingRender> {
        let mut encoder = self.gpu().device.create_command_encoder(&Default::default());
        let Some(first_planes) = self.encode_layers(first, target, &mut encoder) else {
            self.recycle_in_flight();
            return None;
        };
        let second_planes = match second {
            Some(layers) => match self.encode_layers(layers, target, &mut encoder) {
                Some(v) => Some(v),
                None => {
                    self.recycle_in_flight();
                    return None;
                }
            },
            None => None,
        };
        let mut layers = arrayvec::ArrayVec::<Layer, 2>::new();
        let format = target.format();
        let first_opacity = if second_planes.is_some() { 1.0 } else { opacity };
        layers.push(self.full_canvas_layer(LayerContent::Rendered(first_planes, format), first_opacity));
        if let Some(planes) = second_planes {
            layers.push(self.full_canvas_layer(LayerContent::Rendered(planes, format), opacity));
        }
        self.commit_frame(&layers, target, preview_size, encoder)
    }

    /// Tamaño (par) de los planos de destino de `target`.
    fn target_size(&self, target: Target) -> (u32, u32) {
        match target {
            Target::Program => (self.canvas.0 & !1, self.canvas.1 & !1),
            Target::Preview(pw, ph) => (pw.max(16) & !1, ph.max(16) & !1),
        }
    }

    fn encode_layers(&mut self, layers: &[Layer], target: Target, encoder: &mut wgpu::CommandEncoder) -> Option<[Texture; 2]> {
        let (w, h) = self.target_size(target);
        if w < 2 || h < 2 {
            return None;
        }
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let planes = [
            self.texture(wgpu::TextureFormat::R8Unorm, w, h, usage),
            self.texture(wgpu::TextureFormat::Rg8Unorm, w / 2, h / 2, usage),
        ];
        self.in_flight.extend(planes.iter().cloned());
        self.draw(layers, &planes, encoder, target.format())?;
        Some(planes)
    }

    fn commit_frame(
        &mut self,
        layers: &[Layer],
        target: Target,
        preview_size: Option<(u32, u32)>,
        mut encoder: wgpu::CommandEncoder,
    ) -> Option<PendingRender> {
        debug_assert!(preview_size.is_none() || target == Target::Program);
        let Some(targets) = self.encode_layers(layers, target, &mut encoder) else {
            self.recycle_in_flight();
            return None;
        };
        let Some(buffer) = self.output_buffer(target) else {
            self.recycle_in_flight();
            return None;
        };
        let output = (buffer, self.read_planes(&mut encoder, &targets));
        let preview = preview_size.and_then(|(w, h)| {
            let layer = self.full_canvas_layer(LayerContent::Rendered(targets, target.format()), 1.0);
            let dest = self.encode_layers(&[layer], Target::Preview(w, h), &mut encoder)?;
            let buffer = self.output_buffer(Target::Preview(w, h))?;
            Some((buffer, self.read_planes(&mut encoder, &dest)))
        });
        let index = self.gpu().queue.submit([encoder.finish()]);
        self.frame_no += 1;
        Some(PendingRender { index, output, preview, textures: std::mem::take(&mut self.in_flight) })
    }

    pub fn complete_render(&mut self, pending: PendingRender) -> Option<(PixelBuffer, Option<PixelBuffer>)> {
        let gpu = self.gpu();
        let PendingRender { index, output, preview, textures } = pending;
        let reads: Vec<&Readback> = output.1.iter().chain(preview.iter().flat_map(|p| p.1.iter())).collect();
        let mapped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        for read in &reads {
            let mapped = mapped.clone();
            read.buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                if result.is_ok() {
                    mapped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
        let waited = gpu.device.poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        self.recycle(textures);
        self.evict_uploads();
        if waited.is_err() || mapped.load(std::sync::atomic::Ordering::Relaxed) != reads.len() {
            log::warn!("GPU: el fotograma no terminó ({waited:?})");
            return None;
        }
        let finish = |(mut buffer, planes): (platform::cv::PixelBufferMut, [Readback; 2])| -> Option<PixelBuffer> {
            for (index, read) in planes.iter().enumerate() {
                let ok = match read.buffer.slice(..).get_mapped_range() {
                    Ok(view) => buffer.copy_plane(index, &view, read.stride),
                    Err(_) => false,
                };
                read.buffer.unmap();
                if !ok {
                    return None;
                }
            }
            Some(buffer.into_shared())
        };
        let frame = finish(output)?;
        Some((frame, preview.and_then(finish)))
    }

    /// Buffer NV12 de CPU al que se copia el resultado.
    fn output_buffer(&mut self, target: Target) -> Option<platform::cv::PixelBufferMut> {
        let (w, h) = self.target_size(target);
        let (pool, format, matrix) = match target {
            Target::Program => (&mut self.out_pool, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, ColorMatrix::Bt709),
            Target::Preview(..) => (&mut self.preview_pool, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, ColorMatrix::Bt601),
        };
        if pool.as_ref().is_none_or(|p| (p.width, p.height) != (w, h)) {
            *pool = BufferPool::new(w, h, format, matrix);
        }
        pool.as_ref()?.next_mut()
    }

    /// Copia los planos de destino a buffers legibles desde la CPU.
    // ponytail: un buffer de lectura nuevo por plano y fotograma; reutilizarlos si pesa.
    fn read_planes(&self, encoder: &mut wgpu::CommandEncoder, planes: &[Texture; 2]) -> [Readback; 2] {
        let gpu = &self.metal.gpu;
        [(&planes[0], 1u32), (&planes[1], 2)].map(|(texture, bpp)| {
            let stride = (texture.width() * bpp).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(stride) * u64::from(texture.height()),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: None },
                },
                texture.size(),
            );
            Readback { buffer, stride: stride as usize }
        })
    }

    /// Una textura libre del formato y tamaño pedidos, o una nueva.
    fn texture(&mut self, format: wgpu::TextureFormat, width: u32, height: u32, usage: wgpu::TextureUsages) -> Texture {
        let reusable = |t: &Texture| t.format() == format && (t.width(), t.height()) == (width, height) && t.usage() == usage;
        if let Some(i) = self.free_textures.iter().position(reusable) {
            return self.free_textures.swap_remove(i);
        }
        self.metal.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn recycle(&mut self, textures: Vec<Texture>) {
        self.free_textures.extend(textures);
        let excess = self.free_textures.len().saturating_sub(FREE_TEXTURES_MAX);
        self.free_textures.drain(..excess);
    }

    fn recycle_in_flight(&mut self) {
        let textures = std::mem::take(&mut self.in_flight);
        self.recycle(textures);
    }

    /// Los frames que ya no se usan dejan sus texturas libres.
    fn evict_uploads(&mut self) {
        let now = self.frame_no;
        let stale: Vec<usize> = self.uploads.iter().filter(|(_, u)| u.used + 2 < now).map(|(id, _)| *id).collect();
        for id in stale {
            if let Some(upload) = self.uploads.remove(&id) {
                self.recycle(upload.textures);
            }
        }
    }

    /// Sube (una vez por buffer) los planos de un frame en vivo.
    fn live_textures(&mut self, frame: &PixelBuffer) -> Option<Vec<Texture>> {
        let id = frame.id();
        if let Some(upload) = self.uploads.get_mut(&id) {
            upload.used = self.frame_no;
            return Some(upload.textures.clone());
        }
        let formats: &[wgpu::TextureFormat] = match frame.pixel_format() {
            f if f == kCVPixelFormatType_32BGRA => &[wgpu::TextureFormat::Bgra8Unorm],
            f if f == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange => {
                &[wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm]
            }
            f if f == FORMAT_GRAY8 => &[wgpu::TextureFormat::R8Unorm],
            _ => return None,
        };
        let lock = frame.lock_read()?;
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let mut textures = Vec::with_capacity(formats.len());
        for (index, format) in formats.iter().enumerate() {
            let plane = lock.plane(index)?;
            let texture = self.texture(*format, plane.width as u32, plane.height as u32, usage);
            self.write_plane(&texture, plane.data, plane.stride);
            textures.push(texture);
        }
        drop(lock);
        self.uploads.insert(id, Upload { _buffer: frame.clone(), textures: textures.clone(), used: self.frame_no });
        Some(textures)
    }

    fn write_plane(&self, texture: &Texture, data: &[u8], stride: usize) {
        self.metal.gpu.queue.write_texture(
            texture.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride as u32), rows_per_image: None },
            texture.size(),
        );
    }

    /// Textura (compartida por ambos lienzos) de una imagen rasterizada.
    fn raster_texture(&self, buffer: &PixelBuffer) -> Option<Texture> {
        let lock = buffer.lock_read()?;
        let plane = lock.plane(0)?;
        let texture = self.metal.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: plane.width as u32, height: plane.height as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.write_plane(&texture, plane.data, plane.stride);
        Some(texture)
    }

    /// Capa que cubre todo el lienzo con `frame` (un render anterior).
    pub fn full_layer(&self, frame: PixelBuffer, opacity: f32) -> Layer {
        self.full_canvas_layer(LayerContent::Frame(LayerFrame::Live(frame)), opacity)
    }

    fn full_canvas_layer(&self, content: LayerContent, opacity: f32) -> Layer {
        Layer {
            content,
            x: 0.0,
            y: 0.0,
            w: self.canvas.0 as f32,
            h: self.canvas.1 as f32,
            opacity,
            region: FULL_REGION,
            fx: LayerFx::default(),
        }
    }

    /// Preview a partir de la salida de programa ya renderizada (una sola capa).
    pub fn render_preview_from_output(&mut self, output: &PixelBuffer, pw: u32, ph: u32) -> Option<PixelBuffer> {
        let layer = self.full_layer(output.clone(), 1.0);
        self.render(&[layer], Target::Preview(pw, ph))
    }

    fn draw(&mut self, layers: &[Layer], planes: &[Texture; 2], encoder: &mut wgpu::CommandEncoder, target: Format) -> Option<()> {
        let (cw, ch) = (self.canvas.0 as f32, self.canvas.1 as f32);
        // Píxeles de destino por píxel de lienzo (para el antialias de las formas).
        let k = planes[0].width() as f32 / cw.max(1.0);
        // Una capa de color opaco que cubre todo el destino tapa por completo las anteriores.
        let background = layers.iter().enumerate().rev().find_map(|(i, layer)| {
            let LayerContent::Color(rgb) = layer.content else { return None };
            (layer.opacity >= 1.0 && layer.fx.shadow.is_none() && layer.fx.shape.is_none() && layer.fx.person.is_none()
                && layer.x <= 0.0 && layer.y <= 0.0 && layer.x + layer.w >= cw && layer.y + layer.h >= ch)
                .then_some((i + 1, rgb))
        });
        let (first, rgb) = background.unwrap_or((0, 0));
        let layers = &layers[first..];
        let mut prepared: Vec<PreparedLayer> = Vec::with_capacity(layers.len());
        for layer in layers {
            if layer.x >= cw || layer.y >= ch || layer.x + layer.w <= 0.0 || layer.y + layer.h <= 0.0 {
                continue;
            }
            let mut uniforms = Uniforms {
                rect: [
                    layer.x / cw * 2.0 - 1.0,
                    1.0 - layer.y / ch * 2.0,
                    (layer.x + layer.w) / cw * 2.0 - 1.0,
                    1.0 - (layer.y + layer.h) / ch * 2.0,
                ],
                color: [0.0; 4],
                decode: [0.0, 1.0, 1.0, layer.opacity.clamp(0.0, 1.0)],
                region: layer.region,
                modes: [0, 1, 0, 0],
                shape: [0.0; 4],
                quad: [layer.w * k, layer.h * k, 0.0, 0.0],
                border: [0.0; 4],
                fx: [0, 0, 0, i32::from(layer.region != FULL_REGION)],
            };
            if let Some(shape) = layer.fx.shape {
                uniforms.fx[0] = layer.fx.shadow.is_none() as i32;
                uniforms.shape = [shape.w * k, shape.h * k, shape.radius * k, shape.border * k];
                uniforms.border = [
                    ((shape.border_rgb >> 16) & 0xFF) as f32 / 255.0,
                    ((shape.border_rgb >> 8) & 0xFF) as f32 / 255.0,
                    (shape.border_rgb & 0xFF) as f32 / 255.0,
                    1.0,
                ];
            }
            if let Some((blur, alpha)) = layer.fx.shadow {
                uniforms.fx[2] = 1;
                uniforms.quad[2] = blur * k;
                uniforms.quad[3] = alpha;
            }
            let person = match &layer.fx.person {
                Some(mask) => self.live_textures(mask).and_then(|t| t.into_iter().next()),
                None => None,
            };
            if person.is_some() {
                uniforms.fx[1] = 1;
            }
            match &layer.content {
                LayerContent::Color(rgb) => {
                    uniforms.color = [
                        ((rgb >> 16) & 0xFF) as f32 / 255.0,
                        ((rgb >> 8) & 0xFF) as f32 / 255.0,
                        (rgb & 0xFF) as f32 / 255.0,
                        1.0,
                    ];
                    prepared.push((uniforms, None, None, person));
                }
                LayerContent::Rendered([y, cbcr], format) => {
                    uniforms.set_nv12(format.matrix == ColorMatrix::Bt601, format.video_range, false);
                    prepared.push((uniforms, Some(y.clone()), Some(cbcr.clone()), None));
                }
                LayerContent::Frame(LayerFrame::Raster(image)) => {
                    let texture = match image.texture.get() {
                        Some(texture) => texture.clone(),
                        None => {
                            let Some(texture) = self.raster_texture(&image.buffer) else { continue };
                            let _ = image.texture.set(texture.clone());
                            texture
                        }
                    };
                    uniforms.modes[0] = 1;
                    prepared.push((uniforms, Some(texture), None, person));
                }
                LayerContent::Frame(LayerFrame::Live(frame)) => {
                    let format = frame.pixel_format();
                    let p3 = frame.is_p3();
                    let Some(textures) = self.live_textures(frame) else {
                        if !self.warned_format {
                            self.warned_format = true;
                            log::warn!("Formato de píxel no soportado en una fuente: {format:#x}");
                        }
                        continue;
                    };
                    if format == kCVPixelFormatType_32BGRA {
                        uniforms.modes[0] = 1;
                        uniforms.modes[1] = 1 | (i32::from(p3) << 1);
                        prepared.push((uniforms, textures.first().cloned(), None, person));
                    } else if textures.len() == 2 {
                        uniforms.set_nv12(is_bt601(frame), format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, p3);
                        prepared.push((uniforms, textures.first().cloned(), textures.get(1).cloned(), person));
                    }
                }
            }
        }

        self.reduce_strong_downscales(&mut prepared, encoder);

        let gpu = self.gpu();
        let flags = (target.matrix == ColorMatrix::Bt709) as i32 | ((target.video_range as i32) << 1);
        let [y, cb, cr] = target.background(rgb);
        // Uniformes de todos los dibujos: primero el pase de luma, luego el de croma.
        let mut bytes = Vec::with_capacity(prepared.len().max(1) * 2 * gpu.align);
        for plane_mode in [1, 2] {
            for (uniforms, ..) in &prepared {
                let mut uniforms = *uniforms;
                uniforms.modes[2] = plane_mode;
                uniforms.modes[3] = flags;
                let start = bytes.len();
                uniforms.write(&mut bytes);
                bytes.resize(start + gpu.align, 0);
            }
        }
        bytes.resize(bytes.len().max(gpu.align), 0);
        let uniforms = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let view = |t: &Option<Texture>| t.as_ref().map(|t| t.create_view(&Default::default()));
        let bind_groups: Vec<wgpu::BindGroup> = prepared
            .iter()
            .map(|(_, tex0, tex1, person)| {
                let (v0, v1, vp) = (view(tex0), view(if tex1.is_some() { tex1 } else { tex0 }), view(person));
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &gpu.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &uniforms,
                                offset: 0,
                                size: std::num::NonZeroU64::new(UNIFORMS_SIZE),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(v0.as_ref().unwrap_or(&gpu.dummy)) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(v1.as_ref().unwrap_or(&gpu.dummy)) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(vp.as_ref().unwrap_or(&gpu.dummy)) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&gpu.sampler) },
                    ],
                })
            })
            .collect();
        let passes = [(&planes[0], &gpu.pipeline_y, [y, 0.0]), (&planes[1], &gpu.pipeline_cbcr, [cb, cr])];
        for (pass, (texture, pipeline, clear)) in passes.into_iter().enumerate() {
            let target_view = texture.create_view(&Default::default());
            let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: clear[0], g: clear[1], b: 0.0, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            render.set_pipeline(pipeline);
            for (i, group) in bind_groups.iter().enumerate() {
                let offset = ((pass * prepared.len() + i) * gpu.align) as u32;
                render.set_bind_group(0, group, &[offset]);
                render.draw(0..6, 0..1);
            }
        }
        Some(())
    }
}

/// Una capa lista para dibujar: sus uniformes y sus texturas (plano principal,
/// croma y máscara de la persona).
type PreparedLayer = (Uniforms, Option<Texture>, Option<Texture>, Option<Texture>);

/// Texturas reducidas que se conservan para los frames siguientes.
const REDUCED_POOL_MAX: usize = 6;

/// Reducción (texels de origen por píxel de destino, en el eje mayor) con la
/// que se dibujará `texture` en la capa.
fn downscale(uniforms: &Uniforms, texture: &Texture) -> f32 {
    let [u0, v0, u1, v1] = uniforms.region;
    let sx = (u1 - u0).abs() * texture.width() as f32 / uniforms.quad[0].max(1.0);
    let sy = (v1 - v0).abs() * texture.height() as f32 / uniforms.quad[1].max(1.0);
    sx.max(sy)
}

/// Factor de reducción previa (potencia de 2) que deja `scale` en 2× o menos.
fn reduction_factor(scale: f32) -> u32 {
    if scale <= 2.5 {
        return 1;
    }
    let levels = (scale / 2.0).log2().ceil().clamp(1.0, 6.0) as u32;
    1 << levels
}

impl Compositor {
    /// Las texturas que se reducen más de 2,5× se sustituyen por una copia
    /// reducida por bloques hasta que quede 2× o menos (ver la versión Metal).
    fn reduce_strong_downscales(&mut self, prepared: &mut [PreparedLayer], encoder: &mut wgpu::CommandEncoder) {
        let gpu = self.gpu();
        let mut used = vec![false; self.reduced_pool.len()];
        for (uniforms, tex0, tex1, _) in prepared.iter_mut() {
            for slot in [tex0, tex1] {
                let Some(texture) = slot.as_ref() else { continue };
                let n = reduction_factor(downscale(uniforms, texture));
                if n == 1 {
                    continue;
                }
                let format = texture.format();
                let Some((_, pipeline)) = gpu.reduce.iter().find(|(f, _)| *f == format) else { continue };
                let (w, h) = (texture.width().div_ceil(n), texture.height().div_ceil(n));
                let free = self.reduced_pool.iter().enumerate().position(|(i, r)| {
                    !used[i] && r.format() == format && (r.width(), r.height()) == (w, h)
                });
                let ix = match free {
                    Some(ix) => ix,
                    None => {
                        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
                        let created = gpu.device.create_texture(&wgpu::TextureDescriptor {
                            label: None,
                            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            usage,
                            view_formats: &[],
                        });
                        self.reduced_pool.push(created);
                        used.push(false);
                        self.reduced_pool.len() - 1
                    }
                };
                used[ix] = true;
                let reduced = self.reduced_pool[ix].clone();
                let params: Vec<u8> = [n as f32, w as f32, h as f32, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
                let params = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: &params,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let source = texture.create_view(&Default::default());
                let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &gpu.reduce_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&source) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&gpu.sampler) },
                    ],
                });
                let target = reduced.create_view(&Default::default());
                let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })],
                    ..Default::default()
                });
                render.set_pipeline(pipeline);
                render.set_bind_group(0, &group, &[]);
                render.draw(0..3, 0..1);
                drop(render);
                *slot = Some(reduced);
            }
        }
        // Se conservan las usadas ahora y, de las demás, las más recientes.
        while self.reduced_pool.len() > REDUCED_POOL_MAX {
            let Some(ix) = used.iter().position(|u| !u) else { break };
            self.reduced_pool.remove(ix);
            used.remove(ix);
        }
    }
}

/// ¿El frame declara matriz BT.601? (Por defecto se asume BT.709.)
fn is_bt601(frame: &PixelBuffer) -> bool {
    frame.is_bt601()
}

// ---------- Textos ----------
//
// Con cosmic-text (maquetado y glifos) y tiny-skia (fondos, imágenes y sombras):
// las cajas se miden como en macOS y el diseño de las tarjetas es el mismo código.

/// Texto listo para dibujar con su caja.
struct TextBlock {
    layout: Layout,
    extent: CGRect,
}

/// Rectángulo redondeado relleno de un color.
struct Fill {
    rect: CGRect,
    rgb: u32,
    alpha: f64,
    radius: f64,
}

impl Fill {
    /// Ocupa toda la tarjeta (el fondo).
    fn whole(size: (f64, f64), rgb: u32, alpha: f64, radius: f64) -> Self {
        Self { rect: CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(size.0, size.1)), rgb, alpha, radius }
    }
}

/// Imagen hecha de rectángulos redondeados (el primero, el fondo) y textos
/// encima, en coordenadas con el origen abajo a la izquierda (como en macOS).
struct Card {
    size: (f64, f64),
    /// Se pintan en orden, antes que las imágenes y los textos.
    fills: Vec<Fill>,
    images: Vec<CardImage>,
    /// Cada texto con la esquina inferior izquierda de su caja.
    texts: Vec<(TextBlock, CGPoint)>,
    /// Desenfoque de la sombra de imágenes y textos (0 = sin sombra).
    shadow: f64,
}

struct CardImage {
    image: CFRetained<CGImage>,
    rect: CGRect,
    radius: f64,
}

impl CardImage {
    /// `image` entera y centrada en `area`, sin deformarla.
    fn contained(image: CFRetained<CGImage>, area: CGRect) -> Self {
        let (iw, ih) = (image.width().max(1) as f64, image.height().max(1) as f64);
        let scale = (area.size.width / iw).min(area.size.height / ih);
        let (w, h) = (iw * scale, ih * scale);
        let origin =
            CGPoint::new(area.origin.x + (area.size.width - w) / 2.0, area.origin.y + (area.size.height - h) / 2.0);
        Self { image, rect: CGRect::new(origin, CGSize::new(w, h)), radius: 0.0 }
    }
}

impl Card {
    /// Un texto suelto, del tamaño de su caja.
    fn text(block: TextBlock) -> Self {
        let size = (block.extent.size.width.ceil(), block.extent.size.height.ceil());
        Self { size, fills: Vec::new(), images: Vec::new(), texts: vec![(block, CGPoint::new(0.0, 0.0))], shadow: 0.0 }
    }

    fn pixel_size(&self) -> (f32, f32) {
        (self.size.0.ceil() as f32, self.size.1.ceil() as f32)
    }
}

/// En macOS serializa AppKit; aquí cosmic-text ya tiene su propio cerrojo.
fn appkit_text<T>(work: impl FnOnce() -> T) -> T {
    work()
}

fn text_block(text: &str, font: &NSFont, rgb: u32) -> Option<TextBlock> {
    if text.is_empty() {
        return None;
    }
    let layout = Layout::new(text, font, rgb)?;
    let extent = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(layout.width, layout.height));
    Some(TextBlock { layout, extent })
}

/// Como `text_block`, en una línea.
fn line_block(text: &str, font: &LineFont, rgb: u32) -> Option<TextBlock> {
    text_block(text, font.font(), rgb)
}

fn text_card(text: &str, size: f32, rgb: u32) -> Option<Card> {
    let font = NSFont::boldSystemFontOfSize(size.clamp(4.0, 2000.0) as f64);
    text_block(text, &font, rgb).map(Card::text)
}

/// Rectángulo con el origen abajo → px con el origen arriba, en un lienzo de alto `height`.
fn flipped(rect: CGRect, height: f64) -> (f32, f32, f32, f32) {
    let y = height - rect.origin.y - rect.size.height;
    (rect.origin.x as f32, y as f32, rect.size.width as f32, rect.size.height as f32)
}

/// Imágenes y textos de `card`.
fn paint_content(pixmap: &mut Pixmap, card: &Card) {
    let height = f64::from(pixmap.height());
    for CardImage { image, rect, radius } in &card.images {
        draw_image(pixmap, image, flipped(*rect, height), *radius as f32);
    }
    for (block, origin) in &card.texts {
        let top = height - origin.y - block.extent.size.height.ceil();
        block.layout.draw(pixmap, origin.x, top);
    }
}

/// Pinta los fondos, las imágenes y los textos de `card`.
fn paint_card(ctx: &Canvas, card: &Card) {
    let mut pixmap = ctx.0.borrow_mut();
    let height = f64::from(pixmap.height());
    for &Fill { rect, rgb, alpha, radius } in &card.fills {
        let radius = radius.clamp(0.0, rect.size.width.min(rect.size.height) / 2.0);
        fill(&mut pixmap, flipped(rect, height), rgb, alpha, radius as f32);
    }
    if card.shadow <= 0.0 {
        paint_content(&mut pixmap, card);
        return;
    }
    // Sombra negra desenfocada de lo que va encima (como la de CoreGraphics).
    let Some(mut layer) = Pixmap::new(pixmap.width(), pixmap.height()) else { return };
    paint_content(&mut layer, card);
    let paint = PixmapPaint::default();
    if let Some(shadow) = shadow_of(&layer, card.shadow, card.shadow * 0.25, 0.9) {
        pixmap.draw_pixmap(0, 0, shadow.as_ref(), &paint, Transform::identity(), None);
    }
    pixmap.draw_pixmap(0, 0, layer.as_ref(), &paint, Transform::identity(), None);
}

/// Rasteriza `card` en un buffer BGRA premultiplicado.
#[cfg(test)]
fn rasterize_card(card: &Card) -> Option<PixelBuffer> {
    let mut pool = None;
    rasterize_card_with_pool(card, &mut pool)
}

fn rasterize_card_with_pool(card: &Card, cached_pool: &mut Option<BufferPool>) -> Option<PixelBuffer> {
    let (w, h) = (card.size.0.ceil(), card.size.1.ceil());
    if !(w.is_finite() && h.is_finite()) || w < 1.0 || h < 1.0 || w > 16384.0 || h > 16384.0 {
        return None;
    }
    let (wu, hu) = (w as usize, h as usize);
    let canvas = Canvas::new(wu, hu)?;
    paint_card(&canvas, card);
    let bgra = to_bgra(&canvas.0.borrow());
    let (w32, h32) = (wu as u32, hu as u32);
    let reuse = cached_pool.as_ref().is_some_and(|p| (p.width, p.height) == (w32, h32));
    if !reuse {
        *cached_pool = Some(BufferPool::new(w32, h32, kCVPixelFormatType_32BGRA, ColorMatrix::Bt709)?);
    }
    let mut buffer = cached_pool.as_ref()?.next_mut()?;
    buffer.copy_plane(0, &bgra, wu * 4).then(|| buffer.into_shared())
}

// ---------- Mensaje del chat ----------

/// Reparte `text` en líneas que no superan `max` según `measure`. Las palabras
/// más largas que una línea se parten por caracteres. Busca cada corte por
/// bisección: medir texto es lo que más cuesta, y un enlace o un mensaje de spam
/// de cientos de caracteres no puede costar una medida por carácter.
fn wrap_lines(text: &str, max: f64, mut measure: impl FnMut(&str) -> f64) -> Vec<String> {
    // El mayor `n` de `1..=len` con el que cabe `text(n)`; 0 si no cabe ninguno.
    let mut longest = |len: usize, text: &dyn Fn(usize) -> String| {
        let (mut lo, mut hi, mut mid) = (0, len, len);
        while lo < hi {
            if measure(&text(mid)) <= max { lo = mid } else { hi = mid - 1 }
            mid = (lo + hi).div_ceil(2);
        }
        lo
    };
    let mut lines = Vec::new();
    for paragraph in text.lines() {
        let mut words: std::collections::VecDeque<String> = paragraph.split_whitespace().map(String::from).collect();
        while !words.is_empty() {
            let line = |n: usize| words.range(..n).map(String::as_str).collect::<Vec<_>>().join(" ");
            let fit = longest(words.len(), &line);
            if fit > 0 {
                lines.push(line(fit));
                words.drain(..fit);
                continue;
            }
            // No cabe ni una palabra: lo que quepa de ella, y el resto sigue en la siguiente línea.
            let chars: Vec<char> = words.pop_front().unwrap_or_default().chars().collect();
            let fit = longest(chars.len(), &|n| chars[..n].iter().collect()).max(1);
            lines.push(chars.iter().take(fit).collect());
            if fit < chars.len() {
                words.push_front(chars[fit..].iter().collect());
            }
        }
    }
    lines
}

/// Lo que tarda en entrar el mensaje del chat.
const CHAT_ENTRANCE: std::time::Duration = std::time::Duration::from_millis(700);
/// Lo que tarda en irse.
const CHAT_EXIT: std::time::Duration = std::time::Duration::from_millis(300);

/// Dónde está el mensaje del chat mientras entra o sale.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ChatPose {
    /// Cuánto le falta por subir: de 1 (abajo del todo) a 0 (en su sitio).
    drop: f32,
    opacity: f32,
}

impl ChatPose {
    const RESTED: Self = Self { drop: 0.0, opacity: 1.0 };

    /// Sube como un muelle sin rebote (arranca y frena poco a poco) y aparece del
    /// todo en el primer tercio, para que se vea subir.
    fn entering(elapsed: std::time::Duration) -> Self {
        const STIFFNESS: f32 = 8.0;
        let t = elapsed.as_secs_f32() / CHAT_ENTRANCE.as_secs_f32();
        if t >= 1.0 {
            return Self::RESTED;
        }
        let spring = |t: f32| (1.0 + STIFFNESS * t) * (-STIFFNESS * t).exp();
        Self { drop: (spring(t) - spring(1.0)) / (1.0 - spring(1.0)), opacity: super::core::ease(t * 3.0) }
    }

    /// Baja y se desvanece desde donde estuviera; `None` cuando ya se ha ido.
    fn leaving(self, elapsed: std::time::Duration) -> Option<Self> {
        let t = elapsed.as_secs_f32() / CHAT_EXIT.as_secs_f32();
        (t < 1.0).then(|| Self { drop: self.drop + (1.0 - self.drop) * t * t, opacity: self.opacity * (1.0 - super::core::ease(t)) })
    }
}

/// Fondo de la tarjeta del chat (y color de la inicial del autor).
const CHAT_BACKGROUND: u32 = 0x101116;
/// Radio de la tarjeta del chat, en proporción al tamaño de letra.
const CHAT_RADIUS: f64 = 0.55;

/// Inicial del autor para su círculo: la primera letra o cifra del nombre (sin
/// la @ de YouTube), en mayúscula.
fn chat_initial(name: &str) -> Option<String> {
    let name = name.trim();
    let first = name.chars().find(|c| c.is_alphanumeric()).or_else(|| name.chars().next())?;
    Some(first.to_uppercase().collect())
}

/// Ocupa en el texto el sitio de un emoji con imagen.
const EMOTE: char = '\u{FFFC}';
/// Al principio del texto, deja un hueco para lo que vaya delante.
const LEAD: char = '\u{FFFB}';

/// El texto del mensaje con `EMOTE` en lugar de cada emoji con imagen, y esas
/// imágenes en orden. Las que no se pueden leer se quedan como texto; las que aún
/// no han llegado (sin bytes), como un hueco.
fn chat_text(chat: &ChatHighlight) -> (String, Vec<Option<CFRetained<CGImage>>>) {
    rich_text(&chat.text, &chat.emotes)
}

/// Ver `chat_text`.
fn rich_text(
    message: &str,
    emotes: &[(std::ops::Range<usize>, std::sync::Arc<[u8]>)],
) -> (String, Vec<Option<CFRetained<CGImage>>>) {
    let (mut text, mut images, mut at) = (String::new(), Vec::new(), 0);
    let plain = |part: &str| part.replace([EMOTE, LEAD], "");
    for (range, bytes) in emotes {
        let (Some(before), true) = (message.get(at..range.start), message.is_char_boundary(range.end)) else { continue };
        let image = decode_image(bytes);
        if image.is_none() && !bytes.is_empty() {
            continue;
        }
        text.push_str(&plain(before));
        text.push(EMOTE);
        images.push(image);
        at = range.end;
    }
    text.push_str(&plain(message.get(at..).unwrap_or_default()));
    (text, images)
}

/// Tarjeta del mensaje destacado: cabecera con la foto del autor (o un círculo
/// de su color con su inicial) y su nombre (en ese color, que la interfaz ya aclara), y
/// debajo el texto partido en líneas de como mucho `max_width` píxeles, todo
/// sobre una caja redondeada oscura.
fn chat_card(chat: &ChatHighlight, style: &ChatOverlayStyle, max_width: f32) -> Option<Card> {
    let size = style.size.clamp(8.0, 400.0) as f64;
    let (pad_x, pad_y) = ((size * 0.7).round(), (size * 0.6).round());
    let avatar = (size * 1.2).round();
    // Entre el círculo y el nombre, y entre la cabecera y el mensaje.
    let (beside, below) = ((size * 0.35).round(), (size * 0.35).round());
    let name_font = NSFont::boldSystemFontOfSize(size * 0.8);
    let initial_font = NSFont::boldSystemFontOfSize(size * 0.62);
    let text_font = NSFont::systemFontOfSize_weight(size, NSFontWeightMedium());
    let inner = (max_width as f64 - pad_x * 2.0).max(size * 4.0);
    let (background, text_color) = chat.background.map_or((CHAT_BACKGROUND, 0xFFFFFF), |rgb| (rgb, chat.color));
    let name = text_block(chat.name.trim(), &name_font, chat.color);
    let (text, emotes) = chat_text(chat);
    let lines = chat_lines(&text, size, inner, 0.0, |text| text_block(text, &text_font, text_color));
    if name.is_none() && lines.is_empty() {
        return None;
    }
    let dims = |block: &TextBlock| (block.extent.size.width.ceil(), block.extent.size.height.ceil());
    let (header_w, header_h) = name.as_ref().map_or((0.0, 0.0), |name| {
        let (w, h) = dims(name);
        (avatar + beside + w, avatar.max(h))
    });
    let lines_w = lines.iter().map(|line| line.width).fold(0.0, f64::max);
    let lines_h: f64 = lines.iter().map(|line| line.height).sum();
    let spacing = if name.is_some() && !lines.is_empty() { below } else { 0.0 };
    let (w, h) = ((header_w.max(lines_w) + pad_x * 2.0).ceil(), (header_h + spacing + lines_h + pad_y * 2.0).ceil());
    // Se coloca de arriba abajo; el origen de la tarjeta está abajo.
    let at = |x: f64, top: f64, height: f64| CGPoint::new(x, h - top - height);
    // El color de un Super Chat, sin transparencia para que sea el suyo.
    let mut fills = vec![Fill::whole((w, h), background, if chat.background.is_some() { 1.0 } else { 0.92 }, size * CHAT_RADIUS)];
    let (mut texts, mut images) = (Vec::new(), Vec::new());
    if let Some(name) = name {
        let circle_top = pad_y + ((header_h - avatar) / 2.0).round();
        let circle = CGRect::new(at(pad_x, circle_top, avatar), CGSize::new(avatar, avatar));
        fills.push(Fill { rect: circle, rgb: chat.color, alpha: 1.0, radius: avatar / 2.0 });
        if let Some(image) = chat.avatar.as_deref().and_then(decode_image) {
            images.push(CardImage { image, rect: circle, radius: avatar / 2.0 });
        } else if let Some(letter) = chat_initial(&chat.name).and_then(|c| text_block(&c, &initial_font, background)) {
            let (lw, lh) = dims(&letter);
            let origin = at(pad_x + ((avatar - lw) / 2.0).round(), circle_top + ((avatar - lh) / 2.0).round(), lh);
            texts.push((letter, origin));
        }
        let nh = dims(&name).1;
        texts.push((name, at(pad_x + avatar + beside, pad_y + ((header_h - nh) / 2.0).round(), nh)));
    }
    let mut card = Card { size: (w, h), fills, images, texts, shadow: 0.0 };
    card.add_lines(lines, emotes, pad_x, pad_y + header_h + spacing);
    Some(card)
}

fn emote_size(size: f64) -> f64 {
    (size * 1.35).round()
}

/// Reparte el texto de un mensaje (ver `chat_text`) en líneas de como mucho
/// `max` píxeles, con sus textos (los crea `block`, a tamaño `size`) y emojis
/// colocados. Si empieza por `LEAD`, deja ahí un hueco de ancho `lead`.
fn chat_lines(text: &str, size: f64, max: f64, lead: f64, block: impl Fn(&str) -> Option<TextBlock>) -> Vec<ChatCardLine> {
    let (emote, space) = (emote_size(size), (size * 0.28).round());
    // Reparte una línea en textos y emojis (`None`), cada uno con su x; y su ancho.
    let place = |line: &str| {
        let (line, mut x) = line.strip_prefix(LEAD).map_or((line, 0.0), |rest| (rest, lead));
        let mut parts = Vec::new();
        for (i, part) in line.split(EMOTE).enumerate() {
            if i > 0 {
                parts.push((x, None));
                x += emote;
            }
            let word = part.trim();
            if part.starts_with(' ') {
                x += space;
            }
            if let Some(block) = block(word) {
                let width = block.extent.size.width;
                parts.push((x, Some(block)));
                x += width;
                if part.ends_with(' ') {
                    x += space;
                }
            }
        }
        (parts, x)
    };
    wrap_lines(text, max, |line| place(line).1)
        .iter()
        .map(|line| {
            let (parts, width) = place(line);
            let height = parts.iter().map(|(_, part): &(f64, Option<TextBlock>)| part.as_ref().map_or(emote, |b| b.extent.size.height.ceil()));
            ChatCardLine { width: width.ceil(), height: height.fold(0.0, f64::max), parts, emote }
        })
        .filter(|line| line.width > 0.0)
        .collect()
}

impl Card {
    /// Pone las líneas de un mensaje, con sus emojis en orden, desde `top` hacia abajo.
    fn add_lines(&mut self, lines: Vec<ChatCardLine>, emotes: Vec<Option<CFRetained<CGImage>>>, left: f64, mut top: f64) {
        let mut emotes = emotes.into_iter();
        for line in lines {
            for (x, part) in line.parts {
                let height = part.as_ref().map_or(line.emote, |block| block.extent.size.height.ceil());
                let top = top + ((line.height - height) / 2.0).round();
                let origin = CGPoint::new(left + x, self.size.1 - top - height);
                match part {
                    Some(block) => self.texts.push((block, origin)),
                    None => self.images.extend(emotes.next().flatten().map(|image| {
                        CardImage::contained(image, CGRect::new(origin, CGSize::new(line.emote, line.emote)))
                    })),
                }
            }
            top += line.height;
        }
    }
}

/// Línea del mensaje: textos y emojis (`None`), cada uno con su x.
struct ChatCardLine {
    parts: Vec<(f64, Option<TextBlock>)>,
    width: f64,
    height: f64,
    /// Lado de sus emojis.
    emote: f64,
}

/// Tamaño de la tarjeta de un mensaje (para pruebas).
#[cfg(test)]
pub fn chat_size(chat: &ChatHighlight, style: &ChatOverlayStyle, max_width: f32) -> Option<(f32, f32)> {
    appkit_text(|| chat_card(chat, style, max_width).map(|card| card.pixel_size()))
}

// ---------- Cuenta atrás ----------

/// Fuente de la cuenta atrás, siempre con cifras de ancho fijo.
fn countdown_font(style: &CountdownStyle) -> Retained<NSFont> {
    let size = style.size.clamp(4.0, 2000.0) as f64;
    let weight = match style.weight {
        CountdownWeight::Regular => NSFontWeightRegular(),
        CountdownWeight::Semibold => NSFontWeightSemibold(),
        CountdownWeight::Bold => NSFontWeightBold(),
        CountdownWeight::Black => NSFontWeightBlack(),
    };
    let design = match style.font {
        CountdownFont::System => return NSFont::monospacedDigitSystemFontOfSize_weight(size, weight),
        CountdownFont::Mono => return NSFont::monospacedSystemFontOfSize_weight(size, weight),
        CountdownFont::Rounded => NSFontDescriptorSystemDesignRounded(),
        CountdownFont::Serif => NSFontDescriptorSystemDesignSerif(),
    };
    let base = NSFont::monospacedDigitSystemFontOfSize_weight(size, weight);
    let Some(descriptor) = base.fontDescriptor().fontDescriptorWithDesign(design) else { return base };
    // Cifras tabulares.
    NSFont::fontWithDescriptor_size(&descriptor, size).unwrap_or(base)
}

/// Texto de la cuenta atrás con su caja de fondo opcional (esquinas redondeadas).
fn countdown_card(text: &str, style: &CountdownStyle) -> Option<Card> {
    let block = text_block(text, &countdown_font(style), style.rgb)?;
    if !style.background {
        return Some(Card::text(block));
    }
    let pad = style.bg_padding.clamp(0.0, 1000.0).round() as f64;
    let extent = block.extent;
    let (w, h) = (extent.size.width.ceil() + pad * 2.0, extent.size.height.ceil() + pad * 2.0);
    let radius = (style.bg_radius.max(0.0) as f64).min(w.min(h) / 2.0);
    let background = Fill::whole((w, h), style.bg_rgb, style.bg_opacity.clamp(0.0, 1.0) as f64, radius);
    let origin = CGPoint::new(pad - extent.origin.x, pad - extent.origin.y);
    Some(Card { size: (w, h), fills: vec![background], images: Vec::new(), texts: vec![(block, origin)], shadow: 0.0 })
}

/// Tamaño de la caja de una cuenta atrás: el de su texto más ancho (duración
/// completa o texto final), en píxeles de lienzo.
pub fn countdown_size(countdown: &Countdown) -> Option<(f32, f32)> {
    appkit_text(|| {
        countdown
            .layout_texts()
            .iter()
            .filter_map(|text| countdown_card(text, &countdown.style))
            .map(|card| card.pixel_size())
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
    })
}

#[cfg(test)]
mod chat_tests {
    use super::*;

    /// Capas de la tarjeta del chat: (sombra, tarjeta).
    fn chat_layers(comp: &mut Compositor, scene: &Scene) -> (Layer, Layer) {
        let mut layers = comp.compose(scene, |_| None).into_iter();
        (layers.next().expect("sombra"), layers.next().expect("tarjeta"))
    }

    #[test]
    fn chat_enters_animated_and_centers_on_vertical() {
        objc2::rc::autoreleasepool(|_| {
            let mut comp = Compositor::new(MetalResources::prepare().unwrap());
            comp.set_canvas(1920, 1080);
            let mut scene = Scene::new("Chat");
            scene.sources.push(Source::new("Chat", SourceKind::Chat(Default::default()), (1920, 1080)));
            let keep = HashMap::from([(scene.sources[0].id, true)]);
            let chat = ChatHighlight { name: "midu".into(), color: 0xFFD600, text: "Hola".into(), ..Default::default() };
            comp.retain_sources(&keep, Some(std::sync::Arc::new(chat.clone())));
            assert!(comp.animating());
            let (_, entering) = chat_layers(&mut comp, &scene);
            assert!(entering.opacity < 0.5, "empieza casi transparente: {}", entering.opacity);
            // Ya ha entrado: en su sitio, pegada abajo a la izquierda.
            comp.clock = comp.chat_since.unwrap() + CHAT_ENTRANCE;
            assert!(!comp.animating());
            let (shadow, card) = chat_layers(&mut comp, &scene);
            let source = &scene.sources[0];
            assert_eq!((card.opacity, shadow.opacity), (1.0, 1.0));
            assert_eq!((card.x, card.y + card.h), (source.x, source.y + source.h));
            assert!(entering.y > card.y && entering.w == card.w, "sólo sube al entrar");
            // El mismo mensaje no vuelve a animarse; otro sí.
            comp.retain_sources(&keep, Some(std::sync::Arc::new(chat.clone())));
            assert!(!comp.animating());
            // Ni cuando llega su avatar.
            let with_avatar = ChatHighlight { avatar: Some([0u8; 4].into()), ..chat.clone() };
            comp.retain_sources(&keep, Some(std::sync::Arc::new(with_avatar)));
            assert!(!comp.animating());
            let other = ChatHighlight { key: 1, text: "Otro".into(), ..chat };
            comp.retain_sources(&keep, Some(std::sync::Arc::new(other)));
            assert!(comp.animating());
            // Antes de que entre, el anterior se va desde donde estaba.
            let (_, replaced) = chat_layers(&mut comp, &scene);
            assert_eq!((replaced.y, replaced.opacity), (card.y, 1.0));
            comp.clock += CHAT_EXIT;
            assert_eq!(chat_layers(&mut comp, &scene).1.opacity, 0.0);
            comp.clock = comp.chat_since.unwrap() + CHAT_ENTRANCE;
            let (_, card) = chat_layers(&mut comp, &scene);
            assert!(card.opacity == 1.0 && !comp.animating() && !comp.needs_chat_settle());
            // Al quitarlo, se va con la animación al revés y deja de pintarse.
            comp.retain_sources(&keep, None);
            chat_layers(&mut comp, &scene);
            assert!(comp.animating() && comp.needs_chat_settle());
            comp.clock += CHAT_EXIT / 2;
            let (_, leaving) = chat_layers(&mut comp, &scene);
            assert!(leaving.opacity > 0.3 && leaving.opacity < 0.8 && leaving.y > card.y, "a medio salir: {}", leaving.opacity);
            comp.clock += CHAT_EXIT;
            assert!(!comp.animating() && comp.needs_chat_settle(), "falta componer el fotograma sin él");
            assert!(comp.compose(&scene, |_| None).is_empty() && !comp.needs_chat_settle());
            comp.retain_sources(&keep, Some(std::sync::Arc::new(ChatHighlight { text: "Otro".into(), ..Default::default() })));
            // En vertical va centrada en su caja.
            comp.set_canvas(1080, 1920);
            comp.chat_since = None;
            scene.sources[0] = Source { id: scene.sources[0].id, ..Source::new("Chat", SourceKind::Chat(Default::default()), (1080, 1920)) };
            let (_, card) = chat_layers(&mut comp, &scene);
            let source = &scene.sources[0];
            assert!(((card.x + card.w / 2.0) - (source.x + source.w / 2.0)).abs() < 0.5);
            assert!(((card.y + card.h / 2.0) - (source.y + source.h / 2.0)).abs() < 0.5);
        });
    }

    /// A 30 fps ningún fotograma da un salto, ni al arrancar ni al frenar.
    #[test]
    fn chat_moves_in_small_steps() {
        let frame = std::time::Duration::from_secs(1) / 30;
        let poses: Vec<_> = (0..=22).map(|i| ChatPose::entering(frame * i)).collect();
        assert_eq!((poses[0], poses[22]), (ChatPose { drop: 1.0, opacity: 0.0 }, ChatPose::RESTED));
        let steps: Vec<_> = poses.windows(2).map(|p| p[0].drop - p[1].drop).collect();
        assert!(steps.iter().all(|step| (0.0..0.15).contains(step)), "{steps:?}");
        assert!(steps.windows(2).all(|s| (s[0] - s[1]).abs() < 0.07), "{steps:?}");
    }

    #[test]
    fn wraps_words_and_long_words() {
        let measure = |t: &str| t.chars().count() as f64 * 10.0;
        assert_eq!(wrap_lines("hola que tal estas", 90.0, measure), ["hola que", "tal estas"]);
        assert_eq!(wrap_lines("abcdefghijkl", 50.0, measure), ["abcde", "fghij", "kl"]);
        assert_eq!(wrap_lines("uno\ndos", 500.0, measure), ["uno", "dos"]);
        assert!(wrap_lines("   ", 50.0, measure).is_empty());
    }

    #[test]
    fn chat_card_wraps_to_width() {
        let style = ChatOverlayStyle::default();
        let short = ChatHighlight { name: "midudev".into(), color: 0xFF4500, text: "Hola".into(), ..Default::default() };
        let long = ChatHighlight { text: "Este es un mensaje bastante largo que tiene que ocupar varias líneas en la tarjeta".into(), ..short.clone() };
        let (sw, sh) = chat_size(&short, &style, 600.0).unwrap();
        let (lw, lh) = chat_size(&long, &style, 600.0).unwrap();
        assert!(sw < 600.0 && lw <= 600.0, "{sw} {lw}");
        assert!(lh > sh * 1.5, "el mensaje largo ocupa varias líneas: {sh} → {lh}");
    }

    /// `MIDULIVE_CHAT_PNG=/ruta.png cargo test -- --ignored chat_card_png`: guarda la tarjeta para verla.
    #[test]
    #[ignore]
    fn chat_card_png() {
        let path = std::env::var("MIDULIVE_CHAT_PNG").expect("MIDULIVE_CHAT_PNG");
        // Con `MIDULIVE_CHAT_IMAGE=/ruta.png`, esa imagen hace de avatar y de emoji.
        let image: Option<std::sync::Arc<[u8]>> =
            std::env::var("MIDULIVE_CHAT_IMAGE").ok().map(|path| std::fs::read(path).unwrap().into());
        let text = "¿Alguien ha probado :a: ya el nuevo modo de Midulive para enseñar mensajes del chat en el directo? 🚀 :a::a:";
        let chat = ChatHighlight {
            name: "midudev".into(),
            color: 0x9146FF,
            text: text.into(),
            avatar: image.clone(),
            emotes: image.iter().flat_map(|i| text.match_indices(":a:").map(|(at, _)| (at..at + 3, i.clone()))).collect(),
            ..Default::default()
        };
        objc2::rc::autoreleasepool(|_| {
            let card = chat_card(&chat, &ChatOverlayStyle::default(), 640.0).unwrap();
            let buffer = rasterize_card(&card).unwrap();
            write_png(&buffer, &path).unwrap();
        });
    }
}

#[cfg(test)]
mod countdown_tests {
    use super::*;

    #[core::prelude::v1::test]
    fn countdown_box_follows_font_size_and_background() {
        let mut countdown = Countdown::default();
        let (w, h) = countdown_size(&countdown).expect("medida");
        assert!(w > h && h > countdown.style.size, "caja {w}×{h}");
        countdown.style.size *= 2.0;
        let (w2, _) = countdown_size(&countdown).unwrap();
        assert!(w2 > w * 1.5, "al duplicar la letra la caja crece ({w} → {w2})");
        countdown.style.background = false;
        let (w3, h3) = countdown_size(&countdown).unwrap();
        assert!(w3 < w2 && h3 < h * 2.0);
        for font in CountdownFont::ALL {
            countdown.style.font = font;
            assert!(countdown_size(&countdown).is_some(), "{font:?}");
        }
    }

    #[core::prelude::v1::test]
    fn countdown_fonts_are_distinct() {
        let names: Vec<String> = CountdownFont::ALL
            .iter()
            .map(|font| {
                let style = CountdownStyle { font: *font, ..CountdownStyle::default() };
                format!("{:?}", countdown_font(&style))
            })
            .collect();
        for (i, a) in names.iter().enumerate() {
            assert!(names[i + 1..].iter().all(|b| b != a), "tipografías repetidas: {names:?}");
        }
    }

    #[core::prelude::v1::test]
    fn countdown_digits_have_fixed_width() {
        for font in CountdownFont::ALL {
            let mut countdown = Countdown::default();
            countdown.style.font = font;
            countdown.duration_secs = 11 * 60 + 11;
            let ones = countdown_size(&countdown).unwrap();
            countdown.duration_secs = 8 * 60 + 8;
            let eights = countdown_size(&countdown).unwrap();
            assert!((ones.0 - eights.0).abs() <= 1.0, "{font:?}: {ones:?} vs {eights:?}");
        }
    }
}


/// Los textos se rasterizan con CoreGraphics: deben dar los mismos tamaños y
/// (salvo redondeos) los mismos píxeles que la composición con CoreImage.

#[cfg(test)]
mod preview_tests {
    use super::*;

    fn nv12_pixels(frame: &PixelBuffer) -> Vec<u8> {
        let mut bytes = Vec::new();
        let lock = frame.lock_read().expect("bloqueo");
        for index in 0..2 {
            let plane = lock.plane(index).expect("plano");
            for row in 0..plane.height {
                bytes.extend_from_slice(plane.row(row, frame.width()));
            }
        }
        bytes
    }

    /// Líneas de 1 px reducidas 2×, 3×, 4× y 6× (una pantalla 4K en un recuadro
    /// o en el lienzo vertical): deben dar un gris uniforme, sin bandas de moiré.
    #[test]
    fn strong_downscales_do_not_alias_fine_lines() {
        use super::super::sys::{BufferPool, ColorMatrix};
        objc2::rc::autoreleasepool(|_| {
            let (sw, sh) = (3840usize, 64usize);
            let pool = BufferPool::new(sw as u32, sh as u32, kCVPixelFormatType_32BGRA, ColorMatrix::Bt709).unwrap();
            let mut buffer = pool.next_mut().unwrap();
            {
                let mut lock = buffer.lock().unwrap();
                let plane = lock.plane_mut(0).unwrap();
                for y in 0..sh {
                    for x in 0..sw {
                        let v = if x % 2 == 0 { 255 } else { 0 };
                        plane.data[y * plane.stride + x * 4..][..4].copy_from_slice(&[v, v, v, 255]);
                    }
                }
            }
            let lines = buffer.into_shared();
            for factor in [2usize, 3, 4, 6] {
                let (w, h) = (sw / factor, 16);
                let mut comp = Compositor::new(MetalResources::prepare().expect("Metal"));
                comp.set_canvas(w as u32, h as u32);
                let mut scene = Scene::new("Líneas");
                let mut source = Source::new("Pantalla", SourceKind::Display { display_id: 1, show_cursor: false, uuid: None }, (w as u32, h as u32));
                source.set_rect((0.0, 0.0, w as f32, sh as f32 / factor as f32));
                scene.sources.push(source);
                let layers = comp.compose(&scene, |_| Some(SourceFrame { frame: lines.clone(), person: None }));
                let out = comp.render(&layers, Target::Program).unwrap();
                let luma = nv12_pixels(&out);
                let row = &luma[(sh / factor / 2) * w..][..w];
                // Lejos de los bordes (el recorte repite el texel del borde).
                let inner = &row[8..w - 8];
                let (lo, hi) = (*inner.iter().min().unwrap(), *inner.iter().max().unwrap());
                assert!(hi - lo <= 6, "{factor}×: luma entre {lo} y {hi}");
            }
        });
    }

    #[test]
    fn opaque_clear_matches_the_drawn_background() {
        objc2::rc::autoreleasepool(|_| {
            let mut comp = Compositor::new(MetalResources::prepare().expect("Metal"));
            comp.set_canvas(32, 32);
            let mut scene = Scene::new("Fondo");
            scene.sources.push(Source::new("Color", SourceKind::Color { rgb: 0 }, (32, 32)));
            for rgb in [0, 0xffffff, 0x808080, 0xff0000, 0x00ff00, 0x0000ff, 0x1e3a8a, 0x166534] {
                scene.sources[0].kind = SourceKind::Color { rgb };
                let mut layers = comp.compose(&scene, |_| None);
                for target in [Target::Program, Target::Preview(32, 32)] {
                    layers[0].w = 32.0;
                    let clear = nv12_pixels(&comp.render(&layers, target).unwrap());
                    layers[0].w = 30.0;
                    let draw = nv12_pixels(&comp.render(&layers, target).unwrap());
                    for (a, b) in clear.chunks_exact(32).zip(draw.chunks_exact(32)) {
                        assert_eq!(&a[..28], &b[..28], "{rgb:06x} {target:?}");
                    }
                }
            }
        });
    }

    #[test]
    fn batched_transitions_match_separate_submissions() {
        objc2::rc::autoreleasepool(|_| {
            let mut comp = Compositor::new(MetalResources::prepare().expect("Metal"));
            comp.set_canvas(96, 64);
            let mut scene = Scene::new("Fundido");
            scene.sources.push(Source::new("Base", SourceKind::Color { rgb: 0x406020 }, (96, 64)));
            let first = comp.compose(&scene, |_| None);
            scene.sources[0].kind = SourceKind::Color { rgb: 0x3070ff };
            scene.sources[0].set_rect((11.0, 9.0, 51.0, 40.0));
            let second = comp.compose(&scene, |_| None);
            for target in [Target::Program, Target::Preview(64, 40)] {
                let preview = (target == Target::Program).then_some((30, 22));
                for second in [None, Some(second.as_slice())] {
                    let opacity = 0.37;
                    let buffer = comp.render(&first, target).unwrap();
                    let mut layers = vec![comp.full_layer(buffer, if second.is_some() { 1.0 } else { opacity })];
                    if let Some(second) = second {
                        let buffer = comp.render(second, target).unwrap();
                        layers.push(comp.full_layer(buffer, opacity));
                    }
                    let (expected, scaled) = comp.render_frame(&layers, target, preview).unwrap();
                    let (actual, actual_scaled) = comp.render_transition(&first, second, opacity, target, preview).unwrap();
                    assert!(nv12_pixels(&actual) == nv12_pixels(&expected), "target {target:?}, crossfade {}", second.is_some());
                    assert_eq!(actual_scaled.as_ref().map(nv12_pixels), scaled.as_ref().map(nv12_pixels));
                }
            }
        });
    }

    #[test]
    fn program_and_scaled_preview_match_separate_passes() {
        objc2::rc::autoreleasepool(|_| {
            let mut comp = Compositor::new(MetalResources::prepare().expect("Metal"));
            let size = (192, 108);
            comp.set_canvas(size.0, size.1);
            let mut scene = Scene::new("Preview");
            for (i, rgb) in [0xff0000, 0x00ff00, 0x0000ff, 0x7f91a3, 0xffffff].into_iter().enumerate() {
                let mut source = Source::new("Banda", SourceKind::Color { rgb }, size);
                source.set_rect((i as f32 * 35.0, i as f32 * 3.0, 44.0, 89.0));
                scene.sources.push(source);
            }
            let layers = comp.compose(&scene, |_| None);
            let reference = comp.render(&layers, Target::Program).unwrap();
            for size in [(192, 108), (98, 62), (227, 151), (1, 1)] {
                let (program, preview) = comp.render_frame(&layers, Target::Program, Some(size)).unwrap();
                assert_eq!(nv12_pixels(&program), nv12_pixels(&reference));
                let preview = preview.expect("preview en el mismo envío a Metal");
                let expected = comp.render_preview_from_output(&reference, size.0, size.1).unwrap();
                assert_eq!((preview.width(), preview.height()), (expected.width(), expected.height()));
                assert_eq!(nv12_pixels(&preview), nv12_pixels(&expected), "preview {size:?}");
            }
        });
    }
}

#[cfg(test)]
mod image_cache_tests {
    use super::*;
    use crate::config::{Scene, Source};

    fn frame_of(comp: &mut Compositor, scene: &Scene) -> PixelBuffer {
        let layers = comp.compose(scene, |_| None);
        // La primera capa con imagen (la tarjeta del chat lleva antes su sombra).
        let frame = layers.into_iter().find_map(|l| match l.content {
            LayerContent::Frame(frame) => Some(frame),
            _ => None,
        });
        frame.expect("sin imagen").buffer().clone()
    }

    #[test]
    fn clearing_a_highlight_releases_both_wrapped_cards() {
        objc2::rc::autoreleasepool(|_| {
            let mut comp = Compositor::new(MetalResources::prepare().unwrap());
            let mut scene = Scene::new("Chat");
            scene.sources.push(Source::new("Chat", SourceKind::Chat(Default::default()), (400, 300)));
            let id = scene.sources[0].id;
            let keep = HashMap::from([(id, true)]);
            let chat = ChatHighlight { name: "Midu".into(), color: 0xffffff, text: "Un mensaje de prueba".into(), ..Default::default() };
            comp.retain_sources(&keep, Some(std::sync::Arc::new(chat)));
            scene.sources[0].w = 400.0;
            let wide = frame_of(&mut comp, &scene);
            scene.sources[0].w = 180.0;
            assert_ne!(frame_of(&mut comp, &scene), wide);
            scene.sources[0].w = 400.0;
            assert_eq!(frame_of(&mut comp, &scene), wide);
            comp.retain_sources(&keep, None);
            comp.clock += CHAT_EXIT;
            assert!(comp.compose(&scene, |_| None).is_empty());
            assert!(!comp.cache.borrow().contains_key(&id), "al acabar de salir suelta sus tarjetas");
        });
    }

    #[test]
    fn raster_texture_is_shared_and_released_on_idle() {
        objc2::rc::autoreleasepool(|_| {
            let metal = MetalResources::prepare().unwrap();
            let (mut main, mut vertical) = (Compositor::new(metal.clone()), Compositor::new(metal));
            vertical.share_images(&main);
            let mut scene = Scene::new("Prueba");
            scene.sources.push(Source::new("Texto", SourceKind::Text { text: "GPU".into(), size: 24., rgb: 0xffffff }, (128, 64)));
            let id = scene.sources[0].id;
            let mut texture: Option<Texture> = None;
            for comp in [&mut main, &mut vertical] {
                comp.set_canvas(128, 64);
                let layers = comp.compose(&scene, |_| None);
                comp.render(&layers, Target::Program).unwrap();
                let cache = comp.cache.borrow();
                let raster = cache[&id][0].raster.as_ref().unwrap();
                let current = raster.texture.get().unwrap();
                if let Some(previous) = &texture {
                    assert!(current == previous, "la textura del texto se comparte");
                }
                texture = Some(current.clone());
            }
            let weak = std::rc::Rc::downgrade(main.cache.borrow()[&id][0].raster.as_ref().unwrap());
            drop(texture);
            main.retain_sources(&HashMap::from([(id, false)]), None);
            // Oculta se conserva (volver a mostrarla es inmediato) hasta que falte sitio.
            assert!(weak.upgrade().is_some());
            evict_hidden(&mut main.cache.borrow_mut(), 0);
            assert!(weak.upgrade().is_none());
            assert!(main.native_sizes.contains_key(&id));
            frame_of(&mut main, &scene);
            main.clear_images();
            assert!(vertical.cache.borrow().is_empty());
        });
    }

    /// Los dos lienzos comparten las imágenes rasterizadas; al cambiar la fuente
    /// se rehace y la versión anterior se suelta.
    #[test]
    fn canvases_share_rasterized_images() {
        objc2::rc::autoreleasepool(|_| {
            let metal = MetalResources::prepare().expect("Metal");
            let (mut main, mut vertical) = (Compositor::new(metal.clone()), Compositor::new(metal));
            vertical.share_images(&main);
            let mut scene = Scene::new("Prueba");
            let text = SourceKind::Text { text: "Hola".into(), size: 48.0, rgb: 0xFFFFFF };
            scene.sources.push(Source::new("Texto", text, (1920, 1080)));
            let first = frame_of(&mut main, &scene);
            assert_eq!(frame_of(&mut vertical, &scene), first, "el vertical reutiliza la imagen");
            assert_eq!(frame_of(&mut main, &scene), first);

            scene.sources[0].kind = SourceKind::Text { text: "Adiós".into(), size: 48.0, rgb: 0xFFFFFF };
            let second = frame_of(&mut vertical, &scene);
            assert_ne!(second, first);
            assert_eq!(frame_of(&mut main, &scene), second);
            let id = scene.sources[0].id;
            assert_eq!(main.cache.borrow()[&id].len(), 1, "no se queda la imagen del texto anterior");
        });
    }

    #[test]
    fn images_of_another_scene_stay_rasterized_within_a_budget() {
        objc2::rc::autoreleasepool(|_| {
            let metal = MetalResources::prepare().expect("Metal");
            let mut comp = Compositor::new(metal);
            let mut scene = Scene::new("Prueba");
            for text in ["Uno", "Dos"] {
                let kind = SourceKind::Text { text: text.into(), size: 48.0, rgb: 0xFFFFFF };
                scene.sources.push(Source::new(text, kind, (1920, 1080)));
            }
            frame_of(&mut comp, &scene);
            let (first, second) = (scene.sources[0].id, scene.sources[1].id);
            let raster = |comp: &Compositor, id| comp.cache.borrow()[&id][0].raster.clone().unwrap();
            let before = raster(&comp, first);
            // Se cambia a una escena sin ellas: siguen rasterizadas…
            comp.retain_sources(&HashMap::from([(first, false)]), None);
            std::thread::sleep(std::time::Duration::from_millis(2));
            comp.retain_sources(&HashMap::new(), None);
            assert_eq!(comp.cache.borrow().len(), 2);
            // …y al volver se usa la misma imagen, sin rasterizarla otra vez.
            comp.retain_sources(&HashMap::from([(first, true), (second, true)]), None);
            frame_of(&mut comp, &scene);
            assert!(std::rc::Rc::ptr_eq(&before, &raster(&comp, first)));
            assert!(comp.cache.borrow()[&first][0].hidden_since.is_none());
            // Sin sitio para las dos ocultas, se suelta la que lleva más tiempo oculta.
            comp.retain_sources(&HashMap::from([(second, true)]), None);
            std::thread::sleep(std::time::Duration::from_millis(2));
            comp.retain_sources(&HashMap::new(), None);
            let one = { let r = raster(&comp, second); r.buffer.width() as u64 * r.buffer.height() as u64 * 4 };
            evict_hidden(&mut comp.cache.borrow_mut(), one);
            let cache = comp.cache.borrow();
            assert!(!cache.contains_key(&first) && cache.contains_key(&second));
        });
    }

    #[test]
    fn file_images_load_off_the_compositor_thread() {
        objc2::rc::autoreleasepool(|_| {
            let mut comp = Compositor::new(MetalResources::prepare().unwrap());
            let dir = tempfile::tempdir().unwrap();
            let png = dir.path().join("logo.png");
            let card = rasterize_card(&text_card("Logo", 64.0, 0xFFFFFF).unwrap()).unwrap();
            write_png(&card, png.to_str().unwrap()).unwrap();
            let mut scene = Scene::new("Prueba");
            let kind = SourceKind::Image { path: png.to_string_lossy().into() };
            scene.sources.push(Source::new("Logo", kind, (1920, 1080)));
            let wait = |comp: &mut Compositor, scene: &Scene| {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                let mut layers = comp.compose(scene, |_| None);
                while comp.waiting_for_images() && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    layers = comp.compose(scene, |_| None);
                }
                layers
            };
            assert!(comp.compose(&scene, |_| None).is_empty(), "no espera a la imagen");
            assert!(comp.waiting_for_images(), "pide seguir componiendo hasta que llegue");
            assert_eq!(wait(&mut comp, &scene).len(), 1);
            assert!(!comp.waiting_for_images());
            // Un archivo que no existe no deja la composición esperando.
            scene.sources[0].kind = SourceKind::Image { path: dir.path().join("no.png").to_string_lossy().into() };
            assert!(wait(&mut comp, &scene).is_empty());
            assert!(!comp.waiting_for_images());
        });
    }

    /// Lo que cuesta en el hilo de composición la primera aparición de una
    /// imagen y las siguientes. `MIDULIVE_BENCH_IMAGES=a.png,b.png`.
    #[test]
    #[ignore = "medición de rendimiento"]
    fn image_first_appearance_cost() {
        let paths = std::env::var("MIDULIVE_BENCH_IMAGES").unwrap_or_default();
        objc2::rc::autoreleasepool(|_| {
            let mut comp = Compositor::new(MetalResources::prepare().unwrap());
            for path in paths.split(',').filter(|p| !p.is_empty()) {
                let mut scene = Scene::new("Bench");
                scene.sources.push(Source::new("Imagen", SourceKind::Image { path: path.into() }, (1920, 1080)));
                let start = std::time::Instant::now();
                assert!(comp.compose(&scene, |_| None).is_empty());
                let composing = start.elapsed();
                while comp.compose(&scene, |_| None).is_empty() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let ready = start.elapsed();
                let start = std::time::Instant::now();
                frame_of(&mut comp, &scene);
                println!(
                    "{path}: lista en {:.1} ms (en otro hilo), primera composición {:.3} ms, siguientes {:.3} ms",
                    ready.as_secs_f64() * 1e3, composing.as_secs_f64() * 1e3, start.elapsed().as_secs_f64() * 1e3,
                );
            }
        });
    }
}
