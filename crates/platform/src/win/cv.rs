//! Buffers de imagen en memoria con la misma API que los `CVPixelBuffer` de macOS.
//!
//! Un `PixelBuffer` es inmutable y se comparte por referencia (`Arc`); sólo un
//! `PixelBufferMut` (único dueño) se escribe, y al publicarlo pasa a compartido.
//! No hay IOSurfaces: la GPU sube y lee estos bytes (ver el compositor).

use std::sync::Arc;

/// Mismos códigos FourCC que CoreVideo.
pub const FORMAT_BGRA: u32 = u32::from_be_bytes(*b"BGRA");
pub const FORMAT_NV12_VIDEO: u32 = u32::from_be_bytes(*b"420v");
pub const FORMAT_NV12_FULL: u32 = u32::from_be_bytes(*b"420f");
pub const FORMAT_GRAY8: u32 = u32::from_be_bytes(*b"L008");

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorMatrix {
    Bt601,
    Bt709,
}

struct PlaneBuf {
    data: Vec<u8>,
    stride: usize,
    width: usize,
    height: usize,
    bpp: usize,
}

struct Frame {
    width: usize,
    height: usize,
    format: u32,
    matrix: ColorMatrix,
    p3: bool,
    planes: Vec<PlaneBuf>,
}

impl Frame {
    fn new(width: usize, height: usize, format: u32, matrix: ColorMatrix) -> Option<Self> {
        if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
            return None;
        }
        let plane = |w: usize, h: usize, bpp: usize| {
            // Filas alineadas a 64 bytes, como las de CoreVideo y las texturas de la GPU.
            let stride = (w * bpp).next_multiple_of(64);
            PlaneBuf { data: vec![0; stride * h], stride, width: w, height: h, bpp }
        };
        let planes = match format {
            FORMAT_BGRA => vec![plane(width, height, 4)],
            FORMAT_GRAY8 => vec![plane(width, height, 1)],
            FORMAT_NV12_VIDEO | FORMAT_NV12_FULL => {
                vec![plane(width, height, 1), plane(width.div_ceil(2), height.div_ceil(2), 2)]
            }
            _ => return None,
        };
        Some(Self { width, height, format, matrix, p3: false, planes })
    }
}

/// Imagen compartible entre hilos. Dos `PixelBuffer` son iguales si son la misma imagen.
#[derive(Clone)]
pub struct PixelBuffer(Arc<Frame>);

impl PartialEq for PixelBuffer {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for PixelBuffer {}

impl std::fmt::Debug for PixelBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PixelBuffer({}×{} {:#x})", self.0.width, self.0.height, self.0.format)
    }
}

impl PixelBuffer {
    /// Identidad del buffer (la misma mientras viva alguna copia).
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub fn width(&self) -> usize {
        self.0.width
    }

    pub fn height(&self) -> usize {
        self.0.height
    }

    pub fn pixel_format(&self) -> u32 {
        self.0.format
    }

    pub fn is_planar(&self) -> bool {
        self.0.planes.len() > 1
    }

    pub fn is_bt601(&self) -> bool {
        self.0.matrix == ColorMatrix::Bt601
    }

    pub fn is_p3(&self) -> bool {
        self.0.p3
    }

    /// Siempre disponible: la memoria es nuestra.
    pub fn lock_read(&self) -> Option<ReadLock<'_>> {
        Some(ReadLock { frame: &self.0 })
    }
}

pub struct Plane<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

impl Plane<'_> {
    /// Los primeros `len` bytes de la fila `y` (menos si no caben).
    pub fn row(&self, y: usize, len: usize) -> &[u8] {
        let start = y.saturating_mul(self.stride).min(self.data.len());
        let end = start.saturating_add(len.min(self.stride)).min(self.data.len());
        &self.data[start..end]
    }
}

pub struct PlaneMut<'a> {
    pub data: &'a mut [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

pub struct ReadLock<'a> {
    frame: &'a Frame,
}

impl ReadLock<'_> {
    pub fn plane(&self, index: usize) -> Option<Plane<'_>> {
        let p = self.frame.planes.get(index)?;
        Some(Plane { data: &p.data, stride: p.stride, width: p.width, height: p.height })
    }
}

/// Imagen recién creada, única: la única que se escribe.
pub struct PixelBufferMut(Box<Frame>);

impl std::fmt::Debug for PixelBufferMut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PixelBufferMut({}×{})", self.0.width, self.0.height)
    }
}

impl PixelBufferMut {
    pub fn new(width: usize, height: usize, format: u32, matrix: ColorMatrix) -> Option<Self> {
        Frame::new(width, height, format, matrix).map(|f| Self(Box::new(f)))
    }

    pub fn width(&self) -> usize {
        self.0.width
    }

    pub fn height(&self) -> usize {
        self.0.height
    }

    /// Marca la imagen con primarios Display P3.
    pub fn set_p3(&mut self, p3: bool) {
        self.0.p3 = p3;
    }

    pub fn lock(&mut self) -> Option<WriteLock<'_>> {
        Some(WriteLock { frame: &mut self.0 })
    }

    /// Copia `bytes` (filas de `stride` bytes) en el plano `index`.
    pub fn copy_plane(&mut self, index: usize, bytes: &[u8], stride: usize) -> bool {
        let Some(p) = self.0.planes.get_mut(index) else { return false };
        let row = (p.width * p.bpp).min(stride);
        for y in 0..p.height {
            let Some(src) = bytes.get(y * stride..y * stride + row) else { return false };
            p.data[y * p.stride..y * p.stride + row].copy_from_slice(src);
        }
        true
    }

    pub fn into_shared(self) -> PixelBuffer {
        PixelBuffer(Arc::from(self.0))
    }
}

pub struct WriteLock<'a> {
    frame: &'a mut Frame,
}

impl WriteLock<'_> {
    pub fn plane_mut(&mut self, index: usize) -> Option<PlaneMut<'_>> {
        let p = self.frame.planes.get_mut(index)?;
        Some(PlaneMut { data: &mut p.data, stride: p.stride, width: p.width, height: p.height })
    }
}

/// Crea imágenes de un tamaño y formato.
// ponytail: sin reciclar memoria; cada `next` reserva. Reutilizar buffers si el asignador pesa en el perfil.
pub struct BufferPool {
    pub width: u32,
    pub height: u32,
    format: u32,
    matrix: ColorMatrix,
}

impl BufferPool {
    pub fn new(width: u32, height: u32, pixel_format: u32, matrix: ColorMatrix) -> Option<Self> {
        Frame::new(width as usize, height as usize, pixel_format, matrix)?;
        Some(Self { width, height, format: pixel_format, matrix })
    }

    pub fn release_unused(&self) {}

    pub fn next(&self) -> Option<PixelBuffer> {
        self.next_mut().map(PixelBufferMut::into_shared)
    }

    pub fn next_mut(&self) -> Option<PixelBufferMut> {
        PixelBufferMut::new(self.width as usize, self.height as usize, self.format, self.matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nv12_planes_and_sharing() {
        let pool = BufferPool::new(5, 3, FORMAT_NV12_VIDEO, ColorMatrix::Bt709).unwrap();
        let mut buf = pool.next_mut().unwrap();
        buf.lock().unwrap().plane_mut(0).unwrap().data[0] = 7;
        let shared = buf.into_shared();
        let lock = shared.lock_read().unwrap();
        let (y, c) = (lock.plane(0).unwrap(), lock.plane(1).unwrap());
        assert_eq!((y.width, y.height, c.width, c.height), (5, 3, 3, 2));
        assert_eq!(y.row(0, 1), [7]);
        assert!(shared.is_planar() && !shared.is_bt601());
        assert_eq!(shared.clone(), shared);
        assert_ne!(pool.next().unwrap(), shared);
    }
}
