//! Captura de pantallas y ventanas con Windows.Graphics.Capture.
//!
//! Cada frame llega como textura de D3D11; se copia a una textura de lectura
//! y de ahí a un `PixelBuffer` BGRA. WGC sólo entrega frames cuando cambia
//! algo: con la imagen quieta no llama (a diferencia de ScreenCaptureKit).

use super::cv::{ColorMatrix, FORMAT_BGRA, PixelBuffer, PixelBufferMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows::Foundation::TypedEventHandler;
use windows::Graphics::Capture::{Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Win32::Foundation::{HWND, LPARAM, RECT, TRUE};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_UNKNOWN};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIAdapter1, IDXGIDevice, IDXGIFactory1};
use windows::Win32::Graphics::Gdi::HMONITOR;
use windows::Win32::System::WinRT::Direct3D11::{CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{BOOL, Interface};

/// Ventana capturable.
#[derive(Clone, Debug)]
pub struct Window {
    pub id: u32,
    pub title: String,
    pub app: String,
    pub width: u32,
    pub height: u32,
}

fn window_text(hwnd: HWND) -> String {
    let mut buf = [0u16; 512];
    // SAFETY: búfer local con su capacidad.
    let len = unsafe { GetWindowTextW(hwnd, &mut buf) };
    String::from_utf16_lossy(&buf[..len.max(0) as usize])
}

/// Nombre del ejecutable de la ventana («chrome»).
fn window_app(hwnd: HWND) -> (String, u32) {
    use windows::Win32::System::Threading::{
        OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
    };
    let mut pid = 0u32;
    // SAFETY: salida a una variable local.
    unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
    // SAFETY: handle propio que se cierra al acabar; búfer local con su capacidad.
    let name = unsafe {
        let Ok(process) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else { return (String::new(), pid) };
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(process, PROCESS_NAME_WIN32, windows::core::PWSTR(buf.as_mut_ptr()), &mut len);
        let _ = windows::Win32::Foundation::CloseHandle(process);
        if ok.is_err() {
            return (String::new(), pid);
        }
        String::from_utf16_lossy(&buf[..len as usize])
    };
    let stem = std::path::Path::new(&name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    (stem, pid)
}

fn is_capturable(hwnd: HWND) -> bool {
    use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
    // SAFETY: consultas sobre un HWND que da el sistema; salidas locales.
    unsafe {
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return false;
        }
        let ex = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if ex & WS_EX_TOOLWINDOW.0 != 0 || GetAncestor(hwnd, GA_ROOT) != hwnd {
            return false;
        }
        // Las ventanas «ocultas» de las apps UWP están visibles pero encubiertas.
        let mut cloaked = 0u32;
        let _ = DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, (&mut cloaked as *mut u32).cast(), 4);
        cloaked == 0
    }
}

/// Ventanas visibles con título, de otras apps.
pub fn windows() -> Vec<Window> {
    unsafe extern "system" fn each(hwnd: HWND, data: LPARAM) -> BOOL {
        // SAFETY: `data` es el `&mut Vec` de `windows()`, vivo durante la enumeración.
        unsafe { (*(data.0 as *mut Vec<HWND>)).push(hwnd) };
        TRUE
    }
    let mut handles: Vec<HWND> = Vec::new();
    // SAFETY: enumeración síncrona; `handles` sobrevive a la llamada.
    let _ = unsafe { EnumWindows(Some(each), LPARAM(&mut handles as *mut _ as isize)) };
    let own = std::process::id();
    handles
        .into_iter()
        .filter(|&h| is_capturable(h))
        .filter_map(|hwnd| {
            let title = window_text(hwnd);
            let (app, pid) = window_app(hwnd);
            let mut rect = RECT::default();
            // SAFETY: salida local.
            unsafe { GetWindowRect(hwnd, &mut rect) }.ok()?;
            let (w, h) = ((rect.right - rect.left).max(0) as u32, (rect.bottom - rect.top).max(0) as u32);
            (!title.is_empty() && pid != own && w >= 120 && h >= 80)
                .then(|| Window { id: hwnd.0 as usize as u32, title, app, width: w, height: h })
        })
        .collect()
}

/// ¿Sigue existiendo la ventana `id`?
pub fn window_exists(id: u32) -> bool {
    // SAFETY: consulta sin efectos sobre un valor cualquiera.
    unsafe { IsWindow(Some(HWND(id as usize as *mut _))).as_bool() }
}

#[derive(Clone, Copy, Debug)]
pub enum Target {
    /// `HMONITOR` (ver `cg::monitors`).
    Monitor(isize),
    Window(u32),
}

/// Dispositivo D3D11 para leer los frames.
/// El adaptador al que está conectado `monitor`. En portátiles con dos GPU, WGC
/// entrega frames negros si el dispositivo es de la otra.
fn adapter_of(monitor: HMONITOR) -> Option<IDXGIAdapter1> {
    // SAFETY: fábrica y enumeración DXGI con salidas locales.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        (0..).map_while(|i| factory.EnumAdapters1(i).ok()).find(|adapter| {
            (0..).map_while(|j| adapter.EnumOutputs(j).ok()).any(|output| output.GetDesc().is_ok_and(|d| d.Monitor == monitor))
        })
    }
}

fn d3d_device(monitor: HMONITOR) -> windows::core::Result<(ID3D11Device, ID3D11DeviceContext, IDirect3DDevice)> {
    let (mut device, mut context) = (None, None);
    let adapter = adapter_of(monitor);
    // Con adaptador explícito el tipo de driver tiene que ser UNKNOWN.
    let driver = if adapter.is_some() { D3D_DRIVER_TYPE_UNKNOWN } else { D3D_DRIVER_TYPE_HARDWARE };
    // SAFETY: salidas locales.
    unsafe {
        D3D11CreateDevice(
            adapter.as_ref().map(|a| a.cast::<IDXGIAdapter>()).transpose()?.as_ref(),
            driver,
            Default::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            None,
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )?;
    }
    let device = device.ok_or_else(windows::core::Error::empty)?;
    let context = context.ok_or_else(windows::core::Error::empty)?;
    let dxgi: IDXGIDevice = device.cast()?;
    // SAFETY: dispositivo DXGI válido.
    let winrt: IDirect3DDevice = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi)? }.cast()?;
    Ok((device, context, winrt))
}

struct Reader {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    staging: Option<(ID3D11Texture2D, u32, u32)>,
}

// SAFETY: el dispositivo D3D11 es multihilo y el contexto sólo lo usa el
// callback de frames de WGC (uno a la vez, bajo `Mutex`).
unsafe impl Send for Reader {}

impl Reader {
    fn read(&mut self, texture: &ID3D11Texture2D) -> windows::core::Result<Option<PixelBuffer>> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: salida local.
        unsafe { texture.GetDesc(&mut desc) };
        let (w, h) = (desc.Width, desc.Height);
        if self.staging.as_ref().is_none_or(|(_, sw, sh)| (*sw, *sh) != (w, h)) {
            let staging_desc = D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut staging = None;
            // SAFETY: descripción local; salida local.
            unsafe { self.device.CreateTexture2D(&staging_desc, None, Some(&mut staging))? };
            self.staging = staging.map(|t| (t, w, h));
        }
        let Some((staging, ..)) = &self.staging else { return Ok(None) };
        let Some(mut out) = PixelBufferMut::new(w as usize, h as usize, FORMAT_BGRA, ColorMatrix::Bt709) else {
            return Ok(None);
        };
        // SAFETY: texturas del mismo tamaño y formato; la memoria mapeada se lee
        // entre Map y Unmap, fila a fila dentro de `RowPitch × alto`.
        unsafe {
            self.context.CopyResource(staging, texture);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let bytes = std::slice::from_raw_parts(mapped.pData as *const u8, mapped.RowPitch as usize * h as usize);
            out.copy_plane(0, bytes, mapped.RowPitch as usize);
            self.context.Unmap(staging, 0);
        }
        Ok(Some(out.into_shared()))
    }
}

/// El dispositivo WinRT para rehacer el pool desde el callback de frames.
struct AgileDevice(IDirect3DDevice);
// SAFETY: el IDirect3DDevice de WinRT es ágil (se puede usar desde cualquier hilo).
unsafe impl Send for AgileDevice {}
// SAFETY: ver `Send`.
unsafe impl Sync for AgileDevice {}

impl AgileDevice {
    fn get(&self) -> &IDirect3DDevice {
        &self.0
    }
}

/// Una captura en marcha. Se detiene al soltarla.
pub struct ScreenStream {
    session: GraphicsCaptureSession,
    pool: Direct3D11CaptureFramePool,
    closed: Arc<AtomicBool>,
    interval_ns: Arc<AtomicU64>,
}

// SAFETY: objetos WinRT ágiles (el pool es «free threaded»).
unsafe impl Send for ScreenStream {}
// SAFETY: ver `Send`.
unsafe impl Sync for ScreenStream {}

fn create_item(target: Target) -> windows::core::Result<GraphicsCaptureItem> {
    let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()?;
    // SAFETY: handles que da el sistema; si ya no existen, la llamada falla.
    unsafe {
        match target {
            Target::Monitor(handle) => interop.CreateForMonitor(HMONITOR(handle as *mut _)),
            Target::Window(id) => interop.CreateForWindow(HWND(id as usize as *mut _)),
        }
    }
}

impl ScreenStream {
    /// Empieza a capturar `target`. `on_frame` recibe cada imagen BGRA
    /// (como mucho una por `interval`) en un hilo del sistema.
    pub fn start(
        target: Target,
        cursor: bool,
        interval: std::time::Duration,
        on_frame: impl Fn(PixelBuffer) + Send + Sync + 'static,
    ) -> Result<Self, String> {
        crate::com();
        let start = || -> windows::core::Result<Self> {
            let item = create_item(target)?;
            let monitor = match target {
                Target::Monitor(handle) => HMONITOR(handle as *mut _),
                // SAFETY: consulta sobre una ventana (si ya no existe, da la principal).
                Target::Window(id) => unsafe {
                    windows::Win32::Graphics::Gdi::MonitorFromWindow(HWND(id as usize as *mut _), windows::Win32::Graphics::Gdi::MONITOR_DEFAULTTOPRIMARY)
                },
            };
            let (device, context, winrt) = d3d_device(monitor)?;
            let size = item.Size()?;
            let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(&winrt, DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, size)?;
            let session = pool.CreateCaptureSession(&item)?;
            let _ = session.SetIsCursorCaptureEnabled(cursor);
            // Sin el borde amarillo (Windows 11); en Windows 10 no se puede quitar.
            let _ = session.SetIsBorderRequired(false);
            let closed = Arc::new(AtomicBool::new(false));
            let closed2 = closed.clone();
            item.Closed(&TypedEventHandler::new(move |_, _| {
                closed2.store(true, Ordering::Relaxed);
                Ok(())
            }))?;
            let interval_ns = Arc::new(AtomicU64::new(interval.as_nanos() as u64));
            let (interval2, last) = (interval_ns.clone(), AtomicU64::new(0));
            let reader = std::sync::Mutex::new(Reader { device, context, staging: None });
            let size = std::sync::Mutex::new(size);
            let winrt2 = AgileDevice(winrt.clone());
            let started = std::time::Instant::now();
            pool.FrameArrived(&TypedEventHandler::new(move |pool: windows::core::Ref<Direct3D11CaptureFramePool>, _| {
                let Some(pool) = pool.as_ref() else { return Ok(()) };
                let frame = pool.TryGetNextFrame()?;
                let content = frame.ContentSize()?;
                {
                    let mut size = size.lock().unwrap_or_else(|e| e.into_inner());
                    if (content.Width, content.Height) != (size.Width, size.Height) {
                        // La ventana cambió de tamaño: el pool se rehace y el siguiente frame ya trae el nuevo.
                        *size = content;
                        pool.Recreate(winrt2.get(), DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, content)?;
                        return Ok(());
                    }
                }
                let now = started.elapsed().as_nanos() as u64;
                let previous = last.load(Ordering::Relaxed);
                // Margen de 2 ms: los frames de 60 Hz no deben caer a 30 por un poco de retraso.
                if previous != 0 && now.saturating_sub(previous) + 2_000_000 < interval2.load(Ordering::Relaxed) {
                    return Ok(());
                }
                last.store(now, Ordering::Relaxed);
                let surface = frame.Surface()?;
                let access: IDirect3DDxgiInterfaceAccess = surface.cast()?;
                // SAFETY: la superficie de un frame de WGC es una textura D3D11.
                let texture: ID3D11Texture2D = unsafe { access.GetInterface()? };
                let image = reader.lock().unwrap_or_else(|e| e.into_inner()).read(&texture)?;
                if let Some(image) = image {
                    crate::from_system_or((), || on_frame(image));
                }
                Ok(())
            }))?;
            session.StartCapture()?;
            Ok(Self { session, pool, closed, interval_ns })
        };
        start().map_err(|e| e.to_string())
    }

    /// Se cerró lo que se captura (ventana cerrada, monitor desconectado).
    pub fn closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }

    pub fn set_frame_interval(&self, interval: std::time::Duration) {
        self.interval_ns.store(interval.as_nanos() as u64, Ordering::Relaxed);
    }
}

impl Drop for ScreenStream {
    fn drop(&mut self) {
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

/// Windows.Graphics.Capture está disponible (Windows 10 1903 o posterior).
pub fn supported() -> bool {
    GraphicsCaptureSession::IsSupported().unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_the_main_monitor() {
        let monitor = crate::cg::monitors().into_iter().find(|m| m.primary).expect("monitor principal");
        let (tx, rx) = std::sync::mpsc::sync_channel(4);
        let stream = ScreenStream::start(Target::Monitor(monitor.handle), true, std::time::Duration::from_millis(16), move |f| {
            let _ = tx.try_send(f);
        })
        .expect("captura");
        // Algo tiene que cambiar para que llegue un frame: el primero siempre llega.
        let frame = rx.recv_timeout(std::time::Duration::from_secs(5)).expect("frame");
        assert_eq!(frame.pixel_format(), FORMAT_BGRA);
        assert!(frame.width() >= 640 && frame.height() >= 480, "{frame:?}");
        // Opaca: el compositor trata BGRA como premultiplicado.
        let lock = frame.lock_read().unwrap();
        let row = lock.plane(0).unwrap().row(frame.height() / 2, frame.width() * 4).to_vec();
        assert!(row.chunks_exact(4).all(|p| p[3] == 255), "alfa {:?}", &row[..16]);
        let lit = |f: &PixelBuffer| {
            let lock = f.lock_read().unwrap();
            let plane = lock.plane(0).unwrap();
            (0..f.height()).step_by(16).flat_map(|y| plane.row(y, f.width() * 4).chunks_exact(4).map(|p| p[0] | p[1] | p[2]).collect::<Vec<_>>()).filter(|v| *v > 8).count()
        };
        assert!(lit(&frame) > 0, "primer frame negro");
        drop(lock);
        for i in 0..10 {
            if let Ok(f) = rx.recv_timeout(std::time::Duration::from_millis(500)) {
                eprintln!("frame {i}: {} px con luz", lit(&f));
            }
        }
        assert!(!stream.closed());
        assert!(!windows().is_empty());
    }
}
