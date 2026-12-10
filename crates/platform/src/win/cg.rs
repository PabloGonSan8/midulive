//! Pantallas conectadas. Windows no da ids estables a los monitores (`HMONITOR`
//! cambia al reconectar): el id es un hash del nombre del dispositivo
//! (`\\.\DISPLAY1`) y el «UUID», el id de instancia del monitor físico.

use windows::Win32::Foundation::{LPARAM, RECT, TRUE};
use windows::Win32::Graphics::Gdi::{
    DISPLAY_DEVICEW, EnumDisplayDevicesW, EnumDisplayMonitors, GetMonitorInfoW, HDC,
    HMONITOR, MONITORINFOEXW,
};
use windows::Win32::UI::WindowsAndMessaging::{EDD_GET_DEVICE_INTERFACE_NAME, MONITORINFOF_PRIMARY};
use windows::core::{BOOL, PCWSTR};

/// Un monitor activo.
#[derive(Clone, Debug)]
pub struct Monitor {
    pub id: u32,
    pub handle: isize,
    /// `\\.\DISPLAY1`
    pub device: String,
    /// Nombre legible («DELL U2720Q»).
    pub name: String,
    pub primary: bool,
    /// Rectángulo en el escritorio virtual (px físicos): x, y, ancho, alto.
    pub rect: (i32, i32, u32, u32),
}

fn id_of(device: &str) -> u32 {
    // FNV-1a: estable entre ejecuciones (el `Hasher` de std no lo garantiza).
    device.bytes().fold(0x811c_9dc5u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193)) | 1
}

fn utf16(buf: &[u16]) -> String {
    String::from_utf16_lossy(&buf[..buf.iter().position(|&c| c == 0).unwrap_or(buf.len())])
}

/// Monitor físico conectado a `device`: (nombre, id de interfaz).
fn monitor_device(device: &str) -> (String, String) {
    let wide = crate::wide(device);
    let mut info = DISPLAY_DEVICEW { cb: std::mem::size_of::<DISPLAY_DEVICEW>() as u32, ..Default::default() };
    // SAFETY: nombre terminado en nulo y estructura local con su tamaño en `cb`.
    let ok = unsafe { EnumDisplayDevicesW(PCWSTR(wide.as_ptr()), 0, &mut info, EDD_GET_DEVICE_INTERFACE_NAME) };
    if !ok.as_bool() {
        return (String::new(), String::new());
    }
    (utf16(&info.DeviceString), utf16(&info.DeviceID))
}

pub fn monitors() -> Vec<Monitor> {
    unsafe extern "system" fn each(monitor: HMONITOR, _: HDC, _: *mut RECT, data: LPARAM) -> BOOL {
        // SAFETY: `data` es el `&mut Vec` que pasa `monitors` y vive durante la enumeración.
        let list = unsafe { &mut *(data.0 as *mut Vec<HMONITOR>) };
        list.push(monitor);
        TRUE
    }
    let mut handles: Vec<HMONITOR> = Vec::new();
    // SAFETY: callback sin estado global; `handles` sobrevive a la llamada síncrona.
    let _ = unsafe { EnumDisplayMonitors(None, None, Some(each), LPARAM(&mut handles as *mut _ as isize)) };
    handles
        .into_iter()
        .filter_map(|handle| {
            let mut info = MONITORINFOEXW::default();
            info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
            // SAFETY: MONITORINFOEXW empieza por MONITORINFO, con su tamaño en cbSize.
            unsafe { GetMonitorInfoW(handle, &mut info as *mut _ as *mut _) }.ok().ok()?;
            let device = utf16(&info.szDevice);
            let r = info.monitorInfo.rcMonitor;
            let (name, _) = monitor_device(&device);
            Some(Monitor {
                id: id_of(&device),
                handle: handle.0 as isize,
                name: if name.is_empty() { device.clone() } else { name },
                primary: info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY != 0,
                rect: (r.left, r.top, (r.right - r.left).max(0) as u32, (r.bottom - r.top).max(0) as u32),
                device,
            })
        })
        .collect()
}

/// Ids de las pantallas activas.
pub fn active_displays() -> Vec<u32> {
    monitors().into_iter().map(|m| m.id).collect()
}

/// Identificador del monitor físico de la pantalla `id` (vacío si no se conoce).
pub fn display_uuid(id: u32) -> String {
    monitors()
        .into_iter()
        .find(|m| m.id == id)
        .map(|m| {
            let (_, interface) = monitor_device(&m.device);
            if interface.is_empty() { m.device } else { interface }
        })
        .unwrap_or_default()
}

/// La pantalla principal.
pub fn main_display_id() -> u32 {
    let list = monitors();
    list.iter().find(|m| m.primary).or(list.first()).map_or(0, |m| m.id)
}

#[cfg(test)]
mod tests {
    #[test]
    fn ids_are_stable_and_nonzero() {
        assert_eq!(super::id_of(r"\\.\DISPLAY1"), super::id_of(r"\\.\DISPLAY1"));
        assert_ne!(super::id_of(r"\\.\DISPLAY1"), super::id_of(r"\\.\DISPLAY2"));
        assert_ne!(super::id_of(""), 0);
    }
}
