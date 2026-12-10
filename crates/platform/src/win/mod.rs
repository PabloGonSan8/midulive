//! Implementaciones para Windows de la capa de plataforma. Mismos nombres de
//! módulo que en macOS donde la app comparte código (`cv`, `process`, `cg`,
//! `input`, `iokit`); el resto son propios de Windows.

pub mod aac;
pub mod audio;
mod mf;
pub mod camera;
pub mod capture;
pub mod cg;
pub mod cv;
pub mod encoder;
pub mod input;
pub mod iokit;
pub mod media;
pub mod net;
pub mod process;
pub mod vision;
pub mod web;

/// Inicializa COM (multihilo) en el hilo actual. Idempotente.
pub(crate) fn com() {
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
    // SAFETY: sin punteros; si el hilo ya tenía COM, devuelve S_FALSE o
    // RPC_E_CHANGED_MODE y se sigue con el modo que tenga.
    let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
}

/// COM multihilo mientras vive la guarda, y se deja el hilo como estaba al
/// soltarla. Para llamadas sueltas desde hilos que no son nuestros (el pool de
/// GPUI es el pool de Windows): dejar COM iniciado en ellos rompe a otros
/// usuarios del pool, p. ej. el selector de carpetas, que no llega a mostrarse.
pub(crate) struct ComScope(bool);

pub(crate) fn com_scope() -> ComScope {
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
    // SAFETY: sin punteros. S_OK y S_FALSE se emparejan con CoUninitialize;
    // RPC_E_CHANGED_MODE (el hilo ya tenía otro modo) no.
    ComScope(unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok())
}

impl Drop for ComScope {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: empareja el CoInitializeEx que sí tuvo éxito.
            unsafe { windows::Win32::System::Com::CoUninitialize() };
        }
    }
}

/// Inicia Media Foundation una vez por proceso.
pub(crate) fn media_foundation() -> bool {
    use std::sync::OnceLock;
    use windows::Win32::Media::MediaFoundation::{MF_VERSION, MFSTARTUP_FULL, MFStartup};
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| {
        let _com = com_scope();
        // SAFETY: sin punteros; se llama una vez y nunca se apaga (vive lo que el proceso).
        unsafe { MFStartup(MF_VERSION, MFSTARTUP_FULL) }.is_ok()
    })
}

/// Texto UTF-16 terminado en nulo.
pub(crate) fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Ejecuta un callback del sistema sin dejar que un pánico cruce el FFI.
pub(crate) fn from_system_or<R>(default: R, f: impl FnOnce() -> R) -> R {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}
