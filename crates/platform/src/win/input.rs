//! Botones extra del ratón capturados en todo el sistema con un hook de bajo
//! nivel (`WH_MOUSE_LL`). Mismos números que en macOS: 2 = rueda, 3 = atrás
//! (XBUTTON1), 4 = adelante (XBUTTON2). Los capturados no llegan a otras apps.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, GetMessageW, HC_ACTION, MSG, MSLLHOOKSTRUCT, SetWindowsHookExW, WH_MOUSE_LL, WM_MBUTTONDOWN,
    WM_MBUTTONUP, WM_XBUTTONDOWN, WM_XBUTTONUP,
};

pub const FIRST_EXTRA_BUTTON: i64 = 2;

struct State {
    buttons: Arc<AtomicU64>,
    learning: Arc<AtomicBool>,
    on_press: Box<dyn Fn(i64) + Send + Sync>,
}

/// El hook es global al proceso: una sola captura a la vez.
static STATE: OnceLock<State> = OnceLock::new();

pub struct MouseButtonHook {
    buttons: Arc<AtomicU64>,
    learning: Arc<AtomicBool>,
}

impl MouseButtonHook {
    pub fn start(on_press: impl Fn(i64) + Send + Sync + 'static) -> Self {
        let buttons = Arc::new(AtomicU64::new(0));
        let learning = Arc::new(AtomicBool::new(false));
        let state = State { buttons: buttons.clone(), learning: learning.clone(), on_press: Box::new(on_press) };
        if STATE.set(state).is_err() {
            log::warn!("Botones del ratón: ya había una captura");
            return Self { buttons, learning };
        }
        let spawned = std::thread::Builder::new().name("midulive-mouse".into()).spawn(|| {
            // SAFETY: el callback cumple el contrato de LowLevelMouseProc; un hook
            // de bajo nivel no necesita módulo y se atiende en este hilo.
            let hook = unsafe { SetWindowsHookExW(WH_MOUSE_LL, Some(callback), None, 0) };
            if let Err(e) = hook {
                log::warn!("Botones del ratón: no se pudo instalar el hook: {e}");
                return;
            }
            log::info!("Botones del ratón: capturando");
            let mut msg = MSG::default();
            // El hook sólo se atiende mientras el hilo bombea mensajes.
            // SAFETY: estructura local; el bucle vive lo que el proceso.
            while unsafe { GetMessageW(&mut msg, None, 0, 0) }.as_bool() {}
        });
        if let Err(e) = spawned {
            log::warn!("No se pudo crear el hilo del ratón: {e}");
        }
        Self { buttons, learning }
    }

    pub fn set_buttons(&self, buttons: impl IntoIterator<Item = i64>) {
        let mask = buttons.into_iter().filter(|b| (FIRST_EXTRA_BUTTON..64).contains(b)).fold(0u64, |m, b| m | 1 << b);
        self.buttons.store(mask, Ordering::Relaxed);
    }

    pub fn set_learning(&self, on: bool) {
        self.learning.store(on, Ordering::Relaxed);
    }
}

/// (botón, ¿pulsado?) de un mensaje del ratón.
fn button_of(message: u32, data: u32) -> Option<(i64, bool)> {
    match message {
        WM_MBUTTONDOWN => Some((2, true)),
        WM_MBUTTONUP => Some((2, false)),
        WM_XBUTTONDOWN | WM_XBUTTONUP => Some((2 + i64::from(data >> 16), message == WM_XBUTTONDOWN)),
        _ => None,
    }
}

unsafe extern "system" fn callback(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let pass = || {
        // SAFETY: se reenvían los mismos argumentos recibidos.
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    };
    if code != HC_ACTION as i32 {
        return pass();
    }
    // SAFETY: con HC_ACTION, `lparam` apunta a un MSLLHOOKSTRUCT válido durante la llamada.
    let info = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
    let swallow = crate::from_system_or(false, || {
        let Some(state) = STATE.get() else { return false };
        let Some((button, down)) = button_of(wparam.0 as u32, info.mouseData) else { return false };
        let captured = state.learning.load(Ordering::Relaxed) || state.buttons.load(Ordering::Relaxed) & 1 << button != 0;
        if captured && down {
            (state.on_press)(button);
        }
        captured
    });
    if swallow { LRESULT(1) } else { pass() }
}

/// En Windows no hace falta permiso para el hook.
pub fn has_permission() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_buttons_like_macos() {
        assert_eq!(button_of(WM_MBUTTONDOWN, 0), Some((2, true)));
        assert_eq!(button_of(WM_XBUTTONDOWN, 1 << 16), Some((3, true)));
        assert_eq!(button_of(WM_XBUTTONUP, 2 << 16), Some((4, false)));
        assert_eq!(button_of(0x0201, 0), None);
    }
}
