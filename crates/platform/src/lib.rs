// SPDX-License-Identifier: GPL-3.0-only
// Copyright © 2026 Miguel Ángel Durán (midudev). Additional terms under
// section 7 of the license (attribution, trademarks): see NOTICE.md.
//! Capa segura sobre los frameworks de macOS que usa Midulive.
//!
//! Todo el código `unsafe` del proyecto vive en este crate: llamadas FFI
//! (VideoToolbox, AudioToolbox, CoreMedia, IOKit, libc), métodos de
//! Objective-C que `objc2` todavía marca como `unsafe` (no auditados),
//! delegados (`define_class!`) y el acceso a la memoria de los `CVPixelBuffer`.
//!
//! Cada función pública es segura con cualquier argumento: los requisitos de
//! cada llamada se comprueban o se garantizan aquí, y cada bloque `unsafe`
//! explica por qué es correcto. La aplicación (`midulive`) declara
//! `#![forbid(unsafe_code)]` y sólo usa estas APIs.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_os = "macos")]
pub mod aac;
#[cfg(target_os = "macos")]
pub mod av;
#[cfg(target_os = "macos")]
pub mod capture;
#[cfg(target_os = "macos")]
pub mod cf;
#[cfg(target_os = "macos")]
pub mod cg;
#[cfg(target_os = "macos")]
pub mod ci;
#[cfg(target_os = "macos")]
pub mod cm;
#[cfg(target_os = "macos")]
pub mod consts;
#[cfg(target_os = "macos")]
pub mod cv;
#[cfg(target_os = "macos")]
pub mod input;
#[cfg(target_os = "macos")]
pub mod iokit;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
pub mod process;
#[cfg(target_os = "macos")]
pub mod text;
#[cfg(target_os = "macos")]
pub mod vision;
#[cfg(target_os = "macos")]
pub mod vt;
#[cfg(target_os = "macos")]
pub mod web;

#[cfg(windows)]
mod win;
#[cfg(windows)]
pub use win::*;

/// Ejecuta código de Rust llamado desde el sistema (callbacks, delegados,
/// bloques) dentro de un `autoreleasepool`. Un pánico no puede atravesar marcos
/// de C/Objective-C: si ocurre, el hook ya lo ha registrado en disco y se
/// devuelve el valor de reserva sin tumbar la emisión.
#[cfg(target_os = "macos")]
pub(crate) fn from_system_or<R>(default: R, f: impl FnOnce() -> R) -> R {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| objc2::rc::autoreleasepool(|_| f()))) {
        Ok(value) => value,
        Err(_) => default,
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn from_system(f: impl FnOnce()) {
    from_system_or((), f);
}
