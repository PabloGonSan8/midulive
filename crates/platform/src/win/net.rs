//! Espera a que unos sockets tengan datos (WSAPoll), para el chat de Twitch.

use std::os::windows::io::RawSocket;
use windows::Win32::Networking::WinSock::{POLLRDNORM, SOCKET, WSAPOLLFD, WSAPoll};

/// Espera hasta `timeout_ms` a que algún socket sea legible (o se cierre).
/// Devuelve, por socket, si tiene algo.
pub fn wait_readable(sockets: &[RawSocket], timeout_ms: i32) -> Vec<bool> {
    let mut fds: Vec<WSAPOLLFD> =
        sockets.iter().map(|&s| WSAPOLLFD { fd: SOCKET(s as usize), events: POLLRDNORM, revents: Default::default() }).collect();
    // SAFETY: array local de `fds.len()` estructuras; los sockets los mantiene vivos quien llama.
    let ready = unsafe { WSAPoll(fds.as_mut_ptr(), fds.len() as u32, timeout_ms) };
    fds.iter().map(|f| ready > 0 && f.revents.0 != 0).collect()
}
