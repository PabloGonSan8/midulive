//! Micrófonos y sonido del sistema con WASAPI (modo compartido).
//!
//! Se pide float estéreo a 48 kHz y Windows convierte lo que haga falta
//! (`AUTOCONVERTPCM`). El sonido del sistema es la salida por defecto en modo
//! «loopback»: sin nada sonando, Windows no entrega paquetes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Media::Audio::*;
use windows::Win32::Media::KernelStreaming::WAVE_FORMAT_EXTENSIBLE;
use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree, STGM_READ};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::PCWSTR;

#[derive(Clone, Debug, PartialEq)]
pub struct AudioDevice {
    pub id: String,
    pub name: String,
}

/// Llamar con COM iniciado en el hilo (`crate::com()` o `crate::com_scope()`).
fn enumerator() -> windows::core::Result<IMMDeviceEnumerator> {
    // SAFETY: CLSID e interfaz constantes.
    unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
}

fn describe(device: &IMMDevice) -> Option<AudioDevice> {
    // SAFETY: cadenas que devuelve el sistema (CoTaskMem) y se liberan aquí.
    unsafe {
        let id = device.GetId().ok()?;
        let text = id.to_string().ok()?;
        CoTaskMemFree(Some(id.0.cast()));
        let store = device.OpenPropertyStore(STGM_READ).ok()?;
        let name = store.GetValue(&PKEY_Device_FriendlyName).ok().map(|v| v.to_string()).unwrap_or_default();
        Some(AudioDevice { id: text, name })
    }
}

/// Micrófonos conectados.
pub fn inputs() -> Vec<AudioDevice> {
    let _com = crate::com_scope();
    let Ok(e) = enumerator() else { return Vec::new() };
    // SAFETY: colección que devuelve el sistema; índices dentro de su tamaño.
    unsafe {
        let Ok(list) = e.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE) else { return Vec::new() };
        let count = list.GetCount().unwrap_or(0);
        (0..count).filter_map(|i| list.Item(i).ok()).filter_map(|d| describe(&d)).collect()
    }
}

/// Micrófono por defecto del sistema.
pub fn default_input() -> Option<AudioDevice> {
    let _com = crate::com_scope();
    let e = enumerator().ok()?;
    // SAFETY: llamada sin punteros.
    let device = unsafe { e.GetDefaultAudioEndpoint(eCapture, eConsole) }.ok()?;
    describe(&device)
}

/// Id del micrófono `id` si está conectado (o del predeterminado con `None`).
pub fn connected_input(id: Option<&str>) -> Option<String> {
    match id {
        Some(id) => inputs().into_iter().find(|d| d.id == id).map(|d| d.id),
        None => default_input().map(|d| d.id),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// Micrófono (`None`: el predeterminado).
    Input(Option<String>),
    /// Lo que suena en la salida predeterminada.
    Loopback,
}

/// Captura de audio en marcha. Se detiene al soltarla.
pub struct AudioStream {
    stop: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    device_id: String,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn open(source: &Source) -> windows::core::Result<IMMDevice> {
    let e = enumerator()?;
    // SAFETY: id terminado en nulo; llamadas sin otros punteros.
    unsafe {
        match source {
            Source::Input(Some(id)) => {
                let wide = crate::wide(id);
                e.GetDevice(PCWSTR(wide.as_ptr()))
            }
            Source::Input(None) => e.GetDefaultAudioEndpoint(eCapture, eConsole),
            Source::Loopback => e.GetDefaultAudioEndpoint(eRender, eConsole),
        }
    }
}

impl AudioStream {
    /// `on_data` recibe bloques de float estéreo intercalado a `rate` Hz.
    pub fn start(source: Source, rate: u32, on_data: impl Fn(&[f32]) + Send + 'static) -> Result<Self, String> {
        let loopback = source == Source::Loopback;
        let (stop, alive) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(true)));
        let (stop2, alive2) = (stop.clone(), alive.clone());
        let opened_id = Arc::new(std::sync::Mutex::new(String::new()));
        let opened_id2 = opened_id.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("midulive-audio".into())
            .spawn(move || {
                // El dispositivo se abre aquí, con el COM de este hilo: quien llama
                // puede ser un hilo del pool, donde no debe quedar COM iniciado.
                crate::com();
                let device = match open(&source) {
                    Ok(device) => device,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        alive2.store(false, Ordering::Relaxed);
                        return;
                    }
                };
                *opened_id2.lock().unwrap_or_else(|e| e.into_inner()) = describe(&device).map(|d| d.id).unwrap_or_default();
                if let Err(e) = run(&device, loopback, rate, &stop2, &ready_tx, &on_data) {
                    let _ = ready_tx.send(Err(e.to_string()));
                    if !stop2.load(Ordering::Relaxed) {
                        log::warn!("Captura de audio detenida: {e}");
                    }
                }
                alive2.store(false, Ordering::Relaxed);
            })
            .map_err(|e| e.to_string())?;
        match ready_rx.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(Ok(())) => {
                let device_id = std::mem::take(&mut *opened_id.lock().unwrap_or_else(|e| e.into_inner()));
                Ok(Self { stop, alive, device_id, thread: Some(thread) })
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Err("el dispositivo de audio no responde".into()),
        }
    }

    /// Sigue capturando (el dispositivo no se ha desconectado ni ha fallado).
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    pub fn device_id(&self) -> &str {
        &self.device_id
    }
}

impl Drop for AudioStream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run(
    device: &IMMDevice,
    loopback: bool,
    rate: u32,
    stop: &AtomicBool,
    ready: &std::sync::mpsc::Sender<Result<(), String>>,
    on_data: &dyn Fn(&[f32]),
) -> windows::core::Result<()> {
    // SAFETY: interfaces de WASAPI usadas en su hilo; los punteros de datos que
    // da GetBuffer son válidos hasta ReleaseBuffer y cubren `frames × canales`.
    unsafe {
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        let format = WAVEFORMATEXTENSIBLE {
            Format: WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_EXTENSIBLE as u16,
                nChannels: 2,
                nSamplesPerSec: rate,
                nAvgBytesPerSec: rate * 8,
                nBlockAlign: 8,
                wBitsPerSample: 32,
                cbSize: 22,
            },
            Samples: WAVEFORMATEXTENSIBLE_0 { wValidBitsPerSample: 32 },
            dwChannelMask: 3,
            SubFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        };
        let mut flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        if loopback {
            flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
        }
        // 20 ms de búfer.
        client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 200_000, 0, &format.Format, None)?;
        let event = CreateEventW(None, false, false, None)?;
        client.SetEventHandle(event)?;
        let capture: IAudioCaptureClient = client.GetService()?;
        client.Start()?;
        let _ = ready.send(Ok(()));
        let mut silence = Vec::new();
        while !stop.load(Ordering::Relaxed) {
            // Con un tiempo de espera: en loopback sin sonido no llega ningún evento.
            WaitForSingleObject(event, 100);
            loop {
                let packet = capture.GetNextPacketSize()?;
                if packet == 0 {
                    break;
                }
                let (mut data, mut frames, mut buffer_flags) = (std::ptr::null_mut(), 0u32, 0u32);
                capture.GetBuffer(&mut data, &mut frames, &mut buffer_flags, None, None)?;
                let samples = frames as usize * 2;
                if buffer_flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                    silence.resize(samples, 0.0);
                    on_data(&silence);
                } else {
                    on_data(std::slice::from_raw_parts(data as *const f32, samples));
                }
                capture.ReleaseBuffer(frames)?;
            }
        }
        let _ = client.Stop();
        let _ = windows::Win32::Foundation::CloseHandle(event);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_opens_and_lists_inputs() {
        // Sin altavoces no hay loopback: no es un fallo del código.
        let Ok(stream) = AudioStream::start(Source::Loopback, 48_000, |_| {}) else { return };
        assert!(stream.is_alive());
        drop(stream);
        let inputs = inputs();
        if let Some(default) = default_input() {
            assert!(inputs.contains(&default), "{default:?} en {inputs:?}");
        }
    }
}
