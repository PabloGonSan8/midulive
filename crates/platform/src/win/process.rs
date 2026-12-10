//! Información y ajustes del proceso en Windows: CPU, memoria, prioridad de
//! hilos, versión del sistema y estado de energía.

use windows::Win32::Foundation::FILETIME;
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetProcessTimes, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST,
};

/// Ejecuta `work` en un hilo propio llamado `name`, sin dejar escapar un pánico.
pub fn spawn_detached(name: &str, work: impl FnOnce() + Send + 'static) {
    let clean: String = name.chars().filter(|&c| c != '\0').collect();
    let slot = std::sync::Arc::new(std::sync::Mutex::new(Some(work)));
    let inner = slot.clone();
    let spawned = std::thread::Builder::new().name(clean).spawn(move || {
        if let Some(work) = inner.lock().unwrap_or_else(|e| e.into_inner()).take() {
            crate::from_system_or((), work);
        }
    });
    if let Err(e) = spawned {
        // Sin hilos libres, en este: no se pierde el cierre de una sesión nativa.
        log::error!("No se pudo crear el hilo {name}: {e}; se ejecuta en el actual");
        if let Some(work) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
            crate::from_system_or((), work);
        }
    }
}

fn filetime_secs(t: FILETIME) -> f64 {
    ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) as f64 / 1e7
}

/// Segundos de CPU (usuario + sistema) que lleva consumidos el proceso.
pub fn cpu_time_secs() -> f64 {
    let (mut creation, mut exit, mut kernel, mut user) = Default::default();
    // SAFETY: pseudo-handle del proceso actual y punteros a variables locales.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut creation, &mut exit, &mut kernel, &mut user) };
    if ok.is_err() {
        return 0.0;
    }
    filetime_secs(kernel) + filetime_secs(user)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadQos {
    UserInteractive,
    UserInitiated,
    Utility,
}

/// Prioridad del hilo actual según su clase de trabajo.
pub fn set_thread_qos(qos: ThreadQos) -> bool {
    let priority = match qos {
        ThreadQos::UserInteractive => THREAD_PRIORITY_HIGHEST,
        ThreadQos::UserInitiated => THREAD_PRIORITY_ABOVE_NORMAL,
        ThreadQos::Utility => THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: pseudo-handle del hilo actual, sin punteros.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) }.is_ok()
}

/// Memoria física del proceso (conjunto de trabajo), en bytes.
pub fn phys_footprint() -> Option<u64> {
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: estructura local del tamaño indicado.
    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) }.ok()?;
    Some(counters.WorkingSetSize as u64)
}

fn memory_status() -> Option<MEMORYSTATUSEX> {
    let mut status = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: estructura local con su tamaño en `dwLength`.
    unsafe { GlobalMemoryStatusEx(&mut status) }.ok()?;
    Some(status)
}

fn registry_string(path: &str, value: &str) -> Option<String> {
    use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    use windows::core::PCWSTR;
    let (path, value) = (crate::wide(path), crate::wide(value));
    let mut buf = [0u16; 256];
    let mut size = (buf.len() * 2) as u32;
    // SAFETY: cadenas terminadas en nulo y búfer local de `size` bytes.
    let rc = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(path.as_ptr()),
            PCWSTR(value.as_ptr()),
            RRF_RT_REG_SZ,
            None,
            Some(buf.as_mut_ptr().cast()),
            Some(&mut size),
        )
    };
    if rc.is_err() {
        return None;
    }
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..len]).trim().to_string())
}

/// Versión de Windows («10.0.26100»).
pub fn os_version() -> String {
    const KEY: &str = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion";
    let build = registry_string(KEY, "CurrentBuildNumber").unwrap_or_default();
    let name = registry_string(KEY, "ProductName").unwrap_or_else(|| "Windows".into());
    // Windows 11 sigue diciendo «Windows 10» en ProductName.
    let name = match build.parse::<u32>() {
        Ok(b) if b >= 22000 => name.replace("Windows 10", "Windows 11"),
        _ => name,
    };
    format!("{name} (build {build})")
}

/// Equivalentes de los `sysctl` de macOS que usa la app.
pub fn sysctl_string(name: &str) -> Option<String> {
    match name {
        "machdep.cpu.brand_string" => {
            registry_string(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
        }
        "kern.osproductversion" => Some(os_version()),
        _ => None,
    }
}

pub fn sysctl_u64(name: &str) -> Option<u64> {
    match name {
        "hw.memsize" => memory_status().map(|s| s.ullTotalPhys),
        "hw.pagesize" => Some(4096),
        "vm.page_free_count" => memory_status().map(|s| s.ullAvailPhys / 4096),
        "hw.physicalcpu" => Some(physical_cores() as u64),
        "hw.logicalcpu" => std::thread::available_parallelism().ok().map(|n| n.get() as u64),
        _ => None,
    }
}

/// Idiomas preferidos del usuario («es-ES», «en-US»…).
pub fn preferred_languages() -> Vec<String> {
    use windows::Win32::Globalization::{GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};
    use windows::core::PWSTR;
    let (mut count, mut len) = (0u32, 0u32);
    // SAFETY: consulta de tamaño (búfer nulo).
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, None, &mut len) }.is_err() {
        return Vec::new();
    }
    let mut buf = vec![0u16; len as usize];
    // SAFETY: búfer de `len` caracteres.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, Some(PWSTR(buf.as_mut_ptr())), &mut len) }
        .is_err()
    {
        return Vec::new();
    }
    buf.split(|&c| c == 0).filter(|s| !s.is_empty()).map(String::from_utf16_lossy).collect()
}

/// Bytes libres para el usuario en el disco de `path`.
pub fn free_disk_space(path: &std::path::Path) -> Option<u64> {
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    use windows::core::PCWSTR;
    let path = crate::wide(&path.to_string_lossy());
    let mut free = 0u64;
    // SAFETY: ruta terminada en nulo y salida a una variable local.
    unsafe { GetDiskFreeSpaceExW(PCWSTR(path.as_ptr()), Some(&mut free), None, None) }.ok()?;
    Some(free)
}

/// Mientras vive, Windows no suspende el equipo (ni apaga la pantalla si se pide).
pub struct Activity {
    _private: (),
}

impl Activity {
    pub fn begin(keep_display: bool) -> Self {
        use windows::Win32::System::Power::{ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, SetThreadExecutionState};
        let mut flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED;
        if keep_display {
            flags |= ES_DISPLAY_REQUIRED;
        }
        // SAFETY: sin punteros. El estado es del proceso (no del hilo, pese al nombre).
        unsafe { SetThreadExecutionState(flags) };
        Self { _private: () }
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        use windows::Win32::System::Power::{ES_CONTINUOUS, SetThreadExecutionState};
        // SAFETY: sin punteros; vuelve al estado normal.
        unsafe { SetThreadExecutionState(ES_CONTINUOUS) };
    }
}

/// Tarjeta gráfica (para Twitch Enhanced Broadcasting).
#[derive(Clone, Debug)]
pub struct Gpu {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_video_memory: u64,
    pub shared_system_memory: u64,
    pub driver_version: Option<String>,
}

/// Adaptadores de hardware, en el orden de DXGI (el primero, el principal).
pub fn gpus() -> Vec<Gpu> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1, IDXGIFactory1};
    use windows::core::Interface;
    // SAFETY: factoría y adaptadores COM; las descripciones son estructuras locales.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return Vec::new() };
        (0..)
            .map_while(|i| factory.EnumAdapters1(i).ok())
            .filter_map(|adapter: IDXGIAdapter1| {
                let desc = adapter.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    return None;
                }
                let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                let driver_version = adapter
                    .cast::<windows::Win32::Graphics::Dxgi::IDXGIAdapter>()
                    .ok()
                    .and_then(|a| a.CheckInterfaceSupport(&windows::Win32::Graphics::Dxgi::IDXGIDevice::IID).ok())
                    .map(|v| {
                        let v = v as u64;
                        format!("{}.{}.{}.{}", v >> 48, (v >> 32) & 0xffff, (v >> 16) & 0xffff, v & 0xffff)
                    });
                Some(Gpu {
                    name: String::from_utf16_lossy(&desc.Description[..len]),
                    vendor_id: desc.VendorId,
                    device_id: desc.DeviceId,
                    dedicated_video_memory: desc.DedicatedVideoMemory as u64,
                    shared_system_memory: desc.SharedSystemMemory as u64,
                    driver_version,
                })
            })
            .collect()
    }
}

/// Núcleos físicos.
pub fn physical_cores() -> usize {
    use windows::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX};
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut len = 0u32;
    // SAFETY: primero la consulta de tamaño; después un búfer de `len` bytes
    // alineado a 8, recorrido por el campo `Size` de cada entrada.
    unsafe {
        let _ = GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut len);
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        let ptr = buf.as_mut_ptr().cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        if GetLogicalProcessorInformationEx(RelationProcessorCore, Some(ptr), &mut len).is_err() {
            return logical;
        }
        let (mut offset, mut cores) = (0usize, 0usize);
        while offset < len as usize {
            let entry = &*(buf.as_ptr().cast::<u8>().add(offset).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>());
            cores += 1;
            offset += entry.Size.max(1) as usize;
        }
        cores.max(1)
    }
}
