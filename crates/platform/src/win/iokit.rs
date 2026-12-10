//! Uso de la GPU con los contadores de rendimiento de Windows («GPU Engine»):
//! el motor 3D más ocupado, como el Administrador de tareas.

use std::sync::Mutex;
use windows::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_MORE_DATA, PdhAddEnglishCounterW, PdhCollectQueryData,
    PdhGetFormattedCounterArrayW, PdhOpenQueryW,
};
use windows::core::PCWSTR;

struct Query {
    query: isize,
    counter: isize,
}

static QUERY: Mutex<Option<Query>> = Mutex::new(None);

fn open() -> Option<Query> {
    let mut query = Default::default();
    // SAFETY: salida a una variable local.
    if unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut query) } != 0 {
        return None;
    }
    let path = crate::wide(r"\GPU Engine(*)\Utilization Percentage");
    let mut counter = Default::default();
    // SAFETY: consulta abierta, ruta terminada en nulo y salida local.
    if unsafe { PdhAddEnglishCounterW(query, PCWSTR(path.as_ptr()), 0, &mut counter) } != 0 {
        return None;
    }
    // El primer dato sólo sirve de referencia para el siguiente.
    // SAFETY: consulta válida.
    unsafe { PdhCollectQueryData(query) };
    Some(Query { query: query.0 as isize, counter: counter.0 as isize })
}

/// % de uso de la GPU (el del motor más ocupado). El id de registro no aplica en Windows.
pub fn accelerator_utilization(_registry_id: Option<u64>) -> Option<f32> {
    use windows::Win32::System::Performance::{PDH_HCOUNTER, PDH_HQUERY};
    let mut guard = QUERY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = open();
    }
    let q = guard.as_ref()?;
    let (query, counter) = (PDH_HQUERY(q.query as _), PDH_HCOUNTER(q.counter as _));
    // SAFETY: consulta válida (vive lo que el proceso).
    if unsafe { PdhCollectQueryData(query) } != 0 {
        return None;
    }
    let (mut size, mut count) = (0u32, 0u32);
    // SAFETY: consulta de tamaño con búfer nulo.
    let rc = unsafe { PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut size, &mut count, None) };
    if rc != PDH_MORE_DATA || size == 0 {
        return None;
    }
    // Alineado para PDH_FMT_COUNTERVALUE_ITEM_W (los nombres van detrás, en el mismo búfer).
    let mut buf = vec![0u64; (size as usize).div_ceil(8)];
    let items = buf.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
    // SAFETY: búfer de al menos `size` bytes, alineado a 8.
    if unsafe { PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut size, &mut count, Some(items)) } != 0 {
        return None;
    }
    // SAFETY: PDH ha escrito `count` elementos al principio del búfer.
    let items = unsafe { std::slice::from_raw_parts(items, count as usize) };
    // Suma por motor (cada proceso aparece aparte) y se queda con el más ocupado.
    let mut engines: std::collections::HashMap<String, f64> = Default::default();
    for item in items {
        // SAFETY: nombre terminado en nulo dentro del mismo búfer.
        let name = unsafe { item.szName.to_string() }.unwrap_or_default();
        let engine = name.split("_engtype_").nth(1).unwrap_or(&name).to_string();
        let luid = name.split("_phys_").next().and_then(|n| n.split("_luid_").nth(1)).unwrap_or_default();
        // SAFETY: con PDH_FMT_DOUBLE el valor es `doubleValue`.
        *engines.entry(format!("{luid}/{engine}")).or_default() += unsafe { item.FmtValue.Anonymous.doubleValue };
    }
    engines.values().copied().reduce(f64::max).map(|u| u.clamp(0.0, 100.0) as f32)
}
