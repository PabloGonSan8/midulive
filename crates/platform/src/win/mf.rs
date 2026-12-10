//! Utilidades comunes de Media Foundation: buscar transformaciones (MFT),
//! tipos de medio y muestras en memoria.

use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::CoTaskMemFree;
use windows::core::{GUID, Interface, Result};

/// Transformaciones de `category` que convierten `input` en `output`, las mejores primero.
pub(crate) fn find(category: GUID, input: Option<GUID>, output: Option<GUID>, flags: MFT_ENUM_FLAG) -> Vec<IMFActivate> {
    if !crate::media_foundation() {
        return Vec::new();
    }
    let major = if category == MFT_CATEGORY_AUDIO_ENCODER || category == MFT_CATEGORY_AUDIO_DECODER {
        MFMediaType_Audio
    } else {
        MFMediaType_Video
    };
    let info = |subtype| MFT_REGISTER_TYPE_INFO { guidMajorType: major, guidSubtype: subtype };
    let (input, output) = (input.map(info), output.map(info));
    let mut list: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count = 0u32;
    // SAFETY: tipos locales que viven durante la llamada; MF devuelve un array
    // de `count` activadores reservado con CoTaskMemAlloc, que se libera aquí.
    unsafe {
        if MFTEnumEx(
            category,
            flags | MFT_ENUM_FLAG_SORTANDFILTER,
            input.as_ref().map(|i| i as *const _),
            output.as_ref().map(|o| o as *const _),
            &mut list,
            &mut count,
        )
        .is_err()
            || list.is_null()
        {
            return Vec::new();
        }
        let found = std::slice::from_raw_parts_mut(list, count as usize).iter_mut().filter_map(Option::take).collect();
        CoTaskMemFree(Some(list.cast()));
        found
    }
}

/// Nombre que da el fabricante a una transformación.
pub(crate) fn friendly_name(activate: &IMFActivate) -> String {
    let mut buf = [0u16; 256];
    let mut len = 0u32;
    // SAFETY: búfer local con su capacidad.
    match unsafe { activate.GetString(&MFT_FRIENDLY_NAME_Attribute, &mut buf, Some(&mut len)) } {
        Ok(()) => String::from_utf16_lossy(&buf[..len as usize]),
        Err(_) => String::new(),
    }
}

pub(crate) fn media_type(major: GUID, subtype: GUID) -> Result<IMFMediaType> {
    // SAFETY: sin punteros.
    let ty = unsafe { MFCreateMediaType()? };
    // SAFETY: claves GUID constantes.
    unsafe {
        ty.SetGUID(&MF_MT_MAJOR_TYPE, &major)?;
        ty.SetGUID(&MF_MT_SUBTYPE, &subtype)?;
    }
    Ok(ty)
}

/// Dos `u32` empaquetados (tamaño, fotogramas por segundo, relación de aspecto).
pub(crate) fn set_pair(ty: &IMFMediaType, key: &GUID, hi: u32, lo: u32) -> Result<()> {
    // SAFETY: clave constante.
    unsafe { ty.SetUINT64(key, (u64::from(hi) << 32) | u64::from(lo)) }
}

pub(crate) fn get_pair(ty: &IMFMediaType, key: &GUID) -> Option<(u32, u32)> {
    // SAFETY: clave constante.
    let v = unsafe { ty.GetUINT64(key) }.ok()?;
    Some(((v >> 32) as u32, v as u32))
}

/// Muestra con una copia de `bytes`, en unidades de 100 ns.
pub(crate) fn sample(bytes: &[u8], time: i64, duration: i64) -> Result<IMFSample> {
    // SAFETY: el búfer recién creado tiene `bytes.len()` de capacidad; se copia
    // con él bloqueado y se fija la longitud usada.
    unsafe {
        let buffer = MFCreateMemoryBuffer(bytes.len().max(1) as u32)?;
        let mut ptr = std::ptr::null_mut();
        buffer.Lock(&mut ptr, None, None)?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        buffer.Unlock()?;
        buffer.SetCurrentLength(bytes.len() as u32)?;
        let sample = MFCreateSample()?;
        sample.AddBuffer(&buffer)?;
        sample.SetSampleTime(time)?;
        sample.SetSampleDuration(duration)?;
        Ok(sample)
    }
}

/// Muestra vacía con `size` bytes de capacidad (para las MFT que no reservan su salida).
pub(crate) fn empty_sample(size: u32) -> Result<IMFSample> {
    // SAFETY: sin punteros.
    unsafe {
        let buffer = MFCreateMemoryBuffer(size.max(1))?;
        let sample = MFCreateSample()?;
        sample.AddBuffer(&buffer)?;
        Ok(sample)
    }
}

/// Bytes de una muestra (todos sus búferes seguidos).
pub(crate) fn sample_bytes(sample: &IMFSample) -> Result<Vec<u8>> {
    // SAFETY: el búfer contiguo se lee bloqueado y sólo en su longitud actual.
    unsafe {
        let buffer = sample.ConvertToContiguousBuffer()?;
        let (mut ptr, mut len) = (std::ptr::null_mut(), 0u32);
        buffer.Lock(&mut ptr, None, Some(&mut len))?;
        let bytes = std::slice::from_raw_parts(ptr, len as usize).to_vec();
        buffer.Unlock()?;
        Ok(bytes)
    }
}

/// Una salida de una MFT síncrona. `Ok(None)` si necesita más entrada.
pub(crate) fn process_output(mft: &IMFTransform, provide: Option<u32>) -> Result<Option<IMFSample>> {
    let sample = provide.map(empty_sample).transpose()?;
    let mut buffers = [MFT_OUTPUT_DATA_BUFFER { dwStreamID: 0, pSample: std::mem::ManuallyDrop::new(sample), dwStatus: 0, pEvents: std::mem::ManuallyDrop::new(None) }];
    let mut status = 0u32;
    // SAFETY: un búfer de salida local; lo que deja la MFT en él se recoge abajo.
    let result = unsafe { mft.ProcessOutput(0, &mut buffers, &mut status) };
    // SAFETY: los campos ManuallyDrop se toman una vez para soltarlos (o devolverlos).
    let (sample, _events) = unsafe {
        (std::mem::ManuallyDrop::take(&mut buffers[0].pSample), std::mem::ManuallyDrop::take(&mut buffers[0].pEvents))
    };
    match result {
        Ok(()) => Ok(sample),
        Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => Ok(None),
        Err(e) => Err(e),
    }
}

/// ¿La MFT reserva sus muestras de salida? Si no, cuántos bytes necesita cada una.
pub(crate) fn output_size(mft: &IMFTransform) -> Result<Option<u32>> {
    // SAFETY: flujo 0, salida local.
    let info = unsafe { mft.GetOutputStreamInfo(0)? };
    let provides = info.dwFlags & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0) as u32 != 0;
    Ok((!provides).then_some(info.cbSize.max(1 << 16)))
}

pub(crate) fn activate<T: Interface>(activate: &IMFActivate) -> Result<T> {
    // SAFETY: activador válido devuelto por MFTEnumEx.
    unsafe { activate.ActivateObject::<T>() }
}
