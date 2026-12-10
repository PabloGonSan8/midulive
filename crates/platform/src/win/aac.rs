//! Codificador AAC-LC con el MFT de audio de Media Foundation. Misma API que
//! el de AudioToolbox: un bloque de `frames_per_packet` frames float
//! intercalados por llamada, como mucho un paquete AAC crudo de vuelta.
//!
//! El MFT de Windows sólo acepta PCM de 16 bits a la frecuencia de salida y
//! bitrates de 96, 128, 160 o 192 kbps: si la salida va a otra frecuencia
//! (Instagram, 44,1 kHz), aquí se remuestrea antes.

use super::mf;
use std::collections::VecDeque;
use windows::Win32::Media::MediaFoundation::*;

const PARAM_ERR: i32 = -50;

pub struct AacEncoder {
    mft: IMFTransform,
    channels: usize,
    frames_per_packet: usize,
    out_rate: u32,
    output_size: Option<u32>,
    resampler: Option<Resampler>,
    /// PCM a la frecuencia de salida pendiente de completar un bloque.
    pcm: Vec<f32>,
    packets: VecDeque<Vec<u8>>,
    current: Vec<u8>,
    time: i64,
}

// SAFETY: el MFT de AAC es de modelo libre (MTA) y sólo lo usa quien tiene el codificador (`&mut self`).
unsafe impl Send for AacEncoder {}

fn code(e: windows::core::Error) -> i32 {
    e.code().0
}

impl AacEncoder {
    pub fn new(
        sample_rate: u32,
        output_rate: u32,
        channels: u32,
        frames_per_packet: u32,
        bitrate_bps: u32,
    ) -> Result<Self, i32> {
        if !(8_000..=384_000).contains(&sample_rate)
            || ![44_100, 48_000].contains(&output_rate)
            || !(1..=2).contains(&channels)
            || frames_per_packet != 1024
        {
            return Err(PARAM_ERR);
        }
        let activate = mf::find(MFT_CATEGORY_AUDIO_ENCODER, Some(MFAudioFormat_PCM), Some(MFAudioFormat_AAC), MFT_ENUM_FLAG_SYNCMFT)
            .into_iter()
            .next()
            .ok_or(PARAM_ERR)?;
        let mft: IMFTransform = mf::activate(&activate).map_err(code)?;
        // Los únicos bitrates que admite (bytes por segundo).
        let bytes_per_sec = [12_000u32, 16_000, 20_000, 24_000]
            .into_iter()
            .min_by_key(|b| (b * 8).abs_diff(bitrate_bps))
            .unwrap_or(16_000);
        let block_align = channels * 2;
        let input = mf::media_type(MFMediaType_Audio, MFAudioFormat_PCM).map_err(code)?;
        let output = mf::media_type(MFMediaType_Audio, MFAudioFormat_AAC).map_err(code)?;
        // SAFETY: tipos recién creados y claves constantes; el MFT exige la entrada antes que la salida.
        unsafe {
            input.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16).map_err(code)?;
            input.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, output_rate).map_err(code)?;
            input.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels).map_err(code)?;
            input.SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, block_align).map_err(code)?;
            input.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, output_rate * block_align).map_err(code)?;
            mft.SetInputType(0, &input, 0).map_err(code)?;
            output.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16).map_err(code)?;
            output.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, output_rate).map_err(code)?;
            output.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels).map_err(code)?;
            output.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, bytes_per_sec).map_err(code)?;
            // Paquetes AAC crudos (sin ADTS), como los de AudioToolbox.
            output.SetUINT32(&MF_MT_AAC_PAYLOAD_TYPE, 0).map_err(code)?;
            mft.SetOutputType(0, &output, 0).map_err(code)?;
            mft.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0).map_err(code)?;
            mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0).map_err(code)?;
        }
        if bytes_per_sec * 8 != bitrate_bps {
            log::info!("AAC: {} kbps (el codificador de Windows no admite {} kbps)", bytes_per_sec * 8 / 1000, bitrate_bps / 1000);
        }
        let output_size = mf::output_size(&mft).map_err(code)?;
        Ok(Self {
            mft,
            channels: channels as usize,
            frames_per_packet: frames_per_packet as usize,
            out_rate: output_rate,
            output_size,
            resampler: (sample_rate != output_rate).then(|| Resampler::new(sample_rate, output_rate, channels as usize)),
            pcm: Vec::new(),
            packets: VecDeque::new(),
            current: Vec::new(),
            time: 0,
        })
    }

    /// Muestras de cebado del codificador (retardo estándar de AAC-LC).
    pub fn leading_frames(&self) -> u32 {
        1024
    }

    pub fn encode(&mut self, pcm: &[f32]) -> Result<Option<&[u8]>, i32> {
        if pcm.len() != self.frames_per_packet * self.channels {
            return Err(PARAM_ERR);
        }
        match &mut self.resampler {
            Some(r) => r.process(pcm, &mut self.pcm),
            None => self.pcm.extend_from_slice(pcm),
        }
        let block = self.frames_per_packet * self.channels;
        while self.pcm.len() >= block {
            let bytes: Vec<u8> = self.pcm.drain(..block).flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
            let duration = self.frames_per_packet as i64 * 10_000_000 / i64::from(self.out_rate);
            let sample = mf::sample(&bytes, self.time, duration).map_err(code)?;
            self.time += duration;
            // SAFETY: muestra válida; el MFT copia o retiene lo que necesite.
            unsafe { self.mft.ProcessInput(0, &sample, 0) }.map_err(code)?;
            while let Some(out) = mf::process_output(&self.mft, self.output_size).map_err(code)? {
                self.packets.push_back(mf::sample_bytes(&out).map_err(code)?);
            }
        }
        // Un paquete por bloque de entrada; con remuestreo algunos bloques no
        // completan uno y otros sobran: se entregan en orden.
        match self.packets.pop_front() {
            Some(packet) => {
                self.current = packet;
                Ok((!self.current.is_empty()).then_some(self.current.as_slice()))
            }
            None => Ok(None),
        }
    }

    pub fn reset(&mut self) {
        // SAFETY: mensajes sin datos.
        unsafe {
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
        }
        self.pcm.clear();
        self.packets.clear();
        if let Some(r) = &mut self.resampler {
            r.reset();
        }
    }
}

/// Remuestreo con Lanczos (a = 8), por flujos: conserva lo que necesita del bloque anterior.
pub struct Resampler {
    ratio: f64,
    channels: usize,
    /// Frames de entrada aún necesarios (intercalados).
    history: Vec<f32>,
    /// Posición del siguiente frame de salida, en frames de `history`.
    position: f64,
}

const TAPS: usize = 8;

impl Resampler {
    pub fn new(from: u32, to: u32, channels: usize) -> Self {
        let mut r = Self { ratio: f64::from(from) / f64::from(to), channels, history: Vec::new(), position: 0.0 };
        r.reset();
        r
    }

    pub fn reset(&mut self) {
        // Silencio delante para que la ventana tenga pasado desde el primer frame.
        self.history = vec![0.0; TAPS * self.channels];
        self.position = TAPS as f64;
    }

    fn kernel(x: f64, cutoff: f64) -> f64 {
        let x = x * cutoff;
        if x.abs() < 1e-9 {
            return cutoff;
        }
        if x.abs() >= TAPS as f64 {
            return 0.0;
        }
        let px = std::f64::consts::PI * x;
        cutoff * (px.sin() / px) * ((px / TAPS as f64).sin() / (px / TAPS as f64))
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let ch = self.channels;
        self.history.extend_from_slice(input);
        let frames = self.history.len() / ch;
        // Al reducir la frecuencia, el filtro corta por debajo del nuevo Nyquist.
        let cutoff = (1.0 / self.ratio).min(1.0);
        let reach = (TAPS as f64 / cutoff).ceil() as isize;
        while self.position + (reach as f64) < frames as f64 {
            let center = self.position.floor() as isize;
            let frac = self.position - center as f64;
            for c in 0..ch {
                let mut acc = 0.0;
                for k in -reach + 1..=reach {
                    let i = center + k;
                    if i < 0 {
                        continue;
                    }
                    acc += f64::from(self.history[i as usize * ch + c]) * Self::kernel(k as f64 - frac, cutoff);
                }
                out.push(acc as f32);
            }
            self.position += self.ratio;
        }
        // Se descarta lo que ya no alcanza ninguna ventana futura.
        let keep_from = (self.position.floor() as isize - reach).max(0) as usize;
        self.history.drain(..keep_from * ch);
        self.position -= keep_from as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_keeps_rate_and_tone() {
        let mut r = Resampler::new(48_000, 44_100, 1);
        let tone: Vec<f32> = (0..48_000).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / 48_000.0).sin()).collect();
        let mut out = Vec::new();
        for block in tone.chunks(1024) {
            r.process(block, &mut out);
        }
        assert!((out.len() as i64 - 44_100).abs() < 64, "{}", out.len());
        // Amplitud conservada lejos del arranque.
        let peak = out[4000..40_000].iter().fold(0f32, |m, s| m.max(s.abs()));
        assert!((0.95..1.05).contains(&peak), "{peak}");
    }

    #[test]
    fn encodes_aac_packets() {
        let mut enc = AacEncoder::new(48_000, 48_000, 2, 1024, 160_000).expect("MFT de AAC");
        let block: Vec<f32> = (0..2048).map(|i| ((i / 2) as f32 * 0.05).sin() * 0.3).collect();
        let packets = (0..20).filter_map(|_| enc.encode(&block).unwrap().map(<[u8]>::len)).count();
        assert!(packets >= 18, "{packets}");
        let mut ig = AacEncoder::new(48_000, 44_100, 2, 1024, 128_000).unwrap();
        let packets = (0..20).filter_map(|_| ig.encode(&block).unwrap().map(<[u8]>::len)).count();
        assert!(packets >= 16, "{packets}");
    }
}
