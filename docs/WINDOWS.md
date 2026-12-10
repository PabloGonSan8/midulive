# Midulive en Windows

Estado del port a Windows (rama `windows-port`). macOS sigue compilando con el código
original; Windows usa implementaciones propias detrás de `#[cfg(windows)]`.

## Equivalencias

| macOS | Windows | Dónde |
| --- | --- | --- |
| `CVPixelBuffer` / `IOSurface` | buffer en memoria (`Arc<[u8]>` por planos) | `crates/platform/src/win/cv.rs` |
| Metal (compositor) | `wgpu` (D3D12/Vulkan), salida NV12 leída a CPU | `src/engine/compositor_win.rs` |
| ScreenCaptureKit (pantalla, ventana) | Windows.Graphics.Capture | `crates/platform/src/win/capture.rs` |
| ScreenCaptureKit (audio del sistema) | WASAPI loopback (`cpal`) | ídem |
| AVFoundation (cámara) | Media Foundation | ídem |
| AVFoundation (micro) | WASAPI (`cpal`) | ídem |
| VideoToolbox H.264/HEVC | Media Foundation (MFT por hardware: NVENC, AMF, QSV; software si no hay) | `crates/platform/src/win/encoder.rs` |
| AudioToolbox AAC | Media Foundation AAC | `crates/platform/src/win/aac.rs` |
| AVAssetReader (vídeo) | Media Foundation Source Reader | `crates/platform/src/win/media.rs` |
| WKWebView (fuente web) | WebView2 + captura de la ventana fuera de pantalla | `crates/platform/src/win/web.rs` |
| Vision (quitar fondo) | ONNX Runtime + DirectML | `crates/platform/src/win/vision.rs` |
| CoreText / CoreGraphics | `cosmic-text` + `tiny-skia` | `crates/platform/src/win/text.rs` |
| CGEventTap (botones extra del ratón) | `WH_MOUSE_LL` | `crates/platform/src/win/input.rs` |
| `~/Library/...` | `%APPDATA%\Midulive`, `%LOCALAPPDATA%\Midulive\Logs` | `config.rs`, `logging.rs` |
| `⌘` | `Ctrl` (`secondary-` en los atajos) | `src/ui/mod.rs` |

## Progreso

- [ ] Fase 1: compila y arranca la UI en Windows
- [ ] Fase 2: pantalla + micro → compositor → H.264 → RTMP y grabación MP4
- [ ] Fase 3: cámara, audio del sistema, vídeo, imágenes, texto, chat en pantalla
- [ ] Fase 4: fuente web, quitar fondo, HEVC, Enhanced Broadcasting
- [ ] Fase 5: empaquetado (`.zip`/instalador) y CI de Windows
