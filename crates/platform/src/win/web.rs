//! Página web fuera de pantalla con WebView2 (el Chromium de Windows) para la
//! fuente de navegador. Cada página vive en su propio hilo (STA con su bucle de
//! mensajes) y una ventana fuera de la pantalla; las instantáneas son PNG con
//! transparencia (`Page.captureScreenshot` de DevTools).

use crossbeam_channel::{Receiver, Sender, unbounded};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use webview2_com::Microsoft::Web::WebView2::Win32::*;
use webview2_com::{
    CallDevToolsProtocolMethodCompletedHandler, CoreWebView2EnvironmentOptions, CreateCoreWebView2ControllerCompletedHandler,
    CreateCoreWebView2EnvironmentCompletedHandler, ProcessFailedEventHandler,
};
use windows::Win32::Foundation::{HWND, LPARAM, RECT, WPARAM};
use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{HSTRING, Interface, PCWSTR, w};

const WAKE: u32 = WM_APP + 1;

enum Command {
    Load(String),
    Snapshot,
    Awake(bool),
    Close,
}

/// Lo que entrega cada instantánea: el JSON de `Page.captureScreenshot`
/// (`{"data": "<PNG en base64>"}`) o `None` si falló.
pub type OnSnapshot = Box<dyn Fn(Option<String>) + Send>;

pub struct WebPage {
    commands: Sender<Command>,
    thread: u32,
    terminated: Arc<AtomicBool>,
}

impl WebPage {
    /// Abre una página de `size` píxeles. `script` se ejecuta al crear cada documento.
    pub fn open(size: (u32, u32), script: Option<String>, data_dir: &str, on_snapshot: OnSnapshot) -> Result<Self, String> {
        let (commands, rx) = unbounded();
        let (ready_tx, ready_rx) = crossbeam_channel::bounded(1);
        let terminated = Arc::new(AtomicBool::new(false));
        let (flag, data_dir) = (terminated.clone(), data_dir.to_string());
        std::thread::Builder::new()
            .name("midulive-webview".into())
            .spawn(move || {
                // SAFETY: inicializa COM en este hilo, que es el de la página.
                let _ = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
                // SAFETY: consulta del hilo actual.
                let thread = unsafe { GetCurrentThreadId() };
                match Page::create(size, script.as_deref(), &data_dir, flag) {
                    Ok(page) => {
                        let _ = ready_tx.send(Ok(thread));
                        page.run(&rx, on_snapshot);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let thread = ready_rx.recv().map_err(|e| e.to_string())??;
        Ok(Self { commands, thread, terminated })
    }

    fn send(&self, command: Command) {
        if self.commands.send(command).is_ok() {
            // SAFETY: despierta el bucle de mensajes del hilo de la página.
            let _ = unsafe { PostThreadMessageW(self.thread, WAKE, WPARAM(0), LPARAM(0)) };
        }
    }

    pub fn load(&self, url: &str) {
        self.send(Command::Load(url.to_string()));
    }

    /// Pide una instantánea: llega por `on_snapshot`.
    pub fn snapshot(&self) {
        self.send(Command::Snapshot);
    }

    /// Dormida, la página deja de dibujar (y de gastar).
    pub fn set_awake(&self, awake: bool) {
        self.send(Command::Awake(awake));
    }

    /// El proceso de la página murió.
    pub fn terminated_flag(&self) -> Arc<AtomicBool> {
        self.terminated.clone()
    }
}

impl Drop for WebPage {
    fn drop(&mut self) {
        self.send(Command::Close);
    }
}

struct Page {
    window: HWND,
    controller: ICoreWebView2Controller,
    webview: ICoreWebView2,
}

fn error(e: impl std::fmt::Display) -> String {
    format!("WebView2: {e}")
}

impl Page {
    fn create(size: (u32, u32), script: Option<&str>, data_dir: &str, terminated: Arc<AtomicBool>) -> Result<Self, String> {
        let (w, h) = (size.0 as i32, size.1 as i32);
        // SAFETY: ventana emergente propia, fuera de la pantalla y sin activarse.
        let window = unsafe {
            CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                w!("STATIC"),
                w!("Midulive browser source"),
                WS_POPUP,
                -32000,
                -32000,
                w,
                h,
                None,
                None,
                None,
                None,
            )
        }
        .map_err(error)?;
        // SAFETY: la ventana es nuestra; se muestra sin activarla para que Chromium dibuje.
        unsafe {
            let _ = ShowWindow(window, SW_SHOWNOACTIVATE);
        }
        let options = CoreWebView2EnvironmentOptions::default();
        // SAFETY: argumentos de Chromium: que no deje de dibujar una ventana que no se ve.
        unsafe {
            options.set_additional_browser_arguments(
                "--disable-features=CalculateNativeWinOcclusion --disable-background-timer-throttling \
                 --disable-renderer-backgrounding --disable-backgrounding-occluded-windows \
                 --autoplay-policy=no-user-gesture-required"
                    .to_string(),
            );
        }
        let options: ICoreWebView2EnvironmentOptions = options.into();
        let data_dir = HSTRING::from(data_dir);
        let (tx, rx) = std::sync::mpsc::channel();
        CreateCoreWebView2EnvironmentCompletedHandler::wait_for_async_operation(
            Box::new(move |handler| {
                // SAFETY: carpeta de datos y opciones válidas durante la llamada.
                unsafe { CreateCoreWebView2EnvironmentWithOptions(PCWSTR::null(), &data_dir, &options, &handler) }
                    .map_err(webview2_com::Error::WindowsError)
            }),
            Box::new(move |result, environment| {
                result?;
                let _ = tx.send(environment);
                Ok(())
            }),
        )
        .map_err(|e| error(format!("{e:?} (¿falta el runtime de WebView2?)")))?;
        let environment = rx.recv().ok().flatten().ok_or_else(|| error("sin entorno"))?;
        let (tx, rx) = std::sync::mpsc::channel();
        CreateCoreWebView2ControllerCompletedHandler::wait_for_async_operation(
            Box::new(move |handler| {
                // SAFETY: entorno y ventana válidos.
                unsafe { environment.CreateCoreWebView2Controller(window, &handler) }.map_err(webview2_com::Error::WindowsError)
            }),
            Box::new(move |result, controller| {
                result?;
                let _ = tx.send(controller);
                Ok(())
            }),
        )
        .map_err(|e| error(format!("{e:?}")))?;
        let controller = rx.recv().ok().flatten().ok_or_else(|| error("sin controlador"))?;
        // SAFETY: llamadas COM sobre objetos recién creados en este hilo.
        let webview = unsafe {
            controller.SetBounds(RECT { left: 0, top: 0, right: w, bottom: h }).map_err(error)?;
            controller.SetIsVisible(true).map_err(error)?;
            if let Ok(c2) = controller.cast::<ICoreWebView2Controller2>() {
                let _ = c2.SetDefaultBackgroundColor(COREWEBVIEW2_COLOR { A: 0, R: 0, G: 0, B: 0 });
            }
            if let Ok(c3) = controller.cast::<ICoreWebView2Controller3>() {
                let _ = c3.SetShouldDetectMonitorScaleChanges(false);
                let _ = c3.SetRasterizationScale(1.0);
            }
            let webview = controller.CoreWebView2().map_err(error)?;
            if let Ok(settings) = webview.Settings() {
                let _ = settings.SetAreDefaultContextMenusEnabled(false);
                let _ = settings.SetIsStatusBarEnabled(false);
                let _ = settings.SetAreDevToolsEnabled(false);
            }
            let mut token = Default::default();
            let failed = ProcessFailedEventHandler::create(Box::new(move |_, _| {
                terminated.store(true, Ordering::Release);
                Ok(())
            }));
            let _ = webview.add_ProcessFailed(&failed, &mut token);
            if let Some(script) = script {
                let _ = webview.AddScriptToExecuteOnDocumentCreated(&HSTRING::from(script), None);
            }
            webview
        };
        let page = Self { window, controller, webview };
        // Página del tamaño exacto en píxeles CSS y fondo transparente en las capturas.
        page.devtools(
            "Emulation.setDeviceMetricsOverride",
            &format!("{{\"width\":{w},\"height\":{h},\"deviceScaleFactor\":1,\"mobile\":false}}"),
            None,
        );
        page.devtools("Emulation.setDefaultBackgroundColorOverride", r#"{"color":{"r":0,"g":0,"b":0,"a":0}}"#, None);
        Ok(page)
    }

    fn devtools(&self, method: &str, params: &str, done: Option<Box<dyn FnOnce(Option<String>)>>) {
        let handler = CallDevToolsProtocolMethodCompletedHandler::create(Box::new(move |result, json| {
            if let Some(done) = done {
                done(result.ok().map(|()| json));
            }
            Ok(())
        }));
        // SAFETY: cadenas válidas durante la llamada; el manejador lo retiene WebView2.
        let called = unsafe { self.webview.CallDevToolsProtocolMethod(&HSTRING::from(method), &HSTRING::from(params), &handler) };
        if let Err(e) = called {
            log::debug!("WebView2: {method} falló: {e}");
        }
    }

    fn run(self, commands: &Receiver<Command>, on_snapshot: OnSnapshot) {
        let on_snapshot: Arc<OnSnapshot> = Arc::new(on_snapshot);
        let mut message = MSG::default();
        // SAFETY: bucle de mensajes del hilo dueño de la ventana y de WebView2.
        while unsafe { GetMessageW(&mut message, None, 0, 0) }.as_bool() {
            if message.message == WAKE {
                while let Ok(command) = commands.try_recv() {
                    match command {
                        Command::Load(url) => {
                            // SAFETY: URL válida durante la llamada.
                            if let Err(e) = unsafe { self.webview.Navigate(&HSTRING::from(url)) } {
                                log::warn!("WebView2: no se pudo abrir la página: {e}");
                            }
                        }
                        Command::Snapshot => {
                            let callback = on_snapshot.clone();
                            self.devtools(
                                "Page.captureScreenshot",
                                r#"{"format":"png","optimizeForSpeed":true}"#,
                                Some(Box::new(move |json| callback(json))),
                            );
                        }
                        Command::Awake(awake) => {
                            // SAFETY: controlador de este hilo.
                            let _ = unsafe { self.controller.SetIsVisible(awake) };
                        }
                        Command::Close => {
                            // SAFETY: cierre de los objetos de este hilo.
                            unsafe {
                                let _ = self.controller.Close();
                                let _ = DestroyWindow(self.window);
                                PostQuitMessage(0);
                            }
                        }
                    }
                }
                continue;
            }
            // SAFETY: mensaje recién recibido.
            unsafe {
                let _ = TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "necesita el runtime de WebView2"]
    fn captures_a_transparent_page() {
        let dir = std::env::temp_dir().join("midulive-webview-test");
        let (tx, rx) = crossbeam_channel::unbounded();
        let page = WebPage::open((320, 200), None, dir.to_str().unwrap(), Box::new(move |json| {
            let _ = tx.send(json);
        }))
        .unwrap();
        page.load("data:text/html,<body style='background:transparent'><h1 style='color:red'>Hola</h1></body>");
        let mut png = None;
        for _ in 0..50 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            page.snapshot();
            if let Ok(Some(json)) = rx.recv_timeout(std::time::Duration::from_secs(2))
                && json.contains("\"data\"")
            {
                png = Some(json);
                break;
            }
        }
        assert!(png.is_some(), "sin instantánea");
    }
}
