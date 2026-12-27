use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::{
    webview::{PermissionKind, PermissionResponse, WebviewWindowBuilder},
    AppHandle, Emitter, Manager, RunEvent, WebviewUrl,
};

const BACKEND_STATE_EVENT: &str = "handsign://backend-state";
const MAX_LOG_LINES: usize = 40;
const HEALTH_WAIT_TIMEOUT: Duration = Duration::from_secs(25);
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct BackendStatusSnapshot {
    pub phase: String,
    pub url: Option<String>,
    pub ws_url: Option<String>,
    pub port: Option<u16>,
    pub message: String,
    pub detail: Option<String>,
    pub mode: String,
    pub pid: Option<u32>,
    pub startup_ms: Option<u64>,
}

impl BackendStatusSnapshot {
    fn starting(mode: &str, message: &str) -> Self {
        Self {
            phase: "starting".into(),
            url: None,
            ws_url: None,
            port: None,
            message: message.into(),
            detail: None,
            mode: mode.into(),
            pid: None,
            startup_ms: None,
        }
    }
}

#[cfg(windows)]
struct WinJob {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for WinJob {}
#[cfg(windows)]
unsafe impl Sync for WinJob {}

#[cfg(windows)]
impl WinJob {
    fn create_kill_on_close() -> Option<Self> {
        use std::ptr::null;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        unsafe {
            let handle = CreateJobObjectW(null(), null());
            if handle.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(handle);
                return None;
            }
            Some(Self { handle })
        }
    }

    fn assign(&self, child: &Child) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;

        let proc_handle = child.as_raw_handle() as HANDLE;
        unsafe {
            let _ = AssignProcessToJobObject(self.handle, proc_handle);
        }
    }

    fn terminate(&self) {
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        unsafe {
            if !self.handle.is_null() {
                let _ = TerminateJobObject(self.handle, 1);
            }
        }
    }
}

#[cfg(windows)]
impl Drop for WinJob {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        unsafe {
            if !self.handle.is_null() {
                CloseHandle(self.handle);
            }
        }
    }
}

struct BackendInner {
    generation: u64,
    child: Option<Child>,
    #[cfg(windows)]
    job: Option<WinJob>,
    intentional_stop: bool,
    snapshot: BackendStatusSnapshot,
    logs: VecDeque<String>,
}

#[derive(Clone)]
pub struct BackendManager {
    inner: Arc<Mutex<BackendInner>>,
}

impl BackendManager {
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(BackendInner {
                generation: 0,
                child: None,
                #[cfg(windows)]
                job: None,
                intentional_stop: false,
                snapshot: BackendStatusSnapshot::starting(
                    "pending",
                    "Initializing HandSign recognition backend...",
                ),
                logs: VecDeque::with_capacity(MAX_LOG_LINES),
            })),
        }
    }

    fn snapshot(&self) -> BackendStatusSnapshot {
        let guard = self.inner.lock().expect("backend state poisoned");
        guard.snapshot.clone()
    }

    fn append_log(&self, gen_id: u64, line: String) {
        let mut guard = self.inner.lock().expect("backend state poisoned");
        if guard.generation != gen_id {
            return;
        }
        if guard.logs.len() >= MAX_LOG_LINES {
            guard.logs.pop_front();
        }
        guard.logs.push_back(line);
    }

    fn recent_log_tail(&self) -> String {
        let guard = self.inner.lock().expect("backend state poisoned");
        let tail: Vec<&str> = guard.logs.iter().rev().take(6).map(String::as_str).collect();
        tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
    }

    fn emit_snapshot(&self, app: &AppHandle) {
        let snap = self.snapshot();
        if snap.phase == "ready" {
            if let Some(url) = snap.url.as_deref() {
                inject_window_backend_url(app, url);
            }
        }
        let _ = app.emit(BACKEND_STATE_EVENT, &snap);
    }

    fn stop_existing_locked(guard: &mut BackendInner) {
        guard.intentional_stop = true;
        #[cfg(windows)]
        if let Some(job) = guard.job.take() {
            job.terminate();
        }
        if let Some(mut child) = guard.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    pub fn shutdown(&self) {
        let mut guard = self.inner.lock().expect("backend state poisoned");
        guard.generation += 1;
        Self::stop_existing_locked(&mut guard);
        guard.snapshot = BackendStatusSnapshot {
            phase: "stopped".into(),
            url: None,
            ws_url: None,
            port: None,
            message: "HandSign backend stopped.".into(),
            detail: None,
            mode: guard.snapshot.mode.clone(),
            pid: None,
            startup_ms: None,
        };
    }

    pub fn ensure_started(&self, app: &AppHandle, force_restart: bool) -> BackendStatusSnapshot {
        let gen_id: u64;
        {
            let mut guard = self.inner.lock().expect("backend state poisoned");
            if !force_restart {
                if let Some(child) = guard.child.as_mut() {
                    if let Ok(None) = child.try_wait() {
                        return guard.snapshot.clone();
                    }
                }
                if guard.snapshot.phase == "starting" && guard.generation > 0 {
                    return guard.snapshot.clone();
                }
            }
            Self::stop_existing_locked(&mut guard);
            guard.generation += 1;
            gen_id = guard.generation;
            guard.intentional_stop = false;
            guard.logs.clear();
            guard.snapshot = BackendStatusSnapshot::starting(
                "resolving",
                "Starting local HandSign recognition backend...",
            );
        }
        self.emit_snapshot(app);

        let manager = self.clone();
        let app_handle = app.clone();
        std::thread::spawn(move || {
            manager.launch_and_supervise(app_handle, gen_id);
        });

        self.snapshot()
    }

    fn launch_and_supervise(&self, app: AppHandle, gen_id: u64) {
        let started_at = Instant::now();
        let launch = match resolve_backend_launch(&app) {
            Ok(spec) => spec,
            Err(err_msg) => {
                let mut guard = self.inner.lock().expect("backend state poisoned");
                if guard.generation == gen_id {
                    guard.snapshot = BackendStatusSnapshot {
                        phase: "failed".into(),
                        url: None,
                        ws_url: None,
                        port: None,
                        message: "Bundled HandSign backend could not be found.".into(),
                        detail: Some(err_msg),
                        mode: "unavailable".into(),
                        pid: None,
                        startup_ms: None,
                    };
                }
                drop(guard);
                self.emit_snapshot(&app);
                return;
            }
        };

        {
            let mut guard = self.inner.lock().expect("backend state poisoned");
            if guard.generation != gen_id {
                return;
            }
            guard.snapshot.mode = launch.mode_label.clone();
            guard.snapshot.message = format!(
                "Starting HandSign Python engine ({})...",
                launch.mode_label
            );
        }
        self.emit_snapshot(&app);

        let mut cmd = Command::new(&launch.program);
        cmd.args(&launch.args)
            .current_dir(&launch.working_dir)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONUTF8", "1")
            .env("MPLBACKEND", "Agg")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                let mut guard = self.inner.lock().expect("backend state poisoned");
                if guard.generation == gen_id {
                    guard.snapshot = BackendStatusSnapshot {
                        phase: "failed".into(),
                        url: None,
                        ws_url: None,
                        port: None,
                        message: "Failed to launch HandSign Python backend process.".into(),
                        detail: Some(format!("{}: {}", launch.program.display(), err)),
                        mode: launch.mode_label,
                        pid: None,
                        startup_ms: None,
                    };
                }
                drop(guard);
                self.emit_snapshot(&app);
                return;
            }
        };

        let pid = child.id();
        #[cfg(windows)]
        let job_obj = WinJob::create_kill_on_close();
        #[cfg(windows)]
        if let Some(ref job) = job_obj {
            job.assign(&child);
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        {
            let mut guard = self.inner.lock().expect("backend state poisoned");
            if guard.generation != gen_id {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
            guard.child = Some(child);
            #[cfg(windows)]
            {
                guard.job = job_obj;
            }
            guard.snapshot.pid = Some(pid);
        }

        if let Some(err_stream) = stderr {
            let mgr_err = self.clone();
            std::thread::spawn(move || {
                let reader = BufReader::new(err_stream);
                for line in reader.lines().map_while(Result::ok) {
                    mgr_err.append_log(gen_id, line);
                }
            });
        }

        let mut ready_info: Option<ReadyPayload> = None;
        if let Some(out_stream) = stdout {
            let mut reader = BufReader::new(out_stream);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        self.append_log(gen_id, trimmed.to_string());
                        if let Some(json_str) = trimmed.strip_prefix("HANDSIGN_SERVER_READY ") {
                            if let Ok(parsed) = serde_json::from_str::<ReadyPayload>(json_str) {
                                ready_info = Some(parsed);
                                break;
                            }
                        }
                    }
                }
            }

            let mgr_out = self.clone();
            std::thread::spawn(move || {
                let mut rest = String::new();
                loop {
                    rest.clear();
                    match reader.read_line(&mut rest) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let trimmed = rest.trim();
                            if !trimmed.is_empty() {
                                mgr_out.append_log(gen_id, trimmed.to_string());
                            }
                        }
                    }
                }
            });
        }

        if let Some(info) = ready_info {
            {
                let mut guard = self.inner.lock().expect("backend state poisoned");
                if guard.generation != gen_id {
                    return;
                }
                guard.snapshot = BackendStatusSnapshot {
                    phase: "connecting".into(),
                    url: Some(info.url.clone()),
                    ws_url: Some(info.ws_url.clone()),
                    port: Some(info.port),
                    message: format!("Waiting for backend health on 127.0.0.1:{}...", info.port),
                    detail: None,
                    mode: launch.mode_label.clone(),
                    pid: Some(pid),
                    startup_ms: None,
                };
            }
            self.emit_snapshot(&app);

            if wait_for_health_endpoint(info.port, HEALTH_WAIT_TIMEOUT, || {
                let guard = self.inner.lock().expect("backend state poisoned");
                guard.generation != gen_id || guard.intentional_stop
            }) {
                let elapsed_ms = started_at.elapsed().as_millis() as u64;
                {
                    let mut guard = self.inner.lock().expect("backend state poisoned");
                    if guard.generation != gen_id {
                        return;
                    }
                    guard.snapshot = BackendStatusSnapshot {
                        phase: "ready".into(),
                        url: Some(info.url),
                        ws_url: Some(info.ws_url),
                        port: Some(info.port),
                        message: format!("Connected on 127.0.0.1:{}", info.port),
                        detail: None,
                        mode: launch.mode_label.clone(),
                        pid: Some(pid),
                        startup_ms: Some(elapsed_ms),
                    };
                }
                self.emit_snapshot(&app);
            } else {
                let tail = self.recent_log_tail();
                let mut guard = self.inner.lock().expect("backend state poisoned");
                if guard.generation == gen_id && !guard.intentional_stop {
                    Self::stop_existing_locked(&mut guard);
                    guard.intentional_stop = false;
                    guard.snapshot = BackendStatusSnapshot {
                        phase: "failed".into(),
                        url: None,
                        ws_url: None,
                        port: None,
                        message: "HandSign backend health check timed out.".into(),
                        detail: (!tail.is_empty()).then_some(tail),
                        mode: launch.mode_label.clone(),
                        pid: None,
                        startup_ms: None,
                    };
                    drop(guard);
                    self.emit_snapshot(&app);
                    return;
                }
            }
        } else {
            let exit_desc = self.wait_child_exit_summary(gen_id);
            let tail = self.recent_log_tail();
            let mut guard = self.inner.lock().expect("backend state poisoned");
            if guard.generation == gen_id && !guard.intentional_stop {
                guard.snapshot = BackendStatusSnapshot {
                    phase: "failed".into(),
                    url: None,
                    ws_url: None,
                    port: None,
                    message: "HandSign backend exited before signaling readiness.".into(),
                    detail: combine_details(exit_desc, tail),
                    mode: launch.mode_label,
                    pid: None,
                    startup_ms: None,
                };
                drop(guard);
                self.emit_snapshot(&app);
            }
            return;
        }

        loop {
            std::thread::sleep(Duration::from_millis(500));
            let exited_status = {
                let mut guard = self.inner.lock().expect("backend state poisoned");
                if guard.generation != gen_id || guard.intentional_stop {
                    return;
                }
                match guard.child.as_mut() {
                    None => return,
                    Some(child) => match child.try_wait() {
                        Ok(Some(status)) => {
                            guard.child = None;
                            Some(status.to_string())
                        }
                        Ok(None) => None,
                        Err(err) => {
                            guard.child = None;
                            Some(err.to_string())
                        }
                    },
                }
            };
            if let Some(status_str) = exited_status {
                let tail = self.recent_log_tail();
                let mut guard = self.inner.lock().expect("backend state poisoned");
                if guard.generation == gen_id && !guard.intentional_stop {
                    guard.snapshot = BackendStatusSnapshot {
                        phase: "failed".into(),
                        url: None,
                        ws_url: None,
                        port: None,
                        message: "HandSign backend terminated unexpectedly.".into(),
                        detail: combine_details(Some(format!("exit {status_str}")), tail),
                        mode: launch.mode_label,
                        pid: None,
                        startup_ms: None,
                    };
                    drop(guard);
                    self.emit_snapshot(&app);
                }
                return;
            }
        }
    }

    fn wait_child_exit_summary(&self, gen_id: u64) -> Option<String> {
        let mut child_opt = {
            let mut guard = self.inner.lock().expect("backend state poisoned");
            if guard.generation != gen_id {
                return None;
            }
            guard.child.take()
        };
        child_opt.as_mut().map(|child| match child.wait() {
            Ok(status) => format!("exit {status}"),
            Err(err) => format!("wait error: {err}"),
        })
    }
}

#[derive(serde::Deserialize)]
struct ReadyPayload {
    url: String,
    ws_url: String,
    port: u16,
}

struct LaunchSpec {
    program: PathBuf,
    args: Vec<String>,
    working_dir: PathBuf,
    mode_label: String,
}

fn backend_binary_name() -> &'static str {
    if cfg!(windows) {
        "handsign-backend.exe"
    } else {
        "handsign-backend"
    }
}

fn find_sidecar_binary(base: &Path) -> Option<PathBuf> {
    let exe_name = backend_binary_name();
    let candidates = [
        base.join("backend").join(exe_name),
        base.join("resources").join("backend").join(exe_name),
        base.join(exe_name),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn find_repo_root() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_dir.ancestors() {
        if ancestor.join("api").join("server.py").is_file() && ancestor.join("main.py").is_file() {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

fn resolve_backend_launch(app: &AppHandle) -> Result<LaunchSpec, String> {
    if cfg!(debug_assertions) {
        if let Ok(explicit) = std::env::var("HANDSIGN_BACKEND_EXE") {
            let candidate = PathBuf::from(explicit.trim());
            if candidate.is_file() {
                let wd = candidate.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
                return Ok(LaunchSpec {
                    program: candidate,
                    args: vec!["--host".into(), "127.0.0.1".into(), "--port".into(), "0".into()],
                    working_dir: wd,
                    mode_label: "Packaged Sidecar".into(),
                });
            }
        }
        if let Some(repo_root) = find_repo_root() {
            let venv_py = if cfg!(windows) {
                repo_root.join(".venv").join("Scripts").join("python.exe")
            } else {
                repo_root.join(".venv").join("bin").join("python")
            };
            if venv_py.is_file() {
                return Ok(LaunchSpec {
                    program: venv_py,
                    args: vec![
                        "-B".into(),
                        "-u".into(),
                        "-m".into(),
                        "api".into(),
                        "--host".into(),
                        "127.0.0.1".into(),
                        "--port".into(),
                        "0".into(),
                    ],
                    working_dir: repo_root,
                    mode_label: "Dev Python Backend".into(),
                });
            }
            let dev_sidecar = repo_root.join("build").join("sidecar").join("handsign-backend");
            if let Some(exe) = find_sidecar_binary(&dev_sidecar) {
                let wd = exe.parent().unwrap_or(repo_root.as_path()).to_path_buf();
                return Ok(LaunchSpec {
                    program: exe,
                    args: vec!["--host".into(), "127.0.0.1".into(), "--port".into(), "0".into()],
                    working_dir: wd,
                    mode_label: "Bundled Sidecar".into(),
                });
            }
        }
    }

    if let Ok(resource_dir) = app.path().resource_dir() {
        if let Some(exe) = find_sidecar_binary(&resource_dir) {
            let wd = exe.parent().unwrap_or(resource_dir.as_path()).to_path_buf();
            return Ok(LaunchSpec {
                program: exe,
                args: vec!["--host".into(), "127.0.0.1".into(), "--port".into(), "0".into()],
                working_dir: wd,
                mode_label: "Bundled Sidecar".into(),
            });
        }
    }

    if let Ok(current_exe) = std::env::current_exe() {
        if let Some(exe_dir) = current_exe.parent() {
            if let Some(exe) = find_sidecar_binary(exe_dir) {
                let wd = exe.parent().unwrap_or(exe_dir).to_path_buf();
                return Ok(LaunchSpec {
                    program: exe,
                    args: vec!["--host".into(), "127.0.0.1".into(), "--port".into(), "0".into()],
                    working_dir: wd,
                    mode_label: "Bundled Sidecar".into(),
                });
            }
        }
    }

    Err(format!(
        "Checked resource directory and executable directory for {}.",
        backend_binary_name()
    ))
}

fn wait_for_health_endpoint(
    port: u16,
    timeout: Duration,
    should_abort: impl Fn() -> bool,
) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if should_abort() {
            return false;
        }
        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(600)) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
            let req = format!(
                "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            if stream.write_all(req.as_bytes()).is_ok() {
                let mut response = String::new();
                if stream.read_to_string(&mut response).is_ok() {
                    let first_line = response.lines().next().unwrap_or("");
                    let compact: String = response.chars().filter(|c| !c.is_whitespace()).collect();
                    if first_line.contains("200") && compact.contains("\"status\":\"ok\"") {
                        return true;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

fn combine_details(prefix: Option<String>, tail: String) -> Option<String> {
    match (prefix, tail.is_empty()) {
        (Some(p), false) => Some(format!("{p} | {tail}")),
        (Some(p), true) => Some(p),
        (None, false) => Some(tail),
        (None, true) => None,
    }
}

fn inject_window_backend_url(app: &AppHandle, url: &str) {
    if let Some(window) = app.get_webview_window("main") {
        if let Ok(json_url) = serde_json::to_string(url) {
            let script = format!("window.__HANDSIGN_BACKEND_URL__ = {json_url};");
            let _ = window.eval(&script);
        }
    }
}

#[tauri::command]
fn get_backend_status(state: tauri::State<'_, BackendManager>) -> BackendStatusSnapshot {
    state.snapshot()
}

#[tauri::command]
fn restart_backend(
    app: tauri::AppHandle,
    state: tauri::State<'_, BackendManager>,
) -> BackendStatusSnapshot {
    state.ensure_started(&app, true)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend_manager = BackendManager::new();
    let app = tauri::Builder::default()
        .manage(backend_manager.clone())
        .invoke_handler(tauri::generate_handler![get_backend_status, restart_backend])
        .setup(|app| {
            let initial_snap = app.state::<BackendManager>().snapshot();
            let init_script = if let Some(url) = initial_snap.url.as_deref() {
                format!(
                    "window.__HANDSIGN_BACKEND_URL__ = {};",
                    serde_json::to_string(url).unwrap_or_else(|_| "null".into())
                )
            } else {
                String::new()
            };

            let mut win_builder = WebviewWindowBuilder::new(
                app,
                "main",
                WebviewUrl::App("index.html".into()),
            )
            .title("HandSign — ISL Studio")
            .inner_size(1200.0, 700.0)
            .min_inner_size(800.0, 560.0)
            .maximized(true)
            .resizable(true)
            .center()
            .on_permission_request(|_, kind| match kind {
                PermissionKind::Camera | PermissionKind::Microphone => PermissionResponse::Allow,
                _ => PermissionResponse::Default,
            });

            if !init_script.is_empty() {
                win_builder = win_builder.initialization_script(&init_script);
            }

            win_builder.build()?;

            let handle = app.handle().clone();
            handle.state::<BackendManager>().ensure_started(&handle, false);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building HandSign desktop application");

    app.run(move |app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            app_handle.state::<BackendManager>().shutdown();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn resolves_sidecar_inside_expected_subdirectories() {
        let tmp = std::env::temp_dir().join(format!("hs_tauri_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let backend_dir = tmp.join("backend");
        std::fs::create_dir_all(&backend_dir).unwrap();
        let fake_exe = backend_dir.join(backend_binary_name());
        std::fs::write(&fake_exe, b"stub").unwrap();

        assert_eq!(find_sidecar_binary(&tmp), Some(fake_exe));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn health_probe_succeeds_against_loopback_http_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = stream.read(&mut buf);
                let body = r#"{"status":"ok"}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let ok = wait_for_health_endpoint(port, Duration::from_secs(3), || false);
        assert!(ok);
        let _ = srv.join();
    }

    #[test]
    fn health_probe_aborts_immediately_when_cancelled() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        assert!(!wait_for_health_endpoint(port, Duration::from_secs(5), || true));
    }

    #[test]
    fn backend_manager_shutdown_is_idempotent() {
        let mgr = BackendManager::new();
        assert_eq!(mgr.snapshot().phase, "starting");
        mgr.shutdown();
        assert_eq!(mgr.snapshot().phase, "stopped");
        mgr.shutdown();
        assert_eq!(mgr.snapshot().phase, "stopped");
    }
}
