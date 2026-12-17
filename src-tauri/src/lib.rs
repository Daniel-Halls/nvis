use std::io::BufRead;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::Manager;

/// First port the engine tries. Keeping it stable gives AI assistants a fixed
/// address; the engine moves to the next free port if it is taken.
const ENGINE_PORT: &str = "8421";

/// Resolve the sidecar executable command for both frozen bundles and editable installs.
fn build_sidecar_command() -> Command {
    // 1. Check for a frozen sidecar binary co-located next to the desktop executable
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            let frozen_bin = if cfg!(windows) {
                exe_dir.join("nvis-engine.exe")
            } else {
                exe_dir.join("nvis-engine")
            };
            if frozen_bin.is_file() {
                let mut cmd = Command::new(frozen_bin);
                cmd.args(["--port", ENGINE_PORT]);
                return cmd;
            }
        }
    }

    // 2. Prefer installed editable console script (~/.local/bin/nvis-sidecar or on PATH)
    if let Ok(home_dir) = std::env::var("HOME") {
        let local_sidecar = PathBuf::from(&home_dir)
            .join(".local")
            .join("bin")
            .join("nvis-sidecar");
        if local_sidecar.is_file() {
            let mut cmd = Command::new(local_sidecar);
            cmd.args(["--port", ENGINE_PORT]);
            return cmd;
        }
    }

    // 3. Check for repo-local .venv/bin/python relative to executable or cwd
    if let Ok(cwd) = std::env::current_dir() {
        let venv_python = cwd.join(".venv").join("bin").join("python");
        if venv_python.is_file() {
            let mut cmd = Command::new(venv_python);
            cmd.args(["-m", "nvis.sidecar", "--port", ENGINE_PORT]);
            return cmd;
        }
    }

    // 4. Fallback to uv run in the repository environment
    let uv_bin = std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".local").join("bin").join("uv"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("uv"));

    let mut cmd = Command::new(uv_bin);
    cmd.args(["run", "python", "-m", "nvis.sidecar", "--port", ENGINE_PORT]);
    cmd
}

pub fn run() {
    let child_holder: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    let child_holder_exit = child_holder.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .setup(move |app| {
            let app_handle = app.handle().clone();
            let mut command = build_sidecar_command();

            // Forward CLI arguments (--workspace, --file)
            let args: Vec<String> = std::env::args().skip(1).collect();
            if !args.is_empty() {
                command.args(&args);
            }

            if let Ok(cwd) = std::env::current_dir() {
                command.current_dir(cwd);
            }

            command.stdout(Stdio::piped());
            command.stdin(Stdio::piped());

            match command.spawn() {
                Ok(mut child) => {
                    if let Some(stdout) = child.stdout.take() {
                        let handle = app_handle.clone();
                        std::thread::spawn(move || {
                            let reader = std::io::BufReader::new(stdout);
                            for line in reader.lines().flatten() {
                                if let Some(url_raw) = line.strip_prefix("NVIS_READY ") {
                                    let url_str = url_raw.trim();
                                    if let Ok(target_url) = url_str.parse::<url::Url>() {
                                        if let Some(window) = handle.get_webview_window("main") {
                                            let _ = window.navigate(target_url);
                                        }
                                    }
                                    break;
                                }
                            }
                        });
                    }

                    if let Ok(mut lock) = child_holder.lock() {
                        *lock = Some(child);
                    }
                }
                Err(err) => {
                    eprintln!("[nVIS Desktop] Failed to spawn sidecar process: {}", err);
                }
            }

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building nVIS Tauri desktop application")
        .run(move |_app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                if let Ok(mut lock) = child_holder_exit.lock() {
                    if let Some(mut child) = lock.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
        });
}
