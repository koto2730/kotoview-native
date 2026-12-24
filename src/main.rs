// Only suppress the console in release builds - keeping it in debug builds
// means println!/eprintln! and panic messages are still visible when running
// via `cargo run`, which is worth more than a hidden console during dev.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod archive;
mod audio;
mod cli;
mod fonts;
mod media;
mod thumbnails;
mod video;
mod video_player;
mod workspace;

use app::KotoViewApp;

/// Decodes the same source image kotoview's Tauri build generated its icon
/// set from, for the window/taskbar icon. The .exe's own icon (as seen in
/// Explorer) is a separate embedding, done in build.rs via winres.
fn load_icon() -> egui::IconData {
    let bytes = include_bytes!("../icon-source.png");
    let image = image::load_from_memory(bytes)
        .expect("bundled icon-source.png should always decode")
        .to_rgba8();
    let (width, height) = image.dimensions();
    egui::IconData {
        rgba: image.into_raw(),
        width,
        height,
    }
}

/// egui-wgpu's default device request asks for fixed limits
/// (max_inter_stage_shader_variables = 16, max_texture_dimension_2d = 8192)
/// that some GPUs/drivers (e.g. ARM devices) don't offer, making device
/// creation fail. Keep the default request but clamp every limit to what the
/// adapter supports, so adapters that allow the full values still get them.
///
/// A viewer needs little GPU power, so the integrated GPU is preferred over a
/// discrete one (egui's default). `WGPU_POWER_PREF` still overrides it.
fn configure_wgpu(options: &mut eframe::NativeOptions) {
    use eframe::wgpu::PowerPreference;
    use std::sync::Arc;
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        setup.power_preference = PowerPreference::from_env().unwrap_or(PowerPreference::LowPower);
        let base = Arc::clone(&setup.device_descriptor);
        setup.device_descriptor = Arc::new(move |adapter| {
            let mut desc = base(adapter);
            desc.required_limits = desc.required_limits.or_worse_values_from(&adapter.limits());
            desc
        });
    }
}

fn main() -> eframe::Result<()> {
    let initial_target = cli::resolve_initial_target();
    let mut native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_icon(load_icon()),
        ..Default::default()
    };
    configure_wgpu(&mut native_options);
    eframe::run_native(
        "KotoView",
        native_options,
        Box::new(|cc| {
            fonts::setup(&cc.egui_ctx);
            Ok(Box::new(KotoViewApp::new(initial_target)))
        }),
    )
}
