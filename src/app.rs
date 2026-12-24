use crate::archive::{self, ArchiveWorkspace};
use crate::cli::InitialTarget;
use crate::media::{self, MediaEntry, MediaKind};
use crate::thumbnails::{ThumbSource, ThumbnailLoader};
use crate::video;
use crate::video_player::{self, InlineVideoPlayer, VideoSource};
use crate::workspace::{self, LocalWorkspace};
use egui::{ColorImage, TextureHandle, TextureOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const ITEM_WIDTH: f32 = 160.0;
const THUMB_HEIGHT: f32 = 120.0;
const LABEL_HEIGHT: f32 = 26.0;
const CELL_HEIGHT: f32 = THUMB_HEIGHT + LABEL_HEIGHT;
const GRID_GAP: f32 = 12.0;

/// Temp files extracted from an archive purely so an external player/browser
/// has a real path to open - not worth persisting across runs the way the
/// thumbnail cache is, so this whole directory is wiped on exit.
fn video_temp_dir() -> PathBuf {
    std::env::temp_dir().join("kotoview-video-tmp")
}

enum Workspace {
    Local(LocalWorkspace),
    Archive(ArchiveWorkspace),
}

impl Workspace {
    fn display_path(&self) -> String {
        match self {
            Workspace::Local(w) => w.root_path().to_string_lossy().into_owned(),
            Workspace::Archive(w) => w.archive_path().to_string_lossy().into_owned(),
        }
    }

    fn mode_key(&self) -> String {
        match self {
            Workspace::Local(w) => format!("local:{}", w.root_path().to_string_lossy()),
            Workspace::Archive(w) => format!("archive:{}", w.archive_path().to_string_lossy()),
        }
    }

    fn workspace_cache_key(&self) -> String {
        match self {
            Workspace::Local(w) => workspace::workspace_cache_key(&w.root_path()),
            Workspace::Archive(w) => archive::workspace_cache_key(&w.archive_path()),
        }
    }

    fn thumb_source(&self) -> ThumbSource {
        match self {
            Workspace::Local(w) => ThumbSource::Local { root: w.root_path() },
            Workspace::Archive(w) => ThumbSource::Archive {
                archive_path: w.archive_path(),
            },
        }
    }

    fn list_dir(&self, sub_path: &str) -> Result<Vec<MediaEntry>, String> {
        match self {
            Workspace::Local(w) => w.list_dir(sub_path).map_err(|e| e.to_string()),
            Workspace::Archive(w) => Ok(w.list_dir(sub_path)),
        }
    }

    fn list_flat(&self, sub_path: &str, max_depth: usize) -> Vec<MediaEntry> {
        match self {
            Workspace::Local(w) => w.list_flat(sub_path, max_depth),
            Workspace::Archive(w) => w.list_flat(sub_path, max_depth),
        }
    }

    fn trash_entry(&mut self, sub_path: &str) -> Result<(), String> {
        match self {
            Workspace::Local(w) => w.trash_entry(sub_path).map_err(|e| e.to_string()),
            Workspace::Archive(w) => w.trash_entry(sub_path).map_err(|e| e.to_string()),
        }
    }

    fn export_entry(&self, sub_path: &str, dest: &Path) -> Result<(), String> {
        match self {
            Workspace::Local(w) => w.export_entry(sub_path, dest).map_err(|e| e.to_string()),
            Workspace::Archive(w) => w.export_entry(sub_path, dest).map_err(|e| e.to_string()),
        }
    }

    fn read_bytes(&self, sub_path: &str) -> Result<Vec<u8>, String> {
        match self {
            Workspace::Local(w) => std::fs::read(w.root_path().join(sub_path)).map_err(|e| e.to_string()),
            Workspace::Archive(w) => w.read_entry(sub_path).map_err(|e| e.to_string()),
        }
    }

    /// A real filesystem path an external player/browser can open. Local
    /// entries already have one; archive entries have to be extracted to a
    /// throwaway temp file first (see `video_temp_dir`).
    fn video_open_path(&self, sub_path: &str) -> Result<PathBuf, String> {
        match self {
            Workspace::Local(w) => Ok(w.root_path().join(sub_path)),
            Workspace::Archive(w) => {
                archive::extract_video_temp(&w.archive_path(), sub_path, &video_temp_dir())
            }
        }
    }

    /// Video source for inline playback: local files open directly, while ZIP
    /// entries defer extraction onto the player's background thread so large
    /// archived videos don't stall the UI.
    fn video_source(&self, sub_path: &str) -> VideoSource {
        match self {
            Workspace::Local(w) => VideoSource::LocalPath(w.root_path().join(sub_path)),
            Workspace::Archive(w) => {
                let archive_path = w.archive_path();
                let sub = sub_path.to_string();
                let temp_dir = video_temp_dir();
                VideoSource::Deferred(Box::new(move || {
                    archive::extract_video_temp(&archive_path, &sub, &temp_dir)
                }))
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
enum ViewMode {
    Browse,
    Flat,
}

struct ViewerData {
    index: usize,
    rotation: i32,
    flipped: bool,
}

enum GridAction {
    OpenDir(String),
    OpenViewerFor(String),
    OpenVideoDefault(String),
    OpenVideoBrowser(String),
    OpenVideoVlc(String),
}

/// Loads a single full-resolution image for the viewer overlay in the
/// background. Simpler than `ThumbnailLoader` since only one image is ever
/// "current" - no map, no concurrency cap, just a single latest-result slot.
#[derive(Clone, Default)]
struct ViewerImageLoader {
    result: Arc<Mutex<Option<(String, TextureHandle)>>>,
    loading_key: Arc<Mutex<Option<String>>>,
}

impl ViewerImageLoader {
    /// `target_size` is the display resolution (in physical pixels) the image
    /// will be shown at. Images larger than this are downsampled with a
    /// high-quality filter before upload, since GPU bilinear minification alone
    /// aliases badly on large downscale ratios (visible as jaggies, especially
    /// on Linux/wgpu where mipmapping isn't available).
    fn request(
        &self,
        ctx: &egui::Context,
        key: String,
        bytes: Result<Vec<u8>, String>,
        target_size: [u32; 2],
    ) {
        {
            let mut loading = self.loading_key.lock().unwrap();
            if loading.as_deref() == Some(key.as_str()) {
                return;
            }
            *loading = Some(key.clone());
        }
        let result = self.result.clone();
        let loading_key = self.loading_key.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            if let Ok(bytes) = bytes {
                if let Ok(img) = image::load_from_memory(&bytes) {
                    let img = if img.width() > target_size[0] || img.height() > target_size[1] {
                        // Triangle (same filter the thumbnail generator uses)
                        // is far cheaper than Lanczos3 and still properly
                        // averages down the source, unlike GPU bilinear -
                        // Lanczos3's extra sharpness isn't worth the latency
                        // here since the result is only ever shown at this
                        // one target size (no zoom).
                        img.resize(
                            target_size[0],
                            target_size[1],
                            image::imageops::FilterType::Triangle,
                        )
                    } else {
                        img
                    };
                    let rgba = img.to_rgba8();
                    let size = [rgba.width() as usize, rgba.height() as usize];
                    let color_image = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                    let handle = ctx.load_texture(key.clone(), color_image, TextureOptions::LINEAR);
                    *result.lock().unwrap() = Some((key.clone(), handle));
                }
            }
            let mut loading = loading_key.lock().unwrap();
            if loading.as_deref() == Some(key.as_str()) {
                *loading = None;
            }
            ctx.request_repaint();
        });
    }

    fn get(&self, key: &str) -> Option<TextureHandle> {
        match &*self.result.lock().unwrap() {
            Some((k, tex)) if k == key => Some(tex.clone()),
            _ => None,
        }
    }

    fn clear(&self) {
        *self.result.lock().unwrap() = None;
        *self.loading_key.lock().unwrap() = None;
    }
}

pub struct KotoViewApp {
    workspace: Option<Workspace>,
    sub_path: String,
    entries: Vec<MediaEntry>,
    view_mode: ViewMode,
    depth: u32,
    flat_entries: Vec<MediaEntry>,
    error: Option<String>,
    gen_disabled: bool,
    thumbnails: ThumbnailLoader,
    visible_pending_thumbs: usize,
    viewer: Option<ViewerData>,
    viewer_loader: ViewerImageLoader,
    video_player: Option<InlineVideoPlayer>,
    seeking_pos: Option<f64>,
    pending_initial: Option<InitialTarget>,
    exit_confirmed: bool,
}

impl KotoViewApp {
    pub fn new(initial_target: Option<InitialTarget>) -> Self {
        Self {
            workspace: None,
            sub_path: String::new(),
            entries: Vec::new(),
            view_mode: ViewMode::Browse,
            depth: 3,
            flat_entries: Vec::new(),
            error: None,
            gen_disabled: false,
            thumbnails: ThumbnailLoader::new(),
            visible_pending_thumbs: 0,
            viewer: None,
            viewer_loader: ViewerImageLoader::default(),
            video_player: None,
            seeking_pos: None,
            pending_initial: initial_target,
            exit_confirmed: false,
        }
    }

    fn stop_video_player(&mut self) {
        self.video_player = None;
        self.seeking_pos = None;
    }

    fn media_entries(&self) -> Vec<MediaEntry> {
        let displayed = match self.view_mode {
            ViewMode::Browse => &self.entries,
            ViewMode::Flat => &self.flat_entries,
        };
        displayed
            .iter()
            .filter(|e| e.kind != MediaKind::Directory)
            .cloned()
            .collect()
    }

    fn open_root(&mut self, path: PathBuf) {
        let ws = LocalWorkspace::new(path);
        match ws.list_dir("") {
            Ok(list) => {
                self.thumbnails.clear();
                self.viewer_loader.clear();
                self.stop_video_player();
                self.workspace = Some(Workspace::Local(ws));
                self.sub_path = String::new();
                self.entries = list;
                self.view_mode = ViewMode::Browse;
                self.viewer = None;
                self.gen_disabled = false;
                self.thumbnails.set_paused(false);
                self.visible_pending_thumbs = 0;
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn open_archive(&mut self, path: PathBuf) {
        match ArchiveWorkspace::open(path) {
            Ok(ws) => {
                let list = ws.list_dir("");
                // zip inflate + decode is slow, so generation only defaults
                // off when there's no cache to fall back on yet - with a
                // warm cache, "generating" is really just fast disk reads.
                let has_cache =
                    media::thumbnail_cache_has_entries(&archive::workspace_cache_key(&ws.archive_path()));
                self.thumbnails.clear();
                self.viewer_loader.clear();
                self.stop_video_player();
                self.workspace = Some(Workspace::Archive(ws));
                self.sub_path = String::new();
                self.entries = list;
                self.view_mode = ViewMode::Browse;
                self.viewer = None;
                let off = !has_cache;
                self.gen_disabled = off;
                self.thumbnails.set_paused(off);
                self.visible_pending_thumbs = 0;
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn open_dir(&mut self, sub_path: String) {
        let Some(ws) = &self.workspace else { return };
        match ws.list_dir(&sub_path) {
            Ok(list) => {
                self.sub_path = sub_path;
                self.entries = list;
                self.visible_pending_thumbs = 0;
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn go_up(&mut self) {
        if self.sub_path.is_empty() {
            return;
        }
        let parent = match self.sub_path.rsplit_once('/') {
            Some((p, _)) => p.to_string(),
            None => String::new(),
        };
        self.open_dir(parent);
    }

    fn refresh_flat(&mut self) {
        if let Some(ws) = &self.workspace {
            self.flat_entries = ws.list_flat(&self.sub_path, self.depth as usize);
        }
    }

    fn toggle_view_mode(&mut self) {
        if self.workspace.is_none() {
            return;
        }
        self.visible_pending_thumbs = 0;
        match self.view_mode {
            ViewMode::Browse => {
                self.view_mode = ViewMode::Flat;
                self.refresh_flat();
            }
            ViewMode::Flat => self.view_mode = ViewMode::Browse,
        }
    }

    fn pick_root(&mut self) {
        if let Some(path) = rfd::FileDialog::new().pick_folder() {
            self.open_root(path);
        }
    }

    fn pick_archive(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("zipアーカイブを開く")
            .add_filter("zip", &["zip"])
            .pick_file()
        {
            self.open_archive(path);
        }
    }

    fn handle_deleted(&mut self, path: &str) {
        self.entries.retain(|e| e.path != path);
        self.flat_entries.retain(|e| e.path != path);
    }

    fn apply_grid_action(&mut self, action: GridAction) {
        match action {
            GridAction::OpenDir(sub_path) => self.open_dir(sub_path),
            GridAction::OpenViewerFor(sub_path) => {
                let media = self.media_entries();
                if let Some(index) = media.iter().position(|e| e.path == sub_path) {
                    self.viewer = Some(ViewerData {
                        index,
                        rotation: 0,
                        flipped: false,
                    });
                }
            }
            GridAction::OpenVideoDefault(sub_path) => self.open_video(&sub_path, false),
            GridAction::OpenVideoBrowser(sub_path) => self.open_video(&sub_path, true),
            GridAction::OpenVideoVlc(sub_path) => {
                let Some(ws) = &self.workspace else { return };
                if let Err(e) = ws.video_open_path(&sub_path).and_then(|p| video::open_in_vlc(&p)) {
                    self.error = Some(e);
                }
            }
        }
    }

    fn open_video(&mut self, sub_path: &str, in_browser: bool) {
        let Some(ws) = &self.workspace else { return };
        let result = ws.video_open_path(sub_path).and_then(|path| {
            if in_browser {
                video::open_in_browser(&path)
            } else {
                video::open_with_default_app(&path)
            }
        });
        if let Err(e) = result {
            self.error = Some(e);
        }
    }

    fn show_top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("ルートフォルダを開く").clicked() {
                self.pick_root();
            }
            if ui.button("zipアーカイブを開く").clicked() {
                self.pick_archive();
            }
            if self.workspace.is_some() {
                let label = match self.view_mode {
                    ViewMode::Browse => "一覧モードへ",
                    ViewMode::Flat => "フォルダビューへ",
                };
                if ui.button(label).clicked() {
                    self.toggle_view_mode();
                }
            }
            if self.view_mode == ViewMode::Flat {
                ui.label("depth:");
                if ui
                    .add(egui::DragValue::new(&mut self.depth).range(1..=50))
                    .changed()
                {
                    self.refresh_flat();
                }
            }
            if self.view_mode == ViewMode::Browse
                && !self.sub_path.is_empty()
                && ui.button("↑ 上へ").clicked()
            {
                self.go_up();
            }
            if self.workspace.is_some() {
                let mut off = self.gen_disabled;
                if ui.checkbox(&mut off, "サムネイル生成OFF").changed() {
                    self.gen_disabled = off;
                    self.thumbnails.set_paused(off);
                }
            }
            if self.workspace.is_some() {
                let resp = ui.button("キャッシュ削除");
                egui::Popup::menu(&resp).show(|ui| {
                    if ui.button("今回の分だけ削除").clicked() {
                        if let Some(ws) = &self.workspace {
                            media::clear_thumbnail_cache_for(&ws.workspace_cache_key());
                        }
                        ui.close();
                    }
                    if ui.button("全キャッシュを削除").clicked() {
                        media::clear_thumbnail_cache();
                        ui.close();
                    }
                    if ui.button("キャンセル").clicked() {
                        ui.close();
                    }
                });
            }
        });

        if let Some(ws) = &self.workspace {
            let mut path = ws.display_path();
            if !self.sub_path.is_empty() {
                path.push_str(" / ");
                path.push_str(&self.sub_path);
            }
            if self.view_mode == ViewMode::Flat {
                path.push_str(" (一覧モード)");
            }
            ui.label(path);

            // Always reserve a fixed single-row height for the thumbnail status
            // bar so toggling between idle and generating never shifts the grid
            // vertically (which otherwise causes rapid up/down jitter).
            let status_height = (ui.text_style_height(&egui::TextStyle::Button)
                + ui.spacing().button_padding.y * 2.0)
                .max(ui.spacing().interact_size.y);
            ui.allocate_ui_with_layout(
                egui::vec2(ui.available_width(), status_height),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_height(status_height);
                    if !self.gen_disabled {
                        let pending = self.thumbnails.pending().max(self.visible_pending_thumbs);
                        let paused = self.thumbnails.is_paused();
                        if paused {
                            ui.label("サムネイル生成を停止中(アイコン表示のまま使えます)");
                            if ui.button("再開").clicked() {
                                self.thumbnails.set_paused(false);
                            }
                        } else if pending > 0 {
                            ui.label(format!("サムネイル生成中… 残り{pending}件"));
                            if ui.button("止める").clicked() {
                                self.thumbnails.set_paused(true);
                            }
                        }
                    }
                },
            );
        }

        if let Some(err) = &self.error {
            ui.colored_label(egui::Color32::from_rgb(255, 99, 71), err);
        }
    }

    fn show_grid(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(workspace) = &self.workspace else { return };
        let displayed: Vec<MediaEntry> = match self.view_mode {
            ViewMode::Browse => self.entries.clone(),
            ViewMode::Flat => self.flat_entries.clone(),
        };
        let mode_key = workspace.mode_key();
        let thumb_source = workspace.thumb_source();
        let thumbnails = self.thumbnails.clone();

        let scroll_bar_reserve = if ui.spacing().scroll.floating {
            0.0
        } else {
            ui.spacing().scroll.allocated_width()
        };
        let content_width = (ui.available_width() - scroll_bar_reserve).max(ITEM_WIDTH);
        let columns =
            (((content_width + GRID_GAP) / (ITEM_WIDTH + GRID_GAP)).floor() as usize).max(1);
        let total_rows = displayed.len().div_ceil(columns);

        let mut action: Option<GridAction> = None;
        let mut visible_pending = 0usize;

        ui.scope(|ui| {
            // Set item_spacing to GRID_GAP so ScrollArea::show_rows's internal
            // row pitch (CELL_HEIGHT + item_spacing.y) matches the rendered rows
            // with zero drift.
            ui.spacing_mut().item_spacing = egui::vec2(GRID_GAP, GRID_GAP);
            egui::ScrollArea::vertical()
                .id_salt((&mode_key, self.view_mode, &self.sub_path))
                .auto_shrink([false, false])
                .show_rows(ui, CELL_HEIGHT, total_rows, |ui, row_range| {
                    for row in row_range {
                        ui.horizontal(|ui| {
                            for col in 0..columns {
                                let idx = row * columns + col;
                                let Some(entry) = displayed.get(idx) else {
                                    break;
                                };
                                let (cell_action, waiting) = show_cell(
                                    ui,
                                    ctx,
                                    entry,
                                    &mode_key,
                                    &thumb_source,
                                    &thumbnails,
                                );
                                if waiting {
                                    visible_pending += 1;
                                }
                                if let Some(a) = cell_action {
                                    action = Some(a);
                                }
                            }
                        });
                    }
                });
        });

        self.visible_pending_thumbs = visible_pending;

        if let Some(action) = action {
            self.apply_grid_action(action);
        }
    }

    fn show_viewer(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if self.workspace.is_none() {
            self.viewer = None;
            self.stop_video_player();
            return;
        }
        let media = self.media_entries();
        let Some((viewer_index, viewer_rotation, viewer_flipped)) = self
            .viewer
            .as_ref()
            .map(|v| (v.index, v.rotation, v.flipped))
        else {
            self.stop_video_player();
            return;
        };
        let Some(entry) = media.get(viewer_index).cloned() else {
            self.viewer = None;
            self.stop_video_player();
            return;
        };

        let (mode_key, thumb_source) = {
            let ws = self.workspace.as_ref().unwrap();
            (ws.mode_key(), ws.thumb_source())
        };
        let video_key = format!("{mode_key}::{}", entry.path);
        let browser_supported = video::is_browser_supported(Path::new(&entry.name));

        // Manage inline video player lifecycle: start when entering a video,
        // stop when navigating to an image or a different video.
        if entry.kind == MediaKind::Video {
            let needs_open = self
                .video_player
                .as_ref()
                .map(|p| p.key() != video_key)
                .unwrap_or(true);
            if needs_open {
                let source = self.workspace.as_ref().unwrap().video_source(&entry.path);
                self.seeking_pos = None;
                self.video_player = Some(InlineVideoPlayer::open(ctx, video_key.clone(), source));
            }
            if let Some(player) = self.video_player.as_mut() {
                player.update();
            }
        } else if self.video_player.is_some() {
            self.stop_video_player();
        }

        let mut close = false;
        let mut deleted: Option<String> = None;
        let mut next_index: Option<usize> = None;
        let mut toggle_rotate: Option<i32> = None;
        let mut toggle_flip = false;
        let mut export_requested = false;
        let mut delete_requested = false;
        let mut open_external_requested = false;
        let mut open_browser_requested = false;
        let mut open_vlc_requested = false;
        let mut retry_inline_requested = false;
        let mut toggle_play_pause = false;
        let mut toggle_mute = false;
        let mut seek_delta: Option<f64> = None;

        ctx.input(|i| {
            if i.key_pressed(egui::Key::Escape) || i.key_pressed(egui::Key::Q) {
                close = true;
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                if entry.kind == MediaKind::Video && i.modifiers.shift {
                    seek_delta = Some(5.0);
                } else {
                    next_index = Some((viewer_index + 1) % media.len().max(1));
                }
            }
            if i.key_pressed(egui::Key::ArrowLeft) {
                if entry.kind == MediaKind::Video && i.modifiers.shift {
                    seek_delta = Some(-5.0);
                } else {
                    next_index = Some((viewer_index + media.len() - 1) % media.len().max(1));
                }
            }
            if i.key_pressed(egui::Key::D) || i.key_pressed(egui::Key::Delete) {
                delete_requested = true;
            }
            if i.key_pressed(egui::Key::Enter) {
                export_requested = true;
            }
            if entry.kind == MediaKind::Video {
                if i.key_pressed(egui::Key::Space) {
                    toggle_play_pause = true;
                }
                if i.key_pressed(egui::Key::M) {
                    toggle_mute = true;
                }
            } else if entry.kind == MediaKind::Image {
                if i.key_pressed(egui::Key::CloseBracket) {
                    toggle_rotate = Some(90);
                }
                if i.key_pressed(egui::Key::OpenBracket) {
                    toggle_rotate = Some(-90);
                }
                if i.key_pressed(egui::Key::F) {
                    toggle_flip = true;
                }
            }
        });

        if let Some(player) = self.video_player.as_mut() {
            if toggle_play_pause {
                player.toggle_play_pause();
            }
            if toggle_mute {
                player.toggle_mute();
            }
            if let Some(delta) = seek_delta {
                self.seeking_pos = None;
                player.seek_relative(delta);
            }
        }

        let screen = ui.max_rect();
        ui.painter().rect_filled(screen, 0.0, egui::Color32::BLACK);
        ui.scope_builder(egui::UiBuilder::new().max_rect(screen), |ui| {
            ui.vertical(|ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.button("← 戻る (Esc)").clicked() {
                        close = true;
                    }
                    ui.label(&entry.name);
                    if entry.kind == MediaKind::Image {
                        if ui.button("↩ 左90度 ([)").clicked() {
                            toggle_rotate = Some(-90);
                        }
                        if ui.button("↪ 右90度 (])").clicked() {
                            toggle_rotate = Some(90);
                        }
                        if ui.button("⇋ 反転 (f)").clicked() {
                            toggle_flip = true;
                        }
                    } else if entry.kind == MediaKind::Video {
                        if let Some(info) = self.video_player.as_ref().and_then(|p| p.info()) {
                            ui.weak(format!("{}x{} ({:.0}fps)", info.width, info.height, info.fps));
                        }
                        if ui.button("外部アプリで開く").clicked() {
                            open_external_requested = true;
                        }
                        if ui.button("VLCで開く").clicked() {
                            open_vlc_requested = true;
                        }
                        let browser_btn =
                            ui.add_enabled(browser_supported, egui::Button::new("ブラウザで開く"));
                        if browser_btn.clicked() {
                            open_browser_requested = true;
                        }
                        if !browser_supported {
                            browser_btn.on_disabled_hover_text(
                                "この形式はブラウザ再生に未対応のため、インライン再生または外部アプリをご利用ください",
                            );
                        }
                    }
                    if ui.button("💾 エクスポート (Enter)").clicked() {
                        export_requested = true;
                    }
                    if ui.button("🗑 削除 (Delete/d)").clicked() {
                        delete_requested = true;
                    }
                });

                let avail = ui.available_size();
                match entry.kind {
                    MediaKind::Video => {
                        self.thumbnails
                            .request(ctx, video_key.clone(), thumb_source, entry.path.clone());

                        let player_error = self
                            .video_player
                            .as_ref()
                            .and_then(|p| p.error().map(str::to_string));

                        if let Some(err_msg) = player_error {
                            ui.centered_and_justified(|ui| {
                                ui.vertical_centered(|ui| {
                                    if let Some(tex) = self.thumbnails.get(&video_key) {
                                        let image = egui::Image::from_texture(&tex)
                                            .max_size(avail * egui::vec2(0.8, 0.6))
                                            .shrink_to_fit();
                                        ui.add(image);
                                    } else {
                                        ui.label(egui::RichText::new("🎬").size(64.0));
                                    }
                                    ui.add_space(8.0);
                                    ui.colored_label(
                                        egui::Color32::from_rgb(255, 130, 100),
                                        format!("インライン再生できませんでした: {err_msg}"),
                                    );
                                    ui.add_space(8.0);
                                    ui.horizontal(|ui| {
                                        if ui.button("再試行").clicked() {
                                            retry_inline_requested = true;
                                        }
                                        if ui.button("OS既定のアプリで開く").clicked() {
                                            open_external_requested = true;
                                        }
                                        if browser_supported && ui.button("ブラウザで開く").clicked() {
                                            open_browser_requested = true;
                                        }
                                        if ui.button("VLCで開く").clicked() {
                                            open_vlc_requested = true;
                                        }
                                    });
                                });
                            });
                        } else if let Some(player) = self.video_player.as_mut() {
                            const CONTROLS_HEIGHT: f32 = 44.0;
                            let video_height = (avail.y - CONTROLS_HEIGHT).max(60.0);
                            let video_size = egui::vec2(avail.x, video_height);

                            ui.allocate_ui(video_size, |ui| {
                                ui.centered_and_justified(|ui| {
                                    if let Some(tex) = player.texture() {
                                        let img = egui::Image::from_texture(tex)
                                            .max_size(video_size)
                                            .shrink_to_fit()
                                            .sense(egui::Sense::click());
                                        if ui.add(img).clicked() {
                                            player.toggle_play_pause();
                                        }
                                    } else if let Some(tex) = self.thumbnails.get(&video_key) {
                                        ui.vertical_centered(|ui| {
                                            let img = egui::Image::from_texture(&tex)
                                                .max_size(egui::vec2(
                                                    video_size.x,
                                                    (video_size.y - 28.0).max(40.0),
                                                ))
                                                .shrink_to_fit();
                                            ui.add(img);
                                            ui.label("読み込み中…");
                                        });
                                    } else {
                                        ui.label("読み込み中…");
                                    }
                                });
                            });

                            ui.separator();
                            ui.horizontal(|ui| {
                                let play_label = if player.is_playing() { "⏸" } else { "▶" };
                                if ui
                                    .button(play_label)
                                    .on_hover_text("再生 / 一時停止 (Space)")
                                    .clicked()
                                {
                                    player.toggle_play_pause();
                                }
                                if ui
                                    .button("-5s")
                                    .on_hover_text("5秒戻る (Shift+←)")
                                    .clicked()
                                {
                                    self.seeking_pos = None;
                                    player.seek_relative(-5.0);
                                }
                                if ui
                                    .button("+5s")
                                    .on_hover_text("5秒進む (Shift+→)")
                                    .clicked()
                                {
                                    self.seeking_pos = None;
                                    player.seek_relative(5.0);
                                }

                                let cur = self.seeking_pos.unwrap_or_else(|| player.current_pos());
                                let duration = player.duration();
                                let time_text = match duration {
                                    Some(dur) => format!(
                                        "{} / {}",
                                        video_player::format_time(cur),
                                        video_player::format_time(dur)
                                    ),
                                    None => video_player::format_time(cur),
                                };
                                ui.monospace(time_text);

                                if let Some(dur) = duration {
                                    let mut slider_val = cur.clamp(0.0, dur);
                                    let slider_width = (ui.available_width() - 220.0).max(120.0);
                                    ui.spacing_mut().slider_width = slider_width;
                                    let resp = ui.add(
                                        egui::Slider::new(&mut slider_val, 0.0..=dur)
                                            .show_value(false),
                                    );
                                    if resp.dragged() {
                                        self.seeking_pos = Some(slider_val);
                                    } else if resp.drag_stopped() {
                                        let target = self.seeking_pos.take().unwrap_or(slider_val);
                                        player.seek_to(target, player.is_playing());
                                    } else if resp.changed() {
                                        self.seeking_pos = None;
                                        player.seek_to(slider_val, player.is_playing());
                                    }
                                }

                                let mut looping = player.loop_enabled();
                                if ui
                                    .selectable_label(looping, "🔁")
                                    .on_hover_text("ループ再生")
                                    .clicked()
                                {
                                    looping = !looping;
                                    player.set_loop_enabled(looping);
                                }

                                if player.has_audio() {
                                    let mute_icon =
                                        if player.is_muted() || player.volume() <= 0.001 {
                                            "🔇"
                                        } else {
                                            "🔊"
                                        };
                                    if ui
                                        .button(mute_icon)
                                        .on_hover_text("ミュート切替 (m)")
                                        .clicked()
                                    {
                                        player.toggle_mute();
                                    }
                                    let mut vol = if player.is_muted() {
                                        0.0
                                    } else {
                                        player.volume()
                                    };
                                    ui.spacing_mut().slider_width = 70.0;
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut vol, 0.0..=1.0)
                                                .show_value(false),
                                        )
                                        .changed()
                                    {
                                        player.set_volume(vol);
                                    }
                                }
                            });
                        }
                    }
                    MediaKind::Image => {
                        // Bucket the target resolution so minor window-resize
                        // jitter doesn't thrash the cache/reload, while a real
                        // resize (crossing a 64px bucket) still gets a
                        // freshly-resampled, non-jaggy texture.
                        let ppp = ctx.pixels_per_point();
                        let bucket = |v: f32| -> u32 {
                            let px = (v * ppp).ceil().max(1.0) as u32;
                            px.div_ceil(64) * 64
                        };
                        let target_size = [bucket(avail.x), bucket(avail.y)];
                        let key = format!(
                            "viewer::{}::{}::{}x{}",
                            mode_key, entry.path, target_size[0], target_size[1]
                        );
                        if self.viewer_loader.get(&key).is_none() {
                            let bytes = self.workspace.as_ref().unwrap().read_bytes(&entry.path);
                            self.viewer_loader.request(ctx, key.clone(), bytes, target_size);
                        }
                        if let Some(tex) = self.viewer_loader.get(&key) {
                            let mut image = egui::Image::from_texture(&tex)
                                .max_size(avail)
                                .shrink_to_fit();
                            if viewer_flipped {
                                image = image.uv(egui::Rect::from_min_max(
                                    egui::pos2(1.0, 0.0),
                                    egui::pos2(0.0, 1.0),
                                ));
                            }
                            if viewer_rotation != 0 {
                                image = image.rotate(
                                    (viewer_rotation as f32).to_radians(),
                                    egui::Vec2::splat(0.5),
                                );
                            }
                            ui.centered_and_justified(|ui| ui.add(image));
                        } else {
                            ui.centered_and_justified(|ui| ui.label("読み込み中…"));
                        }
                    }
                    MediaKind::Directory => {}
                }
            });
        });

        if retry_inline_requested {
            self.stop_video_player();
        }

        if open_external_requested {
            if let Some(player) = self.video_player.as_mut() {
                player.set_playing(false);
            }
            if let Some(ws) = &self.workspace
                && let Err(e) = ws
                    .video_open_path(&entry.path)
                    .and_then(|p| video::open_with_default_app(&p))
            {
                self.error = Some(e);
            }
        }

        if open_browser_requested {
            if let Some(player) = self.video_player.as_mut() {
                player.set_playing(false);
            }
            if let Some(ws) = &self.workspace
                && let Err(e) = ws
                    .video_open_path(&entry.path)
                    .and_then(|p| video::open_in_browser(&p))
            {
                self.error = Some(e);
            }
        }
        if open_vlc_requested {
            if let Some(player) = self.video_player.as_mut() {
                player.set_playing(false);
            }
            if let Some(ws) = &self.workspace
                && let Err(e) = ws
                    .video_open_path(&entry.path)
                    .and_then(|p| video::open_in_vlc(&p))
            {
                self.error = Some(e);
            }
        }

        if export_requested {
            if let Some(player) = self.video_player.as_mut() {
                player.set_playing(false);
            }
            if let Some(dest) = rfd::FileDialog::new().set_file_name(&entry.name).save_file()
                && let Some(ws) = &self.workspace
                && let Err(e) = ws.export_entry(&entry.path, &dest)
            {
                self.error = Some(e);
            }
        }

        if delete_requested {
            if let Some(player) = self.video_player.as_mut() {
                player.set_playing(false);
            }
            let confirmed = rfd::MessageDialog::new()
                .set_title("削除確認")
                .set_description(format!("\"{}\" を削除しますか?(.trashへ移動します)", entry.name))
                .set_buttons(rfd::MessageButtons::YesNo)
                .set_level(rfd::MessageLevel::Warning)
                .show();
            if confirmed == rfd::MessageDialogResult::Yes {
                deleted = Some(entry.path.clone());
            }
        }

        let Some(viewer) = self.viewer.as_mut() else {
            self.stop_video_player();
            return;
        };
        if let Some(delta) = toggle_rotate {
            viewer.rotation = ((viewer.rotation + delta) % 360 + 360) % 360;
        }
        if toggle_flip {
            viewer.flipped = !viewer.flipped;
        }
        if let Some(idx) = next_index {
            viewer.index = idx;
            viewer.rotation = 0;
            viewer.flipped = false;
            self.stop_video_player();
        }
        if close {
            self.viewer = None;
            self.stop_video_player();
        } else if let Some(path) = deleted {
            self.stop_video_player();
            let Some(ws) = &mut self.workspace else { return };
            if let Err(e) = ws.trash_entry(&path) {
                self.error = Some(e);
            } else {
                self.handle_deleted(&path);
                let media_len = self.media_entries().len();
                if media_len == 0 {
                    self.viewer = None;
                } else if let Some(v) = self.viewer.as_mut() {
                    v.index = v.index.min(media_len - 1);
                }
            }
        }
    }
}

fn show_cell(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    entry: &MediaEntry,
    mode_key: &str,
    thumb_source: &ThumbSource,
    thumbnails: &ThumbnailLoader,
) -> (Option<GridAction>, bool) {
    let mut action = None;
    let mut waiting = false;
    let (cell_rect, _) =
        ui.allocate_exact_size(egui::vec2(ITEM_WIDTH, CELL_HEIGHT), egui::Sense::hover());
    let thumb_rect = egui::Rect::from_min_size(cell_rect.min, egui::vec2(ITEM_WIDTH, THUMB_HEIGHT));
    let label_rect = egui::Rect::from_min_max(
        egui::pos2(cell_rect.min.x, thumb_rect.max.y + 4.0),
        cell_rect.max,
    );

    let response = ui.interact(
        thumb_rect,
        ui.make_persistent_id(("cell", mode_key, &entry.path)),
        egui::Sense::click(),
    );
    ui.painter().rect_filled(thumb_rect, 4.0, egui::Color32::BLACK);
    match entry.kind {
        MediaKind::Directory => paint_icon(ui, thumb_rect, "📁"),
        MediaKind::Video | MediaKind::Image => {
            let key = format!("{mode_key}::{}", entry.path);
            waiting = thumbnails.request(ctx, key.clone(), thumb_source.clone(), entry.path.clone());
            if let Some(tex) = thumbnails.get(&key) {
                let image = egui::Image::from_texture(&tex)
                    .fit_to_exact_size(egui::vec2(ITEM_WIDTH, THUMB_HEIGHT));
                // Use `place` (not `put`) so the parent `ui.horizontal` cursor is
                // not overwritten after `allocate_exact_size`.
                ui.place(thumb_rect, image);
            } else {
                paint_icon(
                    ui,
                    thumb_rect,
                    if entry.kind == MediaKind::Video {
                        "🎬"
                    } else {
                        "🖼"
                    },
                );
            }
        }
    }

    // Use `new_child` (not `scope_builder`) so drawing the label inside
    // `label_rect` never rewinds the parent `ui.horizontal` cursor back to the
    // label's text width.
    let mut label_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(label_rect)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    label_ui.set_clip_rect(label_ui.clip_rect().intersect(label_rect));
    label_ui.add(egui::Label::new(egui::RichText::new(&entry.name).size(13.0)).truncate());

    if response.clicked() {
        action = Some(match entry.kind {
            MediaKind::Directory => GridAction::OpenDir(entry.path.clone()),
            _ => GridAction::OpenViewerFor(entry.path.clone()),
        });
    }

    if entry.kind == MediaKind::Video {
        let browser_supported = video::is_browser_supported(Path::new(&entry.name));
        response.context_menu(|ui| {
            if ui.button("インラインで再生").clicked() {
                action = Some(GridAction::OpenViewerFor(entry.path.clone()));
                ui.close();
            }
            if ui.button("OS既定のアプリで開く").clicked() {
                action = Some(GridAction::OpenVideoDefault(entry.path.clone()));
                ui.close();
            }
            let browser_btn =
                ui.add_enabled(browser_supported, egui::Button::new("ブラウザで開く"));
            if browser_btn.clicked() {
                action = Some(GridAction::OpenVideoBrowser(entry.path.clone()));
                ui.close();
            }
            if !browser_supported {
                browser_btn.on_disabled_hover_text(
                    "AVI/MKV等の形式はブラウザ未対応のため、インライン再生またはOS既定アプリをご利用ください",
                );
            }
            if ui.button("VLCで開く").clicked() {
                action = Some(GridAction::OpenVideoVlc(entry.path.clone()));
                ui.close();
            }
        });
    }

    (action, waiting)
}

fn paint_icon(ui: &egui::Ui, rect: egui::Rect, icon: &str) {
    ui.painter().rect_filled(rect, 4.0, egui::Color32::BLACK);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        icon,
        egui::FontId::proportional(32.0),
        ui.visuals().text_color(),
    );
}


impl eframe::App for KotoViewApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        if let Some(target) = self.pending_initial.take() {
            match target {
                InitialTarget::Workspace(path) => self.open_root(path),
                InitialTarget::Archive(path) => self.open_archive(path),
            }
        }

        egui::CentralPanel::default().show(ui, |ui| {
            if self.viewer.is_some() {
                self.show_viewer(ui, &ctx);
            } else {
                self.show_top_bar(ui);
                ui.separator();
                self.show_grid(ui, &ctx);
            }
        });

        if ctx.input(|i| i.viewport().close_requested()) && !self.exit_confirmed {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            let delete = rfd::MessageDialog::new()
                .set_title("サムネイルキャッシュを削除しますか?")
                .set_description(
                    "削除すると次回同じフォルダ/アーカイブを開いたときにサムネイルを作り直すことになります。\n保持すると次回はキャッシュ済みの分だけ高速に表示されます。",
                )
                .set_buttons(rfd::MessageButtons::YesNo)
                .show();
            if delete == rfd::MessageDialogResult::Yes {
                media::clear_thumbnail_cache();
            }
            self.exit_confirmed = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn on_exit(&mut self) {
        self.stop_video_player();
        let _ = std::fs::remove_dir_all(video_temp_dir());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_layout_height_is_stable_across_scroll_and_status_changes() {
        let ctx = egui::Context::default();
        crate::fonts::setup(&ctx);
        let entries: Vec<MediaEntry> = (0..100)
            .map(|i| MediaEntry {
                path: format!("sub/file_{i:03}_日本語テスト.jpg"),
                name: format!("file_{i:03}_日本語テスト.jpg"),
                kind: MediaKind::Image,
            })
            .collect();

        let make_input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1200.0, 800.0),
            )),
            ..Default::default()
        };

        let mut app = KotoViewApp::new(None);
        app.workspace = Some(Workspace::Local(LocalWorkspace::new(PathBuf::from(
            "nonexistent_layout_test_dir",
        ))));
        app.view_mode = ViewMode::Flat;
        app.flat_entries = entries;

        let run_frame = |app: &mut KotoViewApp, scroll_y: f32| -> (f32, f32) {
            let mut grid_top = 0.0;
            let mut content_height = 0.0;
            let mut out = ctx.run_ui(make_input(), |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    app.show_top_bar(ui);
                    ui.separator();
                    grid_top = ui.cursor().top();
                    let displayed = app.flat_entries.clone();
                    let scroll_bar_reserve = if ui.spacing().scroll.floating {
                        0.0
                    } else {
                        ui.spacing().scroll.allocated_width()
                    };
                    let content_width = (ui.available_width() - scroll_bar_reserve).max(ITEM_WIDTH);
                    let columns = (((content_width + GRID_GAP) / (ITEM_WIDTH + GRID_GAP)).floor()
                        as usize)
                        .max(1);
                    let total_rows = displayed.len().div_ceil(columns);
                    ui.scope(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(GRID_GAP, GRID_GAP);
                        let scroll_out = egui::ScrollArea::vertical()
                            .id_salt("layout_test")
                            .vertical_scroll_offset(scroll_y)
                            .auto_shrink([false, false])
                            .show_rows(ui, CELL_HEIGHT, total_rows, |ui, row_range| {
                                for row in row_range {
                                    ui.horizontal(|ui| {
                                        for col in 0..columns {
                                            let idx = row * columns + col;
                                            let Some(entry) = displayed.get(idx) else {
                                                break;
                                            };
                                            let _ = show_cell(
                                                ui,
                                                &ctx,
                                                entry,
                                                "test",
                                                &ThumbSource::Local {
                                                    root: PathBuf::from("nonexistent"),
                                                },
                                                &app.thumbnails,
                                            );
                                        }
                                    });
                                }
                            });
                        content_height = scroll_out.content_size.y;
                    });
                });
            });
            out.textures_delta.clear();
            (grid_top, content_height)
        };

        // 1. Top bar idle vs generating vs paused must not move grid_top by even 0.01px.
        app.gen_disabled = false;
        app.thumbnails.set_paused(false);
        app.visible_pending_thumbs = 0;
        let (top_idle, h0) = run_frame(&mut app, 0.0);

        app.visible_pending_thumbs = 12;
        let (top_loading, h1) = run_frame(&mut app, 0.0);

        app.thumbnails.set_paused(true);
        let (top_paused, h2) = run_frame(&mut app, 0.0);

        assert!(
            (top_idle - top_loading).abs() < 0.01,
            "grid_top shifted between idle ({top_idle}) and loading ({top_loading})"
        );
        assert!(
            (top_idle - top_paused).abs() < 0.01,
            "grid_top shifted between idle ({top_idle}) and paused ({top_paused})"
        );

        // 2. Content height must stay identical at different scroll offsets (zero drift).
        app.gen_disabled = true;
        let (_, h_mid) = run_frame(&mut app, 500.0);
        let (_, h_end) = run_frame(&mut app, 2000.0);
        assert!(
            (h0 - h1).abs() < 0.01 && (h0 - h2).abs() < 0.01,
            "content_height drifted across status changes: {h0}, {h1}, {h2}"
        );
        assert!(
            (h0 - h_mid).abs() < 0.01 && (h0 - h_end).abs() < 0.01,
            "content_height drifted across scroll positions: top={h0}, mid={h_mid}, end={h_end}"
        );
    }

    #[test]
    fn grid_cells_preserve_margins_and_paint_thumbnails() {
        let ctx = egui::Context::default();
        crate::fonts::setup(&ctx);

        // Create a real temporary workspace with two real PNG images inside a subfolder.
        let base = std::env::temp_dir().join(format!(
            "kotoview_render_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sub = base.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let img_wide = image::RgbaImage::from_pixel(64, 32, image::Rgba([255, 0, 0, 255]));
        let img_tall = image::RgbaImage::from_pixel(32, 64, image::Rgba([0, 255, 0, 255]));
        img_wide.save(sub.join("a.png")).unwrap();
        img_tall.save(sub.join("b.png")).unwrap();
        img_wide.save(sub.join("c.png")).unwrap();

        let mut app = KotoViewApp::new(None);
        app.open_root(base.clone());
        app.open_dir("sub".to_string());
        app.toggle_view_mode();
        app.flat_entries.sort_by(|x, y| x.name.cmp(&y.name));
        assert_eq!(app.flat_entries.len(), 3);

        // Width ~400px fits 2 columns (160 + 12 + 160 = 332), putting "c.png" on row 2.
        let make_input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(400.0, 600.0),
            )),
            ..Default::default()
        };

        // Frame 1: dispatches thumbnail requests.
        let mut out = ctx.run_ui(make_input(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                app.show_top_bar(ui);
                ui.separator();
                app.show_grid(ui, &ctx);
            });
        });
        out.textures_delta.clear();

        // Wait for all thumbnails to load into cache.
        let mode_key = app.workspace.as_ref().unwrap().mode_key();
        let keys: Vec<String> = app
            .flat_entries
            .iter()
            .map(|e| format!("{mode_key}::{}", e.path))
            .collect();
        for _ in 0..200 {
            if keys.iter().all(|k| app.thumbnails.get(k).is_some()) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        for k in &keys {
            assert!(app.thumbnails.get(k).is_some(), "thumb {k} failed to load");
        }

        // Frame 2: verify cell bounds, margins, and draw order (image after black bg).
        let mut out = ctx.run_ui(make_input(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                app.show_top_bar(ui);
                ui.separator();
                app.show_grid(ui, &ctx);
            });
        });
        out.textures_delta.clear();

        let tex_ids: Vec<egui::TextureId> = keys
            .iter()
            .map(|k| app.thumbnails.get(k).unwrap().id())
            .collect();

        let mut flat_shapes = Vec::new();
        fn flatten(shape: &egui::Shape, out: &mut Vec<egui::Shape>) {
            match shape {
                egui::Shape::Vec(v) => {
                    for s in v {
                        flatten(s, out);
                    }
                }
                other => out.push(other.clone()),
            }
        }
        for cs in &out.shapes {
            flatten(&cs.shape, &mut flat_shapes);
        }

        let find_tex = |target: egui::TextureId| -> (usize, egui::Rect) {
            let matches: Vec<(usize, egui::Rect)> = flat_shapes
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s {
                    egui::Shape::Rect(r) if r.fill_texture_id() == target => Some((i, r.rect)),
                    egui::Shape::Mesh(m) if m.texture_id == target => Some((i, m.calc_bounds())),
                    _ => None,
                })
                .collect();
            assert_eq!(matches.len(), 1, "expected texture {target:?} painted once");
            matches[0]
        };

        let (ia, ra) = find_tex(tex_ids[0]); // row 0, col 0 (64x32 -> 160x80 centered in 160x120)
        let (ib, rb) = find_tex(tex_ids[1]); // row 0, col 1 (32x64 -> 60x120 centered in 160x120)
        let (ic, rc) = find_tex(tex_ids[2]); // row 1, col 0 (64x32 -> 160x80 centered in 160x120)

        // Cell centers should be separated by ITEM_WIDTH + GRID_GAP horizontally
        // and CELL_HEIGHT + GRID_GAP vertically, with no overlap.
        assert!(
            ((rb.center().x - ra.center().x) - (ITEM_WIDTH + GRID_GAP)).abs() < 0.5,
            "horizontal center pitch mismatch: ra={ra:?}, rb={rb:?}"
        );
        assert!(
            (rb.center().y - ra.center().y).abs() < 0.5,
            "same-row vertical centers mismatch: ra={ra:?}, rb={rb:?}"
        );
        assert!(
            ((rc.center().y - ra.center().y) - (CELL_HEIGHT + GRID_GAP)).abs() < 0.5,
            "vertical center pitch mismatch: ra={ra:?}, rc={rc:?}"
        );
        assert!(
            (rc.center().x - ra.center().x).abs() < 0.5,
            "same-column horizontal centers mismatch: ra={ra:?}, rc={rc:?}"
        );

        // No black background rectangle drawn after any thumbnail image should overlap it.
        for (idx, img_rect) in [(ia, ra), (ib, rb), (ic, rc)] {
            for (j, s) in flat_shapes.iter().enumerate().skip(idx + 1) {
                if let egui::Shape::Rect(r) = s {
                    if r.fill == egui::Color32::BLACK {
                        assert!(
                            !r.rect.intersects(img_rect),
                            "black rect at {j} ({:?}) overlapped image at {idx} ({img_rect:?})",
                            r.rect
                        );
                    }
                }
            }
        }

        let _ = std::fs::remove_dir_all(&base);
    }
}
