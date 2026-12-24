use crate::audio::{AudioSink, CHANNELS, SAMPLE_RATE};
use crate::video::{self, VideoInfo};
use egui::{ColorImage, TextureHandle, TextureOptions};
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const MAX_QUEUED_FRAMES: usize = 8;
const MAX_VIDEO_WIDTH: u32 = 1280;
const MAX_VIDEO_HEIGHT: u32 = 720;
/// Stereo frames per audio read chunk (~23 ms at 44.1 kHz).
const AUDIO_CHUNK_FRAMES: usize = 1024;

pub enum VideoSource {
    LocalPath(PathBuf),
    /// Extracts/prepares a local path on a background thread (used for ZIP entries
    /// so opening large archived videos never freezes the UI thread).
    Deferred(Box<dyn FnOnce() -> Result<PathBuf, String> + Send>),
}

struct DecodedFrame {
    pts: f64,
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

struct FrameQueue {
    frames: VecDeque<DecodedFrame>,
    eof: bool,
    error: Option<String>,
}

struct PlaybackClock {
    /// Current playback timestamp (seconds) when paused, or base timestamp at `anchor` when playing.
    base_pos: f64,
    anchor: Option<Instant>,
    audio_active: bool,
    audio_pos: f64,
    audio_updated_at: Option<Instant>,
}

impl PlaybackClock {
    fn new(start_sec: f64) -> Self {
        Self {
            base_pos: start_sec,
            anchor: None,
            audio_active: false,
            audio_pos: start_sec,
            audio_updated_at: None,
        }
    }

    fn current_pos(&self) -> f64 {
        let Some(anchor) = self.anchor else {
            return self.base_pos;
        };
        if self.audio_active
            && let Some(updated) = self.audio_updated_at
        {
            return (self.audio_pos + updated.elapsed().as_secs_f64()).max(0.0);
        }
        (self.base_pos + anchor.elapsed().as_secs_f64()).max(0.0)
    }

    fn start(&mut self) {
        if self.anchor.is_none() {
            let now = Instant::now();
            self.anchor = Some(now);
            if self.audio_active {
                self.audio_pos = self.base_pos;
                self.audio_updated_at = Some(now);
            }
        }
    }

    fn pause(&mut self) -> f64 {
        let pos = self.current_pos();
        self.base_pos = pos;
        self.anchor = None;
        self.audio_updated_at = None;
        pos
    }
}

struct PlaybackSession {
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    pause_cv: Arc<(Mutex<()>, Condvar)>,
    frame_queue: Arc<(Mutex<FrameQueue>, Condvar)>,
    clock: Arc<Mutex<PlaybackClock>>,
    video_child: Arc<Mutex<Option<Child>>>,
    audio_child: Arc<Mutex<Option<Child>>>,
}

impl PlaybackSession {
    fn start(
        ctx: egui::Context,
        path: PathBuf,
        info: VideoInfo,
        start_sec: f64,
        volume_bits: Arc<AtomicU32>,
        start_paused: bool,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(start_paused));
        let video_ready = Arc::new(AtomicBool::new(false));
        let pause_cv = Arc::new((Mutex::new(()), Condvar::new()));
        let frame_queue = Arc::new((
            Mutex::new(FrameQueue {
                frames: VecDeque::with_capacity(MAX_QUEUED_FRAMES),
                eof: false,
                error: None,
            }),
            Condvar::new(),
        ));
        let clock = Arc::new(Mutex::new(PlaybackClock::new(start_sec)));
        let video_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let audio_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));

        // Spawn video decoding thread
        {
            let stop = stop.clone();
            let video_ready = video_ready.clone();
            let pause_cv = pause_cv.clone();
            let frame_queue = frame_queue.clone();
            let video_child = video_child.clone();
            let path = path.clone();
            let fps = info.fps;
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                run_video_decoder(
                    path,
                    fps,
                    start_sec,
                    stop,
                    video_ready,
                    pause_cv,
                    frame_queue,
                    video_child,
                    ctx,
                );
            });
        }

        // Spawn audio decoding & output thread if the file has an audio stream
        if info.has_audio {
            let stop = stop.clone();
            let paused = paused.clone();
            let video_ready = video_ready.clone();
            let pause_cv = pause_cv.clone();
            let clock = clock.clone();
            let audio_child = audio_child.clone();
            std::thread::spawn(move || {
                run_audio_decoder(
                    path,
                    start_sec,
                    stop,
                    paused,
                    video_ready,
                    pause_cv,
                    clock,
                    volume_bits,
                    audio_child,
                );
            });
        }

        Self {
            stop,
            paused,
            pause_cv,
            frame_queue,
            clock,
            video_child,
            audio_child,
        }
    }

    fn set_paused(&self, value: bool) {
        let prev = self.paused.swap(value, Ordering::SeqCst);
        if prev == value {
            return;
        }
        {
            let mut clk = self.clock.lock().unwrap();
            if value {
                clk.pause();
            } else {
                clk.start();
            }
        }
        let (_lock, cv) = &*self.pause_cv;
        cv.notify_all();
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        {
            let (_lock, cv) = &*self.pause_cv;
            cv.notify_all();
        }
        {
            let (_lock, cv) = &*self.frame_queue;
            cv.notify_all();
        }
        kill_child(&self.video_child);
        kill_child(&self.audio_child);
    }
}

impl Drop for PlaybackSession {
    fn drop(&mut self) {
        self.stop();
    }
}

fn kill_child(slot: &Arc<Mutex<Option<Child>>>) {
    if let Some(mut child) = slot.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

enum PrepareResult {
    Ready { path: PathBuf, info: VideoInfo },
    Failed(String),
}

pub struct InlineVideoPlayer {
    key: String,
    ctx: egui::Context,
    prepare_slot: Arc<Mutex<Option<PrepareResult>>>,
    prepare_cancelled: Arc<AtomicBool>,
    resolved_path: Option<PathBuf>,
    info: Option<VideoInfo>,
    error: Option<String>,
    session: Option<PlaybackSession>,
    texture: Option<TextureHandle>,
    has_first_frame: bool,
    need_preview_frame: bool,
    playing: bool,
    finished: bool,
    loop_enabled: bool,
    volume: f32,
    muted: bool,
    volume_bits: Arc<AtomicU32>,
    current_pos: f64,
}

impl InlineVideoPlayer {
    pub fn open(ctx: &egui::Context, key: String, source: VideoSource) -> Self {
        let prepare_slot = Arc::new(Mutex::new(None));
        let prepare_cancelled = Arc::new(AtomicBool::new(false));
        let volume = 1.0_f32;
        let volume_bits = Arc::new(AtomicU32::new(volume.to_bits()));

        let slot_bg = prepare_slot.clone();
        let cancelled_bg = prepare_cancelled.clone();
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let result = match source {
                VideoSource::LocalPath(p) => Ok(p),
                VideoSource::Deferred(f) => f(),
            }
            .and_then(|path| {
                if cancelled_bg.load(Ordering::SeqCst) {
                    return Err("cancelled".to_string());
                }
                let info = video::probe_video(&path)?;
                Ok((path, info))
            });

            if !cancelled_bg.load(Ordering::SeqCst) {
                let outcome = match result {
                    Ok((path, info)) => PrepareResult::Ready { path, info },
                    Err(e) => PrepareResult::Failed(e),
                };
                *slot_bg.lock().unwrap() = Some(outcome);
                ctx_bg.request_repaint();
            }
        });

        Self {
            key,
            ctx: ctx.clone(),
            prepare_slot,
            prepare_cancelled,
            resolved_path: None,
            info: None,
            error: None,
            session: None,
            texture: None,
            has_first_frame: false,
            need_preview_frame: true,
            playing: true,
            finished: false,
            loop_enabled: false,
            volume,
            muted: false,
            volume_bits,
            current_pos: 0.0,
        }
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub fn info(&self) -> Option<&VideoInfo> {
        self.info.as_ref()
    }

    pub fn is_playing(&self) -> bool {
        self.playing && !self.finished && self.error.is_none()
    }

    pub fn duration(&self) -> Option<f64> {
        self.info.as_ref().and_then(|i| i.duration)
    }

    pub fn current_pos(&self) -> f64 {
        self.current_pos
    }

    pub fn has_audio(&self) -> bool {
        self.info.as_ref().map(|i| i.has_audio).unwrap_or(false)
    }

    pub fn volume(&self) -> f32 {
        self.volume
    }

    pub fn is_muted(&self) -> bool {
        self.muted
    }

    pub fn loop_enabled(&self) -> bool {
        self.loop_enabled
    }

    pub fn set_loop_enabled(&mut self, enabled: bool) {
        self.loop_enabled = enabled;
    }

    pub fn set_volume(&mut self, vol: f32) {
        self.volume = vol.clamp(0.0, 1.0);
        if self.volume > 0.0 {
            self.muted = false;
        }
        self.sync_volume_atomic();
    }

    pub fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        self.sync_volume_atomic();
    }

    fn sync_volume_atomic(&self) {
        let effective = if self.muted { 0.0_f32 } else { self.volume };
        self.volume_bits.store(effective.to_bits(), Ordering::Relaxed);
    }

    pub fn texture(&self) -> Option<&TextureHandle> {
        self.texture.as_ref()
    }

    pub fn toggle_play_pause(&mut self) {
        if self.error.is_some() {
            return;
        }
        if self.finished {
            self.seek_to(0.0, true);
            return;
        }
        let next = !self.playing;
        self.set_playing(next);
    }

    pub fn set_playing(&mut self, play: bool) {
        if self.error.is_some() {
            return;
        }
        if play && self.finished {
            self.seek_to(0.0, true);
            return;
        }
        self.playing = play;
        if let Some(session) = &self.session {
            session.set_paused(!play);
        }
        if play {
            self.ctx.request_repaint();
        }
    }

    pub fn seek_relative(&mut self, delta_sec: f64) {
        let target = (self.current_pos + delta_sec).max(0.0);
        let clamped = match self.duration() {
            Some(dur) => target.min((dur - 0.1).max(0.0)),
            None => target,
        };
        let keep_playing = self.playing || self.finished;
        self.seek_to(clamped, keep_playing);
    }

    pub fn seek_to(&mut self, target_sec: f64, play_after: bool) {
        let (Some(path), Some(info)) = (self.resolved_path.clone(), self.info.clone()) else {
            return;
        };
        let target = target_sec.max(0.0);
        let target = match info.duration {
            Some(dur) => target.min(dur),
            None => target,
        };
        self.session = None;
        self.current_pos = target;
        self.need_preview_frame = true;
        self.finished = false;
        self.playing = play_after;
        self.error = None;
        let session = PlaybackSession::start(
            self.ctx.clone(),
            path,
            info,
            target,
            self.volume_bits.clone(),
            !play_after,
        );
        self.session = Some(session);
        self.ctx.request_repaint();
    }

    /// Advances playback state for the current UI frame, uploads any newly due
    /// video frame to the GPU texture, and schedules the next repaint while playing.
    pub fn update(&mut self) {
        // 1. Check if background preparation (extract + probe) has completed.
        if self.session.is_none() && self.error.is_none() {
            let ready = self.prepare_slot.lock().unwrap().take();
            match ready {
                Some(PrepareResult::Ready { path, info }) => {
                    self.resolved_path = Some(path.clone());
                    self.info = Some(info.clone());
                    let session = PlaybackSession::start(
                        self.ctx.clone(),
                        path,
                        info,
                        0.0,
                        self.volume_bits.clone(),
                        !self.playing,
                    );
                    self.session = Some(session);
                }
                Some(PrepareResult::Failed(e)) => {
                    self.error = Some(e);
                    self.playing = false;
                    return;
                }
                None => {
                    self.ctx.request_repaint_after(Duration::from_millis(33));
                    return;
                }
            }
        }

        // 2. Pull any due frame from the active session.
        let mut frame_to_upload: Option<DecodedFrame> = None;
        let mut hit_eof = false;
        let mut session_error: Option<String> = None;

        if let Some(session) = &self.session {
            let (lock, cv) = &*session.frame_queue;
            let mut q = lock.lock().unwrap();

            if let Some(err) = q.error.take() {
                session_error = Some(err);
            } else if self.need_preview_frame {
                // Show the first frame after open/seek immediately and start the
                // playback clock once video is ready to render.
                if let Some(first) = q.frames.pop_front() {
                    self.current_pos = first.pts;
                    frame_to_upload = Some(first);
                    self.need_preview_frame = false;
                    if self.playing {
                        let mut clk = session.clock.lock().unwrap();
                        clk.start();
                    }
                    cv.notify_one();
                } else if q.eof {
                    hit_eof = true;
                }
            } else if self.playing {
                // Ensure clock is started if we resumed.
                {
                    let mut clk = session.clock.lock().unwrap();
                    if clk.anchor.is_none() {
                        clk.start();
                    }
                }
                let clock_pos = {
                    let clk = session.clock.lock().unwrap();
                    clk.current_pos()
                };
                self.current_pos = match self.duration() {
                    Some(dur) => clock_pos.min(dur),
                    None => clock_pos,
                };

                // Pop all frames whose PTS is at or behind the current clock; keep the latest one.
                let mut popped = false;
                while let Some(front) = q.frames.front() {
                    if front.pts <= clock_pos + 0.005 {
                        frame_to_upload = q.frames.pop_front();
                        popped = true;
                    } else {
                        break;
                    }
                }
                if popped {
                    cv.notify_one();
                } else if q.frames.is_empty() && q.eof {
                    hit_eof = true;
                }
            }
        }

        if let Some(err) = session_error {
            self.error = Some(err);
            self.playing = false;
            self.session = None;
            return;
        }

        if let Some(frame) = frame_to_upload {
            let color_image = ColorImage::from_rgb(
                [frame.width as usize, frame.height as usize],
                &frame.rgb,
            );
            match &mut self.texture {
                Some(tex) => tex.set(color_image, TextureOptions::LINEAR),
                None => {
                    let handle = self.ctx.load_texture(
                        format!("inline-video::{}", self.key),
                        color_image,
                        TextureOptions::LINEAR,
                    );
                    self.texture = Some(handle);
                }
            }
            self.has_first_frame = true;
        }

        if hit_eof {
            if self.loop_enabled && self.has_first_frame {
                self.seek_to(0.0, true);
            } else {
                self.finished = true;
                self.playing = false;
                if let Some(dur) = self.duration() {
                    self.current_pos = dur;
                }
            }
            return;
        }

        // Schedule next repaint only while actively playing or awaiting an initial/seek frame.
        if self.playing || self.need_preview_frame {
            let interval_ms = self
                .info
                .as_ref()
                .map(|i| (1000.0 / (i.fps * 2.0)).clamp(8.0, 20.0) as u64)
                .unwrap_or(16);
            self.ctx
                .request_repaint_after(Duration::from_millis(interval_ms));
        }
    }
}

impl Drop for InlineVideoPlayer {
    fn drop(&mut self) {
        self.prepare_cancelled.store(true, Ordering::SeqCst);
        self.session = None;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_video_decoder(
    path: PathBuf,
    fps: f64,
    start_sec: f64,
    stop: Arc<AtomicBool>,
    video_ready: Arc<AtomicBool>,
    pause_cv: Arc<(Mutex<()>, Condvar)>,
    frame_queue: Arc<(Mutex<FrameQueue>, Condvar)>,
    video_child: Arc<Mutex<Option<Child>>>,
    ctx: egui::Context,
) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if start_sec > 0.01 {
        cmd.args(["-ss", &format!("{start_sec:.3}")]);
    }
    cmd.arg("-i").arg(&path);
    cmd.args(["-an", "-sn", "-dn"]);
    let vf = format!(
        "fps={fps:.4},scale=iw*sar:ih,setsar=1,scale='min({MAX_VIDEO_WIDTH},iw)':'min({MAX_VIDEO_HEIGHT},ih)':force_original_aspect_ratio=decrease"
    );
    cmd.args(["-vf", &vf, "-f", "image2pipe", "-vcodec", "ppm", "pipe:1"]);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    video::configure_command(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = if e.kind() == io::ErrorKind::NotFound {
                "インライン再生には ffmpeg が必要です（PATH に ffmpeg が見つかりません）".to_string()
            } else {
                format!("ffmpeg の起動に失敗しました: {e}")
            };
            let (lock, cv) = &*frame_queue;
            let mut q = lock.lock().unwrap();
            q.error = Some(msg);
            q.eof = true;
            cv.notify_all();
            ctx.request_repaint();
            return;
        }
    };

    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return;
    };
    *video_child.lock().unwrap() = Some(child);

    let mut reader = BufReader::with_capacity(256 * 1024, stdout);
    let mut frame_index: u64 = 0;

    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }

        let mut rgb = Vec::new();
        match read_ppm_frame(&mut reader, &mut rgb) {
            Ok(Some((width, height))) => {
                let pts = start_sec + (frame_index as f64 / fps);
                frame_index += 1;

                let (lock, cv) = &*frame_queue;
                let mut q = lock.lock().unwrap();
                while q.frames.len() >= MAX_QUEUED_FRAMES && !stop.load(Ordering::SeqCst) {
                    q = cv.wait(q).unwrap();
                }
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let was_empty = q.frames.is_empty();
                q.frames.push_back(DecodedFrame {
                    pts,
                    width,
                    height,
                    rgb,
                });
                drop(q);
                if frame_index == 1 {
                    video_ready.store(true, Ordering::SeqCst);
                    pause_cv.1.notify_all();
                }
                if was_empty || frame_index == 1 {
                    ctx.request_repaint();
                }
            }
            Ok(None) => break,
            Err(_) => break,
        }
    }

    kill_child(&video_child);

    if !stop.load(Ordering::SeqCst) {
        if !video_ready.swap(true, Ordering::SeqCst) {
            pause_cv.1.notify_all();
        }
        let (lock, cv) = &*frame_queue;
        let mut q = lock.lock().unwrap();
        if frame_index == 0 {
            q.error = Some("動画フレームをデコードできませんでした（未対応コーデックまたは破損ファイル）".to_string());
        }
        q.eof = true;
        cv.notify_all();
        ctx.request_repaint();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_audio_decoder(
    path: PathBuf,
    start_sec: f64,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    video_ready: Arc<AtomicBool>,
    pause_cv: Arc<(Mutex<()>, Condvar)>,
    clock: Arc<Mutex<PlaybackClock>>,
    volume_bits: Arc<AtomicU32>,
    audio_child: Arc<Mutex<Option<Child>>>,
) {
    // Wait until the video decoder has produced its first frame (or stopped) so
    // audio and video begin together without audio racing ahead during seeks.
    {
        let (lock, cv) = &*pause_cv;
        let mut guard = lock.lock().unwrap();
        while !video_ready.load(Ordering::SeqCst) && !stop.load(Ordering::SeqCst) {
            guard = cv.wait(guard).unwrap();
        }
        if stop.load(Ordering::SeqCst) {
            return;
        }
    }

    let Some(mut sink) = AudioSink::open() else {
        // No audio output device available — video continues silently on wall clock.
        return;
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if start_sec > 0.01 {
        cmd.args(["-ss", &format!("{start_sec:.3}")]);
    }
    cmd.arg("-i").arg(&path);
    cmd.args([
        "-vn",
        "-sn",
        "-dn",
        "-f",
        "s16le",
        "-ac",
        &CHANNELS.to_string(),
        "-ar",
        &SAMPLE_RATE.to_string(),
        "pipe:1",
    ]);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    video::configure_command(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => return,
    };
    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return;
    };
    *audio_child.lock().unwrap() = Some(child);

    let chunk_bytes = AUDIO_CHUNK_FRAMES * CHANNELS as usize * 2;
    let mut raw_buf = vec![0u8; chunk_bytes];
    let mut sample_buf = vec![0i16; AUDIO_CHUNK_FRAMES * CHANNELS as usize];
    let mut frames_written: u64 = 0;
    let mut clock_offset = 0.0_f64;
    let latency = sink.latency_secs();

    {
        let mut clk = clock.lock().unwrap();
        clk.audio_active = true;
    }

    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }

        if paused.load(Ordering::SeqCst) {
            sink.flush();
            let (lock, cv) = &*pause_cv;
            let mut guard = lock.lock().unwrap();
            while paused.load(Ordering::SeqCst) && !stop.load(Ordering::SeqCst) {
                guard = cv.wait(guard).unwrap();
            }
            if stop.load(Ordering::SeqCst) {
                break;
            }
            // Re-anchor audio clock offset to the paused position so resuming after
            // flushing the hardware buffer never causes a timestamp jump.
            let clk = clock.lock().unwrap();
            let written_secs = frames_written as f64 / SAMPLE_RATE as f64;
            clock_offset = clk.base_pos - (start_sec + written_secs - latency);
        }

        // Read one chunk from ffmpeg's PCM pipe (tolerating short reads).
        let mut filled = 0;
        while filled < chunk_bytes {
            match stdout.read(&mut raw_buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    filled = 0;
                    break;
                }
            }
        }
        // Align down to complete stereo frames (4 bytes per frame).
        let frame_bytes = CHANNELS as usize * 2;
        filled -= filled % frame_bytes;
        if filled == 0 {
            break;
        }

        let vol = f32::from_bits(volume_bits.load(Ordering::Relaxed)).clamp(0.0, 1.0);
        let sample_count = filled / 2;
        for i in 0..sample_count {
            let s = i16::from_le_bytes([raw_buf[i * 2], raw_buf[i * 2 + 1]]);
            sample_buf[i] = if vol <= 0.0001 {
                0
            } else if (vol - 1.0).abs() < 0.0001 {
                s
            } else {
                (s as f32 * vol).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
            };
        }

        if !sink.write_i16(&sample_buf[..sample_count]) {
            break;
        }
        frames_written += (filled / frame_bytes) as u64;

        let audio_pos = (start_sec + (frames_written as f64 / SAMPLE_RATE as f64) - latency
            + clock_offset)
            .max(start_sec);
        let mut clk = clock.lock().unwrap();
        if clk.anchor.is_some() {
            clk.audio_pos = audio_pos;
            clk.audio_updated_at = Some(Instant::now());
        }
    }

    {
        let mut clk = clock.lock().unwrap();
        let pos = clk.current_pos();
        clk.base_pos = pos;
        clk.audio_active = false;
        clk.audio_updated_at = None;
        if clk.anchor.is_some() {
            clk.anchor = Some(Instant::now());
        }
    }

    kill_child(&audio_child);
}

/// Formats seconds as `MM:SS` or `H:MM:SS` for the playback timeline.
pub fn format_time(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

/// Reads a single binary PPM (P6) frame from `reader` into `rgb_out`.
/// Returns `Ok(None)` cleanly on EOF before the start of a frame.
pub fn read_ppm_frame<R: BufRead>(
    reader: &mut R,
    rgb_out: &mut Vec<u8>,
) -> io::Result<Option<(u32, u32)>> {
    let Some(magic) = read_ppm_token(reader)? else {
        return Ok(None);
    };
    if magic != "P6" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected PPM magic: {magic}"),
        ));
    }
    let width: u32 = read_ppm_token(reader)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "missing PPM width"))?
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid PPM width"))?;
    let height: u32 = read_ppm_token(reader)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "missing PPM height"))?
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid PPM height"))?;
    let maxval: u32 = read_ppm_token(reader)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "missing PPM maxval"))?
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid PPM maxval"))?;
    if width == 0 || height == 0 || maxval != 255 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported PPM parameters: {width}x{height} maxval={maxval}"),
        ));
    }

    let byte_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "PPM dimensions overflow"))?;
    rgb_out.resize(byte_len, 0);
    reader.read_exact(rgb_out)?;
    Ok(Some((width, height)))
}

/// Reads the next whitespace-delimited ASCII token from a PPM header, skipping
/// leading whitespace and `#` comment lines. Consumes exactly one terminating
/// whitespace byte so the binary pixel payload immediately after `maxval` stays
/// aligned at byte 0.
fn read_ppm_token<R: BufRead>(reader: &mut R) -> io::Result<Option<String>> {
    let mut byte = [0u8; 1];

    // Skip leading whitespace and comments.
    loop {
        match reader.read(&mut byte)? {
            0 => return Ok(None),
            _ => {
                if byte[0] == b'#' {
                    loop {
                        if reader.read(&mut byte)? == 0 || byte[0] == b'\n' {
                            break;
                        }
                    }
                } else if !byte[0].is_ascii_whitespace() {
                    break;
                }
            }
        }
    }

    let mut token = Vec::with_capacity(16);
    token.push(byte[0]);

    loop {
        match reader.read(&mut byte)? {
            0 => break,
            _ => {
                if byte[0].is_ascii_whitespace() {
                    // Consume this single delimiter byte and return.
                    break;
                }
                if byte[0] == b'#' {
                    // Comment immediately following a token: discard until newline.
                    loop {
                        if reader.read(&mut byte)? == 0 || byte[0] == b'\n' {
                            break;
                        }
                    }
                    break;
                }
                token.push(byte[0]);
            }
        }
    }

    String::from_utf8(token)
        .map(Some)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 PPM header"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parse_multiple_ppm_frames_with_comments() {
        let mut stream = Vec::new();
        stream.extend_from_slice(b"P6\n# generated by test\n2 1\n255\n");
        stream.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        stream.extend_from_slice(b"P6 1 2 255\n");
        stream.extend_from_slice(&[255, 0, 128, 1, 2, 3]);

        let mut cursor = Cursor::new(stream);
        let mut buf = Vec::new();

        let (w1, h1) = read_ppm_frame(&mut cursor, &mut buf).unwrap().unwrap();
        assert_eq!((w1, h1), (2, 1));
        assert_eq!(buf, vec![10, 20, 30, 40, 50, 60]);

        let (w2, h2) = read_ppm_frame(&mut cursor, &mut buf).unwrap().unwrap();
        assert_eq!((w2, h2), (1, 2));
        assert_eq!(buf, vec![255, 0, 128, 1, 2, 3]);

        assert!(read_ppm_frame(&mut cursor, &mut buf).unwrap().is_none());
    }

    #[test]
    fn format_time_cases() {
        assert_eq!(format_time(0.0), "00:00");
        assert_eq!(format_time(5.9), "00:05");
        assert_eq!(format_time(65.0), "01:05");
        assert_eq!(format_time(3661.2), "1:01:01");
        assert_eq!(format_time(-3.0), "00:00");
    }

    #[test]
    fn reject_malformed_or_truncated_ppm() {
        let mut buf = Vec::new();
        let mut wrong_magic = Cursor::new(b"P5\n1 1\n255\n\x00");
        assert!(read_ppm_frame(&mut wrong_magic, &mut buf).is_err());

        let mut truncated = Cursor::new(b"P6\n2 2\n255\n\x01\x02\x03");
        assert!(read_ppm_frame(&mut truncated, &mut buf).is_err());

        let mut bad_maxval = Cursor::new(b"P6\n1 1\n65535\n\x00\x00\x00\x00\x00\x00");
        assert!(read_ppm_frame(&mut bad_maxval, &mut buf).is_err());
    }

    #[test]
    fn playback_clock_pause_and_resume() {
        let mut clk = PlaybackClock::new(10.0);
        assert!((clk.current_pos() - 10.0).abs() < 1e-6);

        clk.start();
        std::thread::sleep(Duration::from_millis(25));
        let paused_at = clk.pause();
        assert!(paused_at >= 10.02);

        std::thread::sleep(Duration::from_millis(25));
        assert!((clk.current_pos() - paused_at).abs() < 1e-6);

        clk.start();
        std::thread::sleep(Duration::from_millis(25));
        assert!(clk.current_pos() >= paused_at + 0.02);
    }
}
