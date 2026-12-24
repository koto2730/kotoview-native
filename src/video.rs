use serde::Deserialize;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: Option<f64>,
    pub has_audio: bool,
}

/// Applies platform-specific flags (e.g. hiding the console window on Windows)
/// to background media subprocesses like `ffmpeg` and `ffprobe`.
pub fn configure_command(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

pub fn open_with_default_app(path: &Path) -> Result<(), String> {
    open::that(path).map_err(|e| e.to_string())
}

pub fn open_in_browser(path: &Path) -> Result<(), String> {
    let url = path_to_file_url(path)?;
    webbrowser::open(&url).map_err(|e| e.to_string())
}

/// Returns whether mainstream browsers (Chrome/Edge/Firefox) can generally play
/// this video container natively via `file://`. Containers like AVI and MKV are
/// not supported by Chrome and typically trigger a download or fail to play.
pub fn is_browser_supported(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4" | "webm" | "mov" | "m4v" | "ogv"
    )
}

/// Opens the file in VLC, which tolerates many files (broken/missing index or
/// metadata) that the OS default player or the browser refuse to play.
pub fn open_in_vlc(path: &Path) -> Result<(), String> {
    let mut candidates: Vec<std::path::PathBuf> = vec!["vlc".into()];
    #[cfg(windows)]
    for var in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(base) = std::env::var_os(var) {
            candidates.push(Path::new(&base).join("VideoLAN").join("VLC").join("vlc.exe"));
        }
    }
    #[cfg(target_os = "macos")]
    candidates.push("/Applications/VLC.app/Contents/MacOS/VLC".into());

    for exe in &candidates {
        if std::process::Command::new(exe).arg(path).spawn().is_ok() {
            return Ok(());
        }
    }
    Err("VLC が見つかりません。VLC をインストールするか PATH に追加してください".to_string())
}

/// Extracts a single thumbnail frame (as JPEG bytes) from a video file using ffmpeg CLI.
///
/// Videos with broken/missing metadata (e.g. truncated mp4 without a usable
/// index) often make the fast path (`-ss` before `-i`) fail, so try several
/// increasingly tolerant strategies before giving up.
pub fn extract_frame_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let path_str = path.to_str().ok_or("Invalid path")?;

    // Flags that make ffmpeg more forgiving of damaged containers/streams.
    let tolerant: &[&str] = &[
        "-err_detect",
        "ignore_err",
        "-fflags",
        "+genpts+discardcorrupt+igndts",
        "-analyzeduration",
        "100M",
        "-probesize",
        "100M",
    ];

    // (flags before -i, flags after -i)
    let attempts: [(Vec<&str>, Vec<&str>); 4] = [
        // 1. Fast seek (original behaviour).
        (vec!["-ss", "00:00:01"], vec![]),
        // 2. Tolerant, fast seek.
        ([&["-ss", "00:00:01"][..], tolerant].concat(), vec![]),
        // 3. Tolerant, decode-and-skip to 1s (works without a seek index).
        (tolerant.to_vec(), vec!["-ss", "00:00:01"]),
        // 4. Tolerant, first decodable frame (very short/broken files).
        (tolerant.to_vec(), vec![]),
    ];

    let mut last_err = String::new();
    for (pre, post) in &attempts {
        match run_ffmpeg_frame(path_str, pre, post) {
            Ok(bytes) => return Ok(bytes),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

fn run_ffmpeg_frame(path: &str, pre: &[&str], post: &[&str]) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin"]);
    cmd.args(pre);
    cmd.args(["-i", path]);
    cmd.args(post);
    cmd.args([
        "-an",
        "-sn",
        "-frames:v",
        "1",
        "-vf",
        "format=yuvj420p",
        "-f",
        "image2",
        "-c:v",
        "mjpeg",
        "pipe:1",
    ]);
    cmd.stdin(Stdio::null());
    configure_command(&mut cmd);

    let output = cmd
        .output()
        .map_err(|e| format!("ffmpeg execution failed: {e}"))?;
    if !output.stdout.is_empty() {
        // Even with a non-zero exit (e.g. trailing corruption), a produced
        // frame is good enough for a thumbnail.
        Ok(output.stdout)
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("ffmpeg produced no frame: {}", stderr.trim()))
    }
}

/// Probes basic video metadata (resolution, FPS, duration, presence of audio).
/// Tries `ffprobe` first and falls back to parsing `ffmpeg -i` stderr when
/// `ffprobe` is not installed alongside `ffmpeg`.
pub fn probe_video(path: &Path) -> Result<VideoInfo, String> {
    if let Ok(info) = probe_with_ffprobe(path) {
        return Ok(info);
    }
    probe_with_ffmpeg_stderr(path)
}

#[derive(Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    duration: Option<String>,
    tags: Option<FfprobeTags>,
    #[serde(default)]
    side_data_list: Vec<FfprobeSideData>,
}

#[derive(Deserialize)]
struct FfprobeTags {
    rotate: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeSideData {
    rotation: Option<serde_json::Value>,
}

fn probe_with_ffprobe(path: &Path) -> Result<VideoInfo, String> {
    let mut cmd = Command::new("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
    ])
    .arg(path)
    .stdin(Stdio::null());
    configure_command(&mut cmd);

    let output = cmd
        .output()
        .map_err(|e| format!("ffprobe execution failed: {e}"))?;
    if !output.status.success() {
        return Err("ffprobe exited with non-zero status".to_string());
    }
    parse_ffprobe_json(&output.stdout)
}

fn parse_ffprobe_json(bytes: &[u8]) -> Result<VideoInfo, String> {
    let parsed: FfprobeOutput =
        serde_json::from_slice(bytes).map_err(|e| format!("ffprobe JSON parse failed: {e}"))?;

    let video_stream = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("video"))
        .ok_or_else(|| "動画ストリームが見つかりませんでした".to_string())?;

    let has_audio = parsed
        .streams
        .iter()
        .any(|s| s.codec_type.as_deref() == Some("audio"));

    let mut width = video_stream.width.unwrap_or(640);
    let mut height = video_stream.height.unwrap_or(360);

    let rotated_90 = stream_rotation_degrees(video_stream)
        .map(|deg| deg.rem_euclid(180) == 90)
        .unwrap_or(false);
    if rotated_90 {
        std::mem::swap(&mut width, &mut height);
    }

    let fps = video_stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_rate_fraction)
        .or_else(|| {
            video_stream
                .r_frame_rate
                .as_deref()
                .and_then(parse_rate_fraction)
        })
        .unwrap_or(30.0)
        .clamp(1.0, 60.0);

    let duration = parsed
        .format
        .as_ref()
        .and_then(|f| f.duration.as_deref())
        .and_then(parse_positive_f64)
        .or_else(|| {
            video_stream
                .duration
                .as_deref()
                .and_then(parse_positive_f64)
        });

    Ok(VideoInfo {
        width: width.max(1),
        height: height.max(1),
        fps,
        duration,
        has_audio,
    })
}

fn stream_rotation_degrees(stream: &FfprobeStream) -> Option<i32> {
    if let Some(rot) = stream
        .tags
        .as_ref()
        .and_then(|t| t.rotate.as_deref())
        .and_then(|s| s.trim().parse::<f64>().ok())
    {
        return Some(rot.round() as i32);
    }
    for sd in &stream.side_data_list {
        if let Some(val) = &sd.rotation {
            if let Some(n) = val.as_i64() {
                return Some(n as i32);
            }
            if let Some(n) = val.as_f64() {
                return Some(n.round() as i32);
            }
            if let Some(s) = val.as_str().and_then(|s| s.trim().parse::<f64>().ok()) {
                return Some(s.round() as i32);
            }
        }
    }
    None
}

fn probe_with_ffmpeg_stderr(path: &Path) -> Result<VideoInfo, String> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-i"])
        .arg(path)
        .stdin(Stdio::null());
    configure_command(&mut cmd);

    let output = cmd.output().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            "インライン再生には ffmpeg が必要です（PATH に ffmpeg が見つかりません）".to_string()
        } else {
            format!("ffmpeg の起動に失敗しました: {e}")
        }
    })?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    parse_ffmpeg_stderr(&stderr)
}

fn parse_ffmpeg_stderr(stderr: &str) -> Result<VideoInfo, String> {
    let mut width = None;
    let mut height = None;
    let mut fps = None;
    let mut duration = None;
    let mut has_video = false;
    let mut has_audio = false;

    for line in stderr.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Duration:")
            && let Some(tok) = rest.split(',').next()
        {
            duration = parse_hms_duration(tok.trim());
        }
        if trimmed.starts_with("Stream #") {
            if trimmed.contains("Video:") {
                has_video = true;
                for part in trimmed.split(',') {
                    let p = part.trim();
                    if width.is_none()
                        && let Some((w, h)) = parse_dimensions_token(p)
                    {
                        width = Some(w);
                        height = Some(h);
                    }
                    if fps.is_none()
                        && let Some(num) = p.strip_suffix(" fps")
                    {
                        fps = parse_positive_f64(num.trim());
                    }
                }
                if fps.is_none() {
                    for part in trimmed.split(',') {
                        let p = part.trim();
                        if let Some(num) = p.strip_suffix(" tbr") {
                            fps = parse_positive_f64(num.trim());
                            break;
                        }
                    }
                }
            } else if trimmed.contains("Audio:") {
                has_audio = true;
            }
        }
    }

    if !has_video {
        return Err("動画ストリームを読み込めませんでした".to_string());
    }

    Ok(VideoInfo {
        width: width.unwrap_or(640).max(1),
        height: height.unwrap_or(360).max(1),
        fps: fps.unwrap_or(30.0).clamp(1.0, 60.0),
        duration,
        has_audio,
    })
}

fn parse_rate_fraction(s: &str) -> Option<f64> {
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.trim().parse().ok()?;
        let d: f64 = den.trim().parse().ok()?;
        if n > 0.0 && d > 0.0 && n.is_finite() && d.is_finite() {
            let val = n / d;
            if val.is_finite() && val > 0.0 {
                return Some(val);
            }
        }
        None
    } else {
        parse_positive_f64(s)
    }
}

fn parse_positive_f64(s: &str) -> Option<f64> {
    let v: f64 = s.trim().parse().ok()?;
    if v.is_finite() && v > 0.0 {
        Some(v)
    } else {
        None
    }
}

fn parse_hms_duration(s: &str) -> Option<f64> {
    let mut parts = s.split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let sec: f64 = parts.next()?.parse().ok()?;
    let total = h * 3600.0 + m * 60.0 + sec;
    if total.is_finite() && total > 0.0 {
        Some(total)
    } else {
        None
    }
}

fn parse_dimensions_token(token: &str) -> Option<(u32, u32)> {
    // Handles tokens like "1280x720" or "640x480 [SAR 1:1 DAR 4:3]"
    let first = token.split_whitespace().next()?;
    let (w_str, h_str) = first.split_once('x')?;
    let w: u32 = w_str.parse().ok()?;
    let h: u32 = h_str.parse().ok()?;
    if w >= 16 && h >= 16 {
        Some((w, h))
    } else {
        None
    }
}

fn path_to_file_url(path: &Path) -> Result<String, String> {
    let absolute = path
        .canonicalize()
        .map_err(|e| e.to_string())?
        .to_string_lossy()
        .replace('\\', "/");
    let absolute = absolute.strip_prefix("//?/").unwrap_or(&absolute);
    if absolute.starts_with('/') {
        Ok(format!("file://{absolute}"))
    } else {
        Ok(format!("file:///{absolute}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_support_classification() {
        assert!(is_browser_supported(Path::new("clip.mp4")));
        assert!(is_browser_supported(Path::new("CLIP.WEBM")));
        assert!(is_browser_supported(Path::new("movie.mov")));
        assert!(!is_browser_supported(Path::new("sample.avi")));
        assert!(!is_browser_supported(Path::new("SAMPLE.AVI")));
        assert!(!is_browser_supported(Path::new("movie.mkv")));
    }

    #[test]
    fn parse_ffprobe_avi_sample() {
        let json = br#"{
            "streams": [
                {
                    "codec_type": "video",
                    "width": 640,
                    "height": 480,
                    "avg_frame_rate": "30000/1001",
                    "r_frame_rate": "30000/1001"
                },
                {
                    "codec_type": "audio"
                }
            ],
            "format": {
                "duration": "125.432"
            }
        }"#;
        let info = parse_ffprobe_json(json).unwrap();
        assert_eq!(info.width, 640);
        assert_eq!(info.height, 480);
        assert!((info.fps - 29.97002997).abs() < 0.001);
        assert!((info.duration.unwrap() - 125.432).abs() < 0.001);
        assert!(info.has_audio);
    }

    #[test]
    fn parse_ffprobe_rotated_video() {
        let json = br#"{
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "60/1",
                    "side_data_list": [{ "rotation": -90 }]
                }
            ],
            "format": { "duration": "10.0" }
        }"#;
        let info = parse_ffprobe_json(json).unwrap();
        assert_eq!(info.width, 1080);
        assert_eq!(info.height, 1920);
        assert_eq!(info.fps, 60.0);
        assert!(!info.has_audio);
    }

    #[test]
    fn parse_ffmpeg_stderr_avi_sample() {
        let stderr = r#"
Input #0, avi, from 'test.avi':
  Duration: 00:02:05.50, start: 0.000000, bitrate: 1500 kb/s
  Stream #0:0: Video: mpeg4 (Simple Profile) (XVID / 0x44495658), yuv420p, 720x480 [SAR 1:1 DAR 3:2], 23.98 fps, 23.98 tbr, 23.98 tbn
  Stream #0:1: Audio: mp3 (U[0][0][0] / 0x0055), 44100 Hz, stereo, fltp, 128 kb/s
"#;
        let info = parse_ffmpeg_stderr(stderr).unwrap();
        assert_eq!(info.width, 720);
        assert_eq!(info.height, 480);
        assert!((info.fps - 23.98).abs() < 0.01);
        assert!((info.duration.unwrap() - 125.5).abs() < 0.01);
        assert!(info.has_audio);
    }
}
