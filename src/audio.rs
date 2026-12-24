//! Lightweight cross-platform PCM audio sink (44.1 kHz, stereo, signed 16-bit LE)
//! with zero native `-dev` build-time dependencies:
//! - Linux: dynamically loads `libpulse-simple.so.0` (PulseAudio / PipeWire) or
//!   falls back to `libasound.so.2` (ALSA) via `libloading` at runtime.
//! - Windows: uses `winmm.dll` (`waveOut*`), built into every Windows installation.
//! - macOS: uses `AudioToolbox` (`AudioQueue*`), built into macOS.

pub const SAMPLE_RATE: u32 = 44_100;
pub const CHANNELS: u16 = 2;

pub struct AudioSink {
    inner: PlatformSink,
}

impl AudioSink {
    /// Attempts to open the default audio output device. Returns `None` if no
    /// audio device or runtime library is available (e.g. headless environments),
    /// allowing video playback to continue silently.
    pub fn open() -> Option<Self> {
        PlatformSink::open().map(|inner| Self { inner })
    }

    /// Estimated playback buffer latency in seconds, used to keep video frames
    /// synchronized with what is actually coming out of the speakers.
    pub fn latency_secs(&self) -> f64 {
        self.inner.latency_secs()
    }

    /// Writes interleaved stereo `i16` PCM samples to the output device.
    /// Returns `false` if the device encountered an unrecoverable error.
    pub fn write_i16(&mut self, samples: &[i16]) -> bool {
        if samples.is_empty() {
            return true;
        }
        self.inner.write_i16(samples)
    }

    /// Discards queued audio immediately so pause/seek feels responsive.
    pub fn flush(&mut self) {
        self.inner.flush();
    }
}

// ============================================================================
// Linux: runtime dlopen of libpulse-simple.so.0 (PulseAudio/PipeWire) or ALSA
// ============================================================================
#[cfg(target_os = "linux")]
mod platform {
    use super::{CHANNELS, SAMPLE_RATE};
    use libloading::Library;
    use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};

    const LATENCY_MS: u32 = 80;

    pub enum PlatformSink {
        Pulse(PulseSink),
        Alsa(AlsaSink),
    }

    impl PlatformSink {
        pub fn open() -> Option<Self> {
            if let Some(p) = PulseSink::open() {
                return Some(Self::Pulse(p));
            }
            if let Some(a) = AlsaSink::open() {
                return Some(Self::Alsa(a));
            }
            None
        }

        pub fn latency_secs(&self) -> f64 {
            LATENCY_MS as f64 / 1000.0
        }

        pub fn write_i16(&mut self, samples: &[i16]) -> bool {
            match self {
                Self::Pulse(p) => p.write_i16(samples),
                Self::Alsa(a) => a.write_i16(samples),
            }
        }

        pub fn flush(&mut self) {
            match self {
                Self::Pulse(p) => p.flush(),
                Self::Alsa(a) => a.flush(),
            }
        }
    }

    // --- PulseAudio Simple API (also works on PipeWire via pipewire-pulse) ---
    #[repr(C)]
    struct PaSampleSpec {
        format: c_int,
        rate: u32,
        channels: u8,
    }

    #[repr(C)]
    struct PaBufferAttr {
        maxlength: u32,
        tlength: u32,
        prebuf: u32,
        minreq: u32,
        fragsize: u32,
    }

    const PA_SAMPLE_S16LE: c_int = 3;
    const PA_STREAM_PLAYBACK: c_int = 1;

    type PaSimpleNewFn = unsafe extern "C" fn(
        server: *const c_char,
        name: *const c_char,
        dir: c_int,
        dev: *const c_char,
        stream_name: *const c_char,
        ss: *const PaSampleSpec,
        map: *const c_void,
        attr: *const PaBufferAttr,
        error: *mut c_int,
    ) -> *mut c_void;
    type PaSimpleWriteFn =
        unsafe extern "C" fn(s: *mut c_void, data: *const c_void, bytes: usize, error: *mut c_int) -> c_int;
    type PaSimpleFlushFn = unsafe extern "C" fn(s: *mut c_void, error: *mut c_int) -> c_int;
    type PaSimpleFreeFn = unsafe extern "C" fn(s: *mut c_void);

    pub struct PulseSink {
        handle: *mut c_void,
        write_fn: PaSimpleWriteFn,
        flush_fn: PaSimpleFlushFn,
        free_fn: PaSimpleFreeFn,
        // Keep the shared library loaded until after `free_fn` runs in Drop.
        _lib: Library,
    }

    // `pa_simple` handle is exclusively owned and used from the single audio thread.
    unsafe impl Send for PulseSink {}

    impl PulseSink {
        fn open() -> Option<Self> {
            unsafe {
                let lib = Library::new("libpulse-simple.so.0").ok()?;
                let new_fn: PaSimpleNewFn = *lib.get::<PaSimpleNewFn>(b"pa_simple_new\0").ok()?;
                let write_fn: PaSimpleWriteFn =
                    *lib.get::<PaSimpleWriteFn>(b"pa_simple_write\0").ok()?;
                let flush_fn: PaSimpleFlushFn =
                    *lib.get::<PaSimpleFlushFn>(b"pa_simple_flush\0").ok()?;
                let free_fn: PaSimpleFreeFn =
                    *lib.get::<PaSimpleFreeFn>(b"pa_simple_free\0").ok()?;

                let app_name = CString::new("kotoview").ok()?;
                let stream_name = CString::new("video").ok()?;
                let spec = PaSampleSpec {
                    format: PA_SAMPLE_S16LE,
                    rate: SAMPLE_RATE,
                    channels: CHANNELS as u8,
                };
                let bytes_per_sec = SAMPLE_RATE * CHANNELS as u32 * 2;
                let tlength = (bytes_per_sec * LATENCY_MS) / 1000;
                let attr = PaBufferAttr {
                    maxlength: u32::MAX,
                    tlength,
                    prebuf: u32::MAX,
                    minreq: u32::MAX,
                    fragsize: u32::MAX,
                };

                let mut err: c_int = 0;
                let handle = new_fn(
                    std::ptr::null(),
                    app_name.as_ptr(),
                    PA_STREAM_PLAYBACK,
                    std::ptr::null(),
                    stream_name.as_ptr(),
                    &spec,
                    std::ptr::null(),
                    &attr,
                    &mut err,
                );
                if handle.is_null() {
                    return None;
                }
                Some(Self {
                    handle,
                    write_fn,
                    flush_fn,
                    free_fn,
                    _lib: lib,
                })
            }
        }

        fn write_i16(&mut self, samples: &[i16]) -> bool {
            let mut err: c_int = 0;
            let rc = unsafe {
                (self.write_fn)(
                    self.handle,
                    samples.as_ptr().cast::<c_void>(),
                    std::mem::size_of_val(samples),
                    &mut err,
                )
            };
            rc >= 0
        }

        fn flush(&mut self) {
            let mut err: c_int = 0;
            unsafe {
                let _ = (self.flush_fn)(self.handle, &mut err);
            }
        }
    }

    impl Drop for PulseSink {
        fn drop(&mut self) {
            self.flush();
            unsafe {
                (self.free_fn)(self.handle);
            }
        }
    }

    // --- ALSA fallback (libasound.so.2) ---
    const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    const SND_PCM_FORMAT_S16_LE: c_int = 2;
    const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;

    type SndPcmOpenFn = unsafe extern "C" fn(
        pcmp: *mut *mut c_void,
        name: *const c_char,
        stream: c_int,
        mode: c_int,
    ) -> c_int;
    type SndPcmSetParamsFn = unsafe extern "C" fn(
        pcm: *mut c_void,
        format: c_int,
        access: c_int,
        channels: c_uint,
        rate: c_uint,
        soft_resample: c_int,
        latency: c_uint,
    ) -> c_int;
    type SndPcmWriteiFn =
        unsafe extern "C" fn(pcm: *mut c_void, buffer: *const c_void, size: c_ulong) -> c_long;
    type SndPcmRecoverFn =
        unsafe extern "C" fn(pcm: *mut c_void, err: c_int, silent: c_int) -> c_int;
    type SndPcmDropFn = unsafe extern "C" fn(pcm: *mut c_void) -> c_int;
    type SndPcmPrepareFn = unsafe extern "C" fn(pcm: *mut c_void) -> c_int;
    type SndPcmCloseFn = unsafe extern "C" fn(pcm: *mut c_void) -> c_int;

    pub struct AlsaSink {
        handle: *mut c_void,
        writei_fn: SndPcmWriteiFn,
        recover_fn: SndPcmRecoverFn,
        drop_fn: SndPcmDropFn,
        prepare_fn: SndPcmPrepareFn,
        close_fn: SndPcmCloseFn,
        _lib: Library,
    }

    unsafe impl Send for AlsaSink {}

    impl AlsaSink {
        fn open() -> Option<Self> {
            unsafe {
                let lib = Library::new("libasound.so.2").ok()?;
                let open_fn: SndPcmOpenFn = *lib.get::<SndPcmOpenFn>(b"snd_pcm_open\0").ok()?;
                let set_params_fn: SndPcmSetParamsFn =
                    *lib.get::<SndPcmSetParamsFn>(b"snd_pcm_set_params\0").ok()?;
                let writei_fn: SndPcmWriteiFn =
                    *lib.get::<SndPcmWriteiFn>(b"snd_pcm_writei\0").ok()?;
                let recover_fn: SndPcmRecoverFn =
                    *lib.get::<SndPcmRecoverFn>(b"snd_pcm_recover\0").ok()?;
                let drop_fn: SndPcmDropFn = *lib.get::<SndPcmDropFn>(b"snd_pcm_drop\0").ok()?;
                let prepare_fn: SndPcmPrepareFn =
                    *lib.get::<SndPcmPrepareFn>(b"snd_pcm_prepare\0").ok()?;
                let close_fn: SndPcmCloseFn = *lib.get::<SndPcmCloseFn>(b"snd_pcm_close\0").ok()?;

                let dev = CString::new("default").ok()?;
                let mut handle: *mut c_void = std::ptr::null_mut();
                if open_fn(&mut handle, dev.as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) < 0
                    || handle.is_null()
                {
                    return None;
                }
                let rc = set_params_fn(
                    handle,
                    SND_PCM_FORMAT_S16_LE,
                    SND_PCM_ACCESS_RW_INTERLEAVED,
                    CHANNELS as c_uint,
                    SAMPLE_RATE as c_uint,
                    1,
                    LATENCY_MS * 1000,
                );
                if rc < 0 {
                    close_fn(handle);
                    return None;
                }
                Some(Self {
                    handle,
                    writei_fn,
                    recover_fn,
                    drop_fn,
                    prepare_fn,
                    close_fn,
                    _lib: lib,
                })
            }
        }

        fn write_i16(&mut self, samples: &[i16]) -> bool {
            let channels = CHANNELS as usize;
            let mut frame_offset = 0;
            let total_frames = samples.len() / channels;
            while frame_offset < total_frames {
                let remaining = (total_frames - frame_offset) as c_ulong;
                let ptr = unsafe { samples.as_ptr().add(frame_offset * channels).cast::<c_void>() };
                let written = unsafe { (self.writei_fn)(self.handle, ptr, remaining) };
                if written < 0 {
                    let rec = unsafe { (self.recover_fn)(self.handle, written as c_int, 1) };
                    if rec < 0 {
                        return false;
                    }
                } else {
                    frame_offset += written as usize;
                }
            }
            true
        }

        fn flush(&mut self) {
            unsafe {
                let _ = (self.drop_fn)(self.handle);
                let _ = (self.prepare_fn)(self.handle);
            }
        }
    }

    impl Drop for AlsaSink {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.drop_fn)(self.handle);
                let _ = (self.close_fn)(self.handle);
            }
        }
    }
}

// ============================================================================
// Windows: built-in winmm.dll (waveOut*)
// ============================================================================
#[cfg(target_os = "windows")]
mod platform {
    use super::{CHANNELS, SAMPLE_RATE};
    use std::ffi::c_void;
    use std::time::Duration;

    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    const WAVE_FORMAT_PCM: u16 = 1;
    const WHDR_DONE: u32 = 0x0000_0001;
    const WHDR_PREPARED: u32 = 0x0000_0002;
    const CALLBACK_NULL: u32 = 0;
    const NUM_BUFFERS: usize = 4;

    #[repr(C)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct WaveHdr {
        lp_data: *mut u8,
        dw_buffer_length: u32,
        dw_bytes_recorded: u32,
        dw_user: usize,
        dw_flags: u32,
        dw_loops: u32,
        lp_next: *mut WaveHdr,
        reserved: usize,
    }

    #[link(name = "winmm")]
    unsafe extern "system" {
        fn waveOutOpen(
            phwo: *mut *mut c_void,
            u_device_id: u32,
            pwfx: *const WaveFormatEx,
            dw_callback: usize,
            dw_instance: usize,
            fdw_open: u32,
        ) -> u32;
        fn waveOutPrepareHeader(hwo: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveOutWrite(hwo: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveOutUnprepareHeader(hwo: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveOutReset(hwo: *mut c_void) -> u32;
        fn waveOutClose(hwo: *mut c_void) -> u32;
    }

    struct WaveSlot {
        hdr: Box<WaveHdr>,
        buf: Vec<u8>,
        in_flight: bool,
    }

    pub struct PlatformSink {
        handle: *mut c_void,
        slots: Vec<WaveSlot>,
        next_slot: usize,
    }

    unsafe impl Send for PlatformSink {}

    impl PlatformSink {
        pub fn open() -> Option<Self> {
            let block_align = CHANNELS * 2;
            let fmt = WaveFormatEx {
                w_format_tag: WAVE_FORMAT_PCM,
                n_channels: CHANNELS,
                n_samples_per_sec: SAMPLE_RATE,
                n_avg_bytes_per_sec: SAMPLE_RATE * block_align as u32,
                n_block_align: block_align,
                w_bits_per_sample: 16,
                cb_size: 0,
            };
            let mut handle: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                waveOutOpen(
                    &mut handle,
                    WAVE_MAPPER,
                    &fmt,
                    0,
                    0,
                    CALLBACK_NULL,
                )
            };
            if rc != 0 || handle.is_null() {
                return None;
            }
            let slots = (0..NUM_BUFFERS)
                .map(|_| WaveSlot {
                    hdr: Box::new(WaveHdr {
                        lp_data: std::ptr::null_mut(),
                        dw_buffer_length: 0,
                        dw_bytes_recorded: 0,
                        dw_user: 0,
                        dw_flags: 0,
                        dw_loops: 0,
                        lp_next: std::ptr::null_mut(),
                        reserved: 0,
                    }),
                    buf: Vec::new(),
                    in_flight: false,
                })
                .collect();
            Some(Self {
                handle,
                slots,
                next_slot: 0,
            })
        }

        pub fn latency_secs(&self) -> f64 {
            0.08
        }

        pub fn write_i16(&mut self, samples: &[i16]) -> bool {
            let slot_idx = self.next_slot;
            self.next_slot = (self.next_slot + 1) % self.slots.len();
            let slot = &mut self.slots[slot_idx];

            // Wait until this ring slot finishes playing if it is still queued.
            if slot.in_flight {
                while (unsafe { std::ptr::read_volatile(&slot.hdr.dw_flags) } & WHDR_DONE) == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
                unsafe {
                    let flags = std::ptr::read_volatile(&slot.hdr.dw_flags);
                    if (flags & WHDR_PREPARED) != 0 {
                        waveOutUnprepareHeader(
                            self.handle,
                            slot.hdr.as_mut(),
                            std::mem::size_of::<WaveHdr>() as u32,
                        );
                    }
                }
                slot.in_flight = false;
            }

            let byte_len = std::mem::size_of_val(samples);
            slot.buf.resize(byte_len, 0);
            for (i, &s) in samples.iter().enumerate() {
                let bytes = s.to_le_bytes();
                slot.buf[i * 2] = bytes[0];
                slot.buf[i * 2 + 1] = bytes[1];
            }

            *slot.hdr = WaveHdr {
                lp_data: slot.buf.as_mut_ptr(),
                dw_buffer_length: byte_len as u32,
                dw_bytes_recorded: 0,
                dw_user: 0,
                dw_flags: 0,
                dw_loops: 0,
                lp_next: std::ptr::null_mut(),
                reserved: 0,
            };

            let hdr_size = std::mem::size_of::<WaveHdr>() as u32;
            unsafe {
                if waveOutPrepareHeader(self.handle, slot.hdr.as_mut(), hdr_size) != 0 {
                    return false;
                }
                if waveOutWrite(self.handle, slot.hdr.as_mut(), hdr_size) != 0 {
                    waveOutUnprepareHeader(self.handle, slot.hdr.as_mut(), hdr_size);
                    return false;
                }
            }
            slot.in_flight = true;
            true
        }

        pub fn flush(&mut self) {
            unsafe {
                waveOutReset(self.handle);
                let hdr_size = std::mem::size_of::<WaveHdr>() as u32;
                for slot in &mut self.slots {
                    if slot.in_flight && (slot.hdr.dw_flags & WHDR_PREPARED) != 0 {
                        waveOutUnprepareHeader(self.handle, slot.hdr.as_mut(), hdr_size);
                    }
                    slot.in_flight = false;
                }
            }
        }
    }

    impl Drop for PlatformSink {
        fn drop(&mut self) {
            self.flush();
            unsafe {
                waveOutClose(self.handle);
            }
        }
    }
}

// ============================================================================
// macOS: built-in AudioToolbox (AudioQueue*)
// ============================================================================
#[cfg(target_os = "macos")]
mod platform {
    use super::{CHANNELS, SAMPLE_RATE};
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::sync::{Arc, Condvar, Mutex};

    const AUDIO_FORMAT_LINEAR_PCM: u32 = 0x6C70_636D; // 'lpcm'
    const LINEAR_PCM_FLAG_IS_SIGNED_INTEGER: u32 = 1 << 2;
    const LINEAR_PCM_FLAG_IS_PACKED: u32 = 1 << 3;
    const NUM_BUFFERS: usize = 3;
    const BUFFER_BYTES: u32 = 4096;
    const MAX_QUEUED_SAMPLES: usize = (SAMPLE_RATE as usize) * (CHANNELS as usize) / 8; // ~125ms

    #[repr(C)]
    struct AudioStreamBasicDescription {
        m_sample_rate: f64,
        m_format_id: u32,
        m_format_flags: u32,
        m_bytes_per_packet: u32,
        m_frames_per_packet: u32,
        m_bytes_per_frame: u32,
        m_channels_per_frame: u32,
        m_bits_per_channel: u32,
        m_reserved: u32,
    }

    #[repr(C)]
    struct AudioQueueBuffer {
        m_audio_data_bytes_capacity: u32,
        m_audio_data: *mut c_void,
        m_audio_data_byte_size: u32,
        m_user_data: *mut c_void,
        m_packet_description_capacity: u32,
        m_packet_descriptions: *mut c_void,
        m_packet_description_count: u32,
    }

    type AudioQueueOutputCallback =
        unsafe extern "C" fn(in_user_data: *mut c_void, in_aq: *mut c_void, in_buffer: *mut AudioQueueBuffer);

    #[link(name = "AudioToolbox", kind = "framework")]
    unsafe extern "C" {
        fn AudioQueueNewOutput(
            in_format: *const AudioStreamBasicDescription,
            in_callback_proc: AudioQueueOutputCallback,
            in_user_data: *mut c_void,
            in_callback_run_loop: *mut c_void,
            in_callback_run_loop_mode: *mut c_void,
            in_flags: u32,
            out_aq: *mut *mut c_void,
        ) -> i32;
        fn AudioQueueAllocateBuffer(
            in_aq: *mut c_void,
            in_buffer_byte_size: u32,
            out_buffer: *mut *mut AudioQueueBuffer,
        ) -> i32;
        fn AudioQueueEnqueueBuffer(
            in_aq: *mut c_void,
            in_buffer: *mut AudioQueueBuffer,
            in_num_packet_descs: u32,
            in_packet_descs: *const c_void,
        ) -> i32;
        fn AudioQueueStart(in_aq: *mut c_void, in_start_time: *const c_void) -> i32;
        fn AudioQueueStop(in_aq: *mut c_void, in_immediate: u8) -> i32;
        fn AudioQueueDispose(in_aq: *mut c_void, in_immediate: u8) -> i32;
    }

    struct SharedRing {
        buf: Mutex<VecDeque<i16>>,
        space_avail: Condvar,
    }

    unsafe extern "C" fn output_callback(
        user_data: *mut c_void,
        queue: *mut c_void,
        buffer: *mut AudioQueueBuffer,
    ) {
        let shared = unsafe { &*(user_data as *const SharedRing) };
        let cap_bytes = unsafe { (*buffer).m_audio_data_bytes_capacity as usize };
        let sample_count = cap_bytes / 2;
        let out_slice =
            unsafe { std::slice::from_raw_parts_mut((*buffer).m_audio_data as *mut i16, sample_count) };

        {
            let mut q = shared.buf.lock().unwrap();
            for slot in out_slice.iter_mut() {
                *slot = q.pop_front().unwrap_or(0);
            }
            shared.space_avail.notify_one();
        }

        unsafe {
            (*buffer).m_audio_data_byte_size = cap_bytes as u32;
            AudioQueueEnqueueBuffer(queue, buffer, 0, std::ptr::null());
        }
    }

    pub struct PlatformSink {
        queue: *mut c_void,
        shared: Arc<SharedRing>,
        shared_raw: *const SharedRing,
    }

    unsafe impl Send for PlatformSink {}

    impl PlatformSink {
        pub fn open() -> Option<Self> {
            let bytes_per_frame = CHANNELS as u32 * 2;
            let desc = AudioStreamBasicDescription {
                m_sample_rate: SAMPLE_RATE as f64,
                m_format_id: AUDIO_FORMAT_LINEAR_PCM,
                m_format_flags: LINEAR_PCM_FLAG_IS_SIGNED_INTEGER | LINEAR_PCM_FLAG_IS_PACKED,
                m_bytes_per_packet: bytes_per_frame,
                m_frames_per_packet: 1,
                m_bytes_per_frame: bytes_per_frame,
                m_channels_per_frame: CHANNELS as u32,
                m_bits_per_channel: 16,
                m_reserved: 0,
            };

            let shared = Arc::new(SharedRing {
                buf: Mutex::new(VecDeque::with_capacity(MAX_QUEUED_SAMPLES)),
                space_avail: Condvar::new(),
            });
            let shared_raw = Arc::into_raw(shared.clone());

            let mut queue: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                AudioQueueNewOutput(
                    &desc,
                    output_callback,
                    shared_raw as *mut c_void,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    &mut queue,
                )
            };
            if rc != 0 || queue.is_null() {
                unsafe { drop(Arc::from_raw(shared_raw)) };
                return None;
            }

            for _ in 0..NUM_BUFFERS {
                let mut buf: *mut AudioQueueBuffer = std::ptr::null_mut();
                unsafe {
                    if AudioQueueAllocateBuffer(queue, BUFFER_BYTES, &mut buf) != 0 || buf.is_null() {
                        AudioQueueDispose(queue, 1);
                        drop(Arc::from_raw(shared_raw));
                        return None;
                    }
                    std::ptr::write_bytes((*buf).m_audio_data, 0, BUFFER_BYTES as usize);
                    (*buf).m_audio_data_byte_size = BUFFER_BYTES;
                    AudioQueueEnqueueBuffer(queue, buf, 0, std::ptr::null());
                }
            }

            if unsafe { AudioQueueStart(queue, std::ptr::null()) } != 0 {
                unsafe {
                    AudioQueueDispose(queue, 1);
                    drop(Arc::from_raw(shared_raw));
                }
                return None;
            }

            Some(Self {
                queue,
                shared,
                shared_raw,
            })
        }

        pub fn latency_secs(&self) -> f64 {
            0.09
        }

        pub fn write_i16(&mut self, samples: &[i16]) -> bool {
            let mut q = self.shared.buf.lock().unwrap();
            while q.len() >= MAX_QUEUED_SAMPLES {
                q = self.shared.space_avail.wait(q).unwrap();
            }
            q.extend(samples.iter().copied());
            true
        }

        pub fn flush(&mut self) {
            let mut q = self.shared.buf.lock().unwrap();
            q.clear();
            self.shared.space_avail.notify_all();
        }
    }

    impl Drop for PlatformSink {
        fn drop(&mut self) {
            unsafe {
                AudioQueueStop(self.queue, 1);
                AudioQueueDispose(self.queue, 1);
                drop(Arc::from_raw(self.shared_raw));
            }
        }
    }
}

// ============================================================================
// Fallback for other OS targets (silent playback)
// ============================================================================
#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
mod platform {
    pub struct PlatformSink;

    impl PlatformSink {
        pub fn open() -> Option<Self> {
            None
        }
        pub fn latency_secs(&self) -> f64 {
            0.0
        }
        pub fn write_i16(&mut self, _samples: &[i16]) -> bool {
            false
        }
        pub fn flush(&mut self) {}
    }
}

use platform::PlatformSink;
