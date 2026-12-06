//! The view the live preview is shown on: the `ANativeWindow` behind the
//! shell's `Surface`, held while the preview draws into it, and the wgpu
//! surface made on it.
//!
//! The shell turns its `Surface` into a window with
//! `PreviewWindow.acquire` (the JNI call below), which takes one reference
//! on the window, and hands the address to the editor. [`NativeWindow::adopt`]
//! takes over that reference and lets it go on drop, so a window acquired
//! once is released once, whether the preview showed on it or not.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::ptr::NonNull;

#[link(name = "android")]
unsafe extern "C" {
    fn ANativeWindow_fromSurface(env: *mut c_void, surface: *mut c_void) -> *mut c_void;
    fn ANativeWindow_release(window: *mut c_void);
}

/// One reference on an `ANativeWindow`, let go on drop.
pub struct NativeWindow(NonNull<c_void>);

// SAFETY: an `ANativeWindow` is reference counted and its calls may be made
// from any thread. The preview takes buffers from it on its own present
// thread, which Android allows; nothing here touches the shell's view.
unsafe impl Send for NativeWindow {}

impl NativeWindow {
    /// Take over the reference `PreviewWindow.acquire` returned as
    /// `address`, or `None` for a null address.
    ///
    /// The address must come from that call and be adopted once; after it,
    /// the reference is this value's, released when it is dropped.
    #[must_use]
    pub fn adopt(address: u64) -> Option<Self> {
        let pointer = usize::try_from(address).ok()? as *mut c_void;
        NonNull::new(pointer).map(Self)
    }

    /// A surface on `instance` that draws into this window. The window
    /// outlives the surface: the surface is dropped before this value.
    pub fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
        let display = wgpu::rwh::RawDisplayHandle::Android(wgpu::rwh::AndroidDisplayHandle::new());
        let window = wgpu::rwh::RawWindowHandle::AndroidNdk(
            wgpu::rwh::AndroidNdkWindowHandle::new(self.0),
        );
        // SAFETY: `self.0` is a live `ANativeWindow` whose reference `self`
        // holds; the caller drops the surface before `self` (the screen's
        // thread keeps both and drops the surface first).
        unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(display),
                raw_window_handle: window,
            })
        }
        .map_err(|error| error.to_string())
    }
}

impl Drop for NativeWindow {
    fn drop(&mut self) {
        // SAFETY: the reference taken by `ANativeWindow_fromSurface` is
        // owned by `self` alone (see `adopt`) and let go exactly once here.
        unsafe { ANativeWindow_release(self.0.as_ptr()) }
    }
}

impl std::fmt::Debug for NativeWindow {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("NativeWindow")
    }
}

/// `PreviewWindow.acquire(surface)`: the `ANativeWindow` behind the shell's
/// `android.view.Surface`, with one reference taken on it, as an address;
/// 0 when the surface has none. The editor's `attach_preview` takes the
/// reference over; an address never attached goes back through
/// `PreviewWindow.release`.
///
/// # Safety
///
/// Called by the JVM only: `env` is the calling thread's `JNIEnv` and
/// `surface` a local reference to a live `android.view.Surface`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_scytheralpha_cutlass_1android_PreviewWindow_acquire(
    env: *mut c_void,
    _class: *mut c_void,
    surface: *mut c_void,
) -> i64 {
    if env.is_null() || surface.is_null() {
        return 0;
    }
    // SAFETY: the JVM passes this thread's `JNIEnv` and a live `Surface`
    // (see above); the call returns a window with a reference taken, or
    // null.
    let window = unsafe { ANativeWindow_fromSurface(env, surface) };
    window as usize as i64
}

/// `PreviewWindow.release(window)`: let go of an address from `acquire`
/// that was never attached. 0 is ignored.
///
/// # Safety
///
/// Called by the JVM only, with an address `acquire` returned and nothing
/// else has taken over or released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_scytheralpha_cutlass_1android_PreviewWindow_release(
    _env: *mut c_void,
    _class: *mut c_void,
    window: i64,
) {
    // Dropped at once: the reference is let go.
    let _ = u64::try_from(window).ok().and_then(NativeWindow::adopt);
}
