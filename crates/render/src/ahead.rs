//! Shaders compiled on a thread of their own, so a window never waits for
//! one.
//!
//! Compiling a shader takes milliseconds on a Mac and up to seconds on
//! Windows, where Direct3D's compiler is slow. A window that compiled each
//! effect as it first drew it stood still meanwhile, and Windows calls a
//! window that stands still for five seconds "Not Responding". After
//! [`Renderer::build_ahead`], a draw made through [`Renderer::draw_now`]
//! leaves out what is not built yet, asks this thread for it, and says that
//! it did, so its caller draws again shortly. Every other draw, such as an
//! export's, still waits and leaves nothing out: a shader the driver
//! refuses is an error to it, where the window goes on without the effect.

use std::cell::{Cell, RefCell};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Weak};

use crate::Renderer;
use crate::effect::Wanted;

thread_local! {
    /// Whether this thread is in a [`Renderer::draw_now`].
    static NOW: Cell<bool> = const { Cell::new(false) };
    /// How many things this thread's draws left out.
    static LEFT_OUT: Cell<u64> = const { Cell::new(0) };
    /// How many times a draw of this thread's that waits wanted a shader
    /// the driver refused, and why the latest was.
    static REFUSED: RefCell<(u64, String)> = const { RefCell::new((0, String::new())) };
}

/// Whether the draw under way must not wait for a build.
pub(crate) fn must_not_wait() -> bool {
    NOW.get()
}

/// The draw under way goes on without something that is not built yet.
pub(crate) fn leave_out() {
    LEFT_OUT.set(LEFT_OUT.get() + 1);
}

/// How many things this thread's draws have left out so far.
pub(crate) fn left_out() -> u64 {
    LEFT_OUT.get()
}

/// The draw under way waits for all it needs, and the driver refused a
/// shader of it for `reason`: the draw is not the picture asked for.
pub(crate) fn refuse(reason: &str) {
    REFUSED.with_borrow_mut(|(count, latest)| {
        *count += 1;
        reason.clone_into(latest);
    });
}

/// How many refusals this thread's draws have met so far.
pub(crate) fn refusals() -> u64 {
    REFUSED.with_borrow(|(count, _)| *count)
}

/// Why this thread's draws were refused a shader since `before`, a count
/// from [`refusals`]; `None` when they were not.
pub(crate) fn refused_since(before: u64) -> Option<String> {
    REFUSED.with_borrow(|(count, latest)| (*count != before).then(|| latest.clone()))
}

/// Puts the thread's mode back when a draw ends, however it ends.
struct Mode(bool);

impl Drop for Mode {
    fn drop(&mut self) {
        NOW.set(self.0);
    }
}

impl Renderer {
    /// Start the thread that builds what [`Self::draw_now`] asks for, and
    /// every pipeline group no draw has needed yet. The thread ends with
    /// the renderer. Without a thread, draws wait as before.
    pub fn build_ahead(self: &Arc<Self>) {
        if self.asks.get().is_some() {
            return;
        }
        let (send, asked) = channel();
        let renderer = Arc::downgrade(self);
        let started = std::thread::Builder::new()
            .name("cutlass-shaders".to_owned())
            .spawn(move || build(&renderer, &asked));
        if started.is_ok() {
            let _ = self.asks.set(send);
        }
    }

    /// Whether [`Self::build_ahead`] started its thread.
    #[must_use]
    pub fn builds_ahead(&self) -> bool {
        self.asks.get().is_some()
    }

    /// Whether a draw can start without waiting: what draws a plain picture,
    /// which no frame can go without, is built. Always so before
    /// [`Self::build_ahead`].
    #[must_use]
    pub fn can_draw_now(&self) -> bool {
        !self.builds_ahead() || self.layers.took().is_some()
    }

    /// Run `draw`, whose draws leave out what is not built yet, and say
    /// whether they did. Before [`Self::build_ahead`] nothing is left out.
    pub fn draw_now<T>(&self, draw: impl FnOnce() -> T) -> (T, bool) {
        if self.asks.get().is_none() {
            return (draw(), false);
        }
        let _mode = Mode(NOW.replace(true));
        let before = left_out();
        let drawn = draw();
        (drawn, left_out() != before)
    }

    /// Ask the thread for a kernel's pipeline.
    pub(crate) fn ask(asks: &std::sync::OnceLock<Sender<Wanted>>, wanted: Wanted) {
        if let Some(asks) = asks.get() {
            let _ = asks.send(wanted);
        }
    }
}

/// Build what is asked for, the latest first, as it is what is on screen
/// now, and the pipeline groups while nothing is.
fn build(renderer: &Weak<Renderer>, asked: &Receiver<Wanted>) {
    let mut groups = 0..Renderer::GROUPS;
    let mut waiting: Vec<Wanted> = Vec::new();
    loop {
        loop {
            match asked.try_recv() {
                Ok(wanted) => waiting.push(wanted),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }
        if waiting.is_empty() && groups.is_empty() {
            match asked.recv() {
                Ok(wanted) => waiting.push(wanted),
                Err(_) => return,
            }
        }
        let Some(renderer) = renderer.upgrade() else {
            return;
        };
        match waiting.pop() {
            Some(wanted) => {
                if let Some(effects) = renderer.effects.ready() {
                    effects.build(wanted);
                }
            }
            None => {
                if let Some(group) = groups.next() {
                    renderer.build_group(group);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{RenderError, Renderer};

    /// What the GPU refuses is an error to the caller, not the end of the
    /// program, and what comes after goes on.
    #[test]
    fn work_the_gpu_refuses_is_an_error_and_the_next_goes_on() {
        let Ok(Some(renderer)) = Renderer::for_test() else {
            return;
        };
        let refused = renderer.watched(|| {
            let largest = renderer.device().limits().max_buffer_size;
            let _ = renderer.device().create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: largest.saturating_add(4),
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Ok(())
        });
        assert!(matches!(refused, Err(RenderError::Refused(_))));
        assert!(matches!(renderer.watched(|| Ok(7)), Ok(7)));
        let canvas = renderer.canvas(4, 4);
        assert!(canvas.is_ok_and(|canvas| renderer.draw(&canvas, &[]).is_ok()));
    }
}
