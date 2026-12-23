//! 3D models on the GPU: their buffers and textures, made once and kept
//! while the model is in use.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use cutlass_glb::Model;

use crate::RenderError;
use crate::model_bend::Bend;

/// What the models of a project may keep on the GPU between frames. The
/// largest single file the reader takes needs about this much, and a frame
/// always has the models it draws, whatever they weigh.
pub(crate) const MAX_BYTES: u64 = 1 << 30;

/// Triangles of one material in a model's buffers.
#[derive(Clone, Debug)]
pub(crate) struct Part {
    pub(crate) material: usize,
    /// In the index buffer.
    pub(crate) first: u32,
    pub(crate) count: u32,
    /// Where its vertices start.
    pub(crate) base: i32,
    /// The middle of its box, in the mesh's space.
    pub(crate) middle: [f32; 3],
    /// Which sets of texture coordinates it has.
    pub(crate) uvs: [bool; 2],
    /// The joints and morph targets that move its vertices.
    pub(crate) bend: Bend,
}

/// One model's buffers and textures.
#[derive(Debug)]
pub(crate) struct Kept {
    pub(crate) vertices: wgpu::Buffer,
    pub(crate) indices: wgpu::Buffer,
    /// The parts of each mesh.
    pub(crate) meshes: Vec<Vec<Part>>,
    /// The joints and morph targets of all parts; see [`crate::model_bend`].
    pub(crate) still: wgpu::TextureView,
    /// One for each material.
    pub(crate) materials: Vec<wgpu::BindGroup>,
    pub(crate) bytes: u64,
}

struct Entry {
    model: Weak<Model>,
    kept: Arc<Kept>,
    /// The frame that last drew it.
    used: u64,
}

/// A model the GPU did not take.
struct Refused {
    model: Weak<Model>,
    reason: String,
    at: Instant,
}

/// How long a refused model is not tried again. Trying takes as long as an
/// upload, on the thread that draws, and a window that shows the reason
/// asks at each repaint; but memory may have come free since.
const REFUSED_FOR: Duration = Duration::from_secs(10);

struct State {
    models: HashMap<u64, Entry>,
    refused: HashMap<u64, Refused>,
    frame: u64,
    /// Models uploaded so far.
    uploads: u64,
}

/// Every model's [`Kept`], by the model's id.
pub(crate) struct Store {
    state: Mutex<State>,
    most: u64,
}

impl Store {
    pub(crate) fn new(most: u64) -> Self {
        Self {
            state: Mutex::new(State {
                models: HashMap::new(),
                refused: HashMap::new(),
                frame: 0,
                uploads: 0,
            }),
            most,
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        // A panic while the lock was held leaves whole entries: the worst
        // case is a model uploaded again.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What is kept of `model`, from `upload` when nothing is. Models no
    /// frame has drawn since the last make room for it first. One that was
    /// refused a moment ago is refused again without an upload.
    pub(crate) fn of(
        &self,
        model: &Arc<Model>,
        upload: impl FnOnce() -> Result<Kept, RenderError>,
    ) -> Result<Arc<Kept>, RenderError> {
        let mut state = self.state();
        let frame = state.frame;
        if let Some(entry) = state.models.get_mut(&model.id()) {
            // A model copied and changed has the same id.
            if std::ptr::eq(entry.model.as_ptr(), Arc::as_ptr(model)) {
                entry.used = frame;
                return Ok(Arc::clone(&entry.kept));
            }
        }
        if let Some(refused) = state.refused.get(&model.id())
            && std::ptr::eq(refused.model.as_ptr(), Arc::as_ptr(model))
            && refused.at.elapsed() < REFUSED_FOR
        {
            return Err(RenderError::Model(refused.reason.clone()));
        }
        state
            .refused
            .retain(|id, refused| *id != model.id() && refused.model.strong_count() > 0);
        let kept = upload().inspect_err(|error| {
            if let RenderError::Model(reason) = error {
                let refused = Refused {
                    model: Arc::downgrade(model),
                    reason: reason.clone(),
                    at: Instant::now(),
                };
                state.refused.insert(model.id(), refused);
            }
        })?;
        let kept = Arc::new(kept);
        state.uploads += 1;
        state.models.insert(
            model.id(),
            Entry {
                model: Arc::downgrade(model),
                kept: Arc::clone(&kept),
                used: frame,
            },
        );
        state.trim(self.most);
        Ok(kept)
    }

    /// Ends a frame: what is kept of models nothing holds any more goes.
    pub(crate) fn sweep(&self) {
        let mut state = self.state();
        state
            .models
            .retain(|_, entry| entry.model.strong_count() > 0);
        state.trim(self.most);
        state.frame += 1;
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.state().bytes()
    }

    /// Models uploaded so far.
    #[cfg(test)]
    pub(crate) fn uploads(&self) -> u64 {
        self.state().uploads
    }
}

impl State {
    fn bytes(&self) -> u64 {
        self.models.values().map(|entry| entry.kept.bytes).sum()
    }

    /// Lets go of models until `most` bytes are kept: the ones drawn longest
    /// ago first, and never one this frame draws.
    fn trim(&mut self, most: u64) {
        while self.bytes() > most {
            let oldest = self
                .models
                .iter()
                .filter(|(_, entry)| entry.used < self.frame)
                .min_by_key(|(_, entry)| entry.used)
                .map(|(id, _)| *id);
            let Some(oldest) = oldest else { return };
            self.models.remove(&oldest);
        }
    }
}
