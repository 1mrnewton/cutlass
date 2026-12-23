//! 3D models on the GPU: their buffers and textures, made once and kept
//! while the model is in use.

use std::collections::{HashMap, HashSet};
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
    /// Until a frame first draws the model, what makes its textures'
    /// smaller copies. The thread that draws sends it, since a window's
    /// surface may not be set up while another thread sends work.
    pub(crate) copies: Mutex<Option<wgpu::CommandBuffer>>,
}

impl Kept {
    pub(crate) fn take_copies(&self) -> Option<wgpu::CommandBuffer> {
        let mut copies = self.copies.lock().unwrap_or_else(PoisonError::into_inner);
        copies.take()
    }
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
    /// The models on their way to the GPU on another thread, by where they
    /// are in memory. That thread holds them, so no other takes the place.
    coming: HashSet<usize>,
    frame: u64,
    /// Models uploaded so far.
    uploads: u64,
}

/// How a model stands before a frame with it is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stand {
    /// The frame can be drawn: the model is there, or the frame will say
    /// why it is not.
    Ready,
    /// Another thread is uploading it.
    Coming,
    /// The caller is to have it uploaded and end with [`Store::arrived`].
    /// With `true` the frame can be drawn meanwhile: it says why the model
    /// was refused the last time.
    Wanted(bool),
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
                coming: HashSet::new(),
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

    /// How `model`, which the next frame draws or one soon after it, stands.
    /// What is kept of it stays until that frame.
    pub(crate) fn stand(&self, model: &Arc<Model>) -> Stand {
        let mut state = self.state();
        if state.kept(model).is_some() {
            return Stand::Ready;
        }
        let refused = state.refused(model).map(|refused| refused.at.elapsed());
        if refused.is_some_and(|ago| ago < REFUSED_FOR) {
            return Stand::Ready;
        }
        if !state.coming.insert(place(model)) {
            return if refused.is_some() {
                Stand::Ready
            } else {
                Stand::Coming
            };
        }
        Stand::Wanted(refused.is_some())
    }

    /// Whether another thread is uploading `model`.
    pub(crate) fn coming(&self, model: &Arc<Model>) -> bool {
        self.state().coming.contains(&place(model))
    }

    /// Ends the upload [`Self::stand`] asked for, with what came of it. The
    /// model goes with the last who holds it, which may be this caller.
    pub(crate) fn arrived(&self, model: Arc<Model>, kept: Option<Result<Kept, RenderError>>) {
        let mut state = self.state();
        state.coming.remove(&place(&model));
        match kept {
            // A frame that could not wait may have uploaded it meanwhile.
            Some(Ok(kept)) if state.kept(&model).is_none() => {
                state.keep(&model, Arc::new(kept));
            }
            Some(Ok(_)) => {}
            Some(Err(RenderError::Model(reason))) => state.refuse(&model, reason),
            Some(Err(error)) => state.refuse(&model, error.to_string()),
            None => state.refuse(&model, "sending it to the GPU stopped short".to_owned()),
        }
        drop(state);
        drop(model);
        self.let_go();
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
        if let Some(kept) = state.kept(model) {
            return Ok(kept);
        }
        let coming = state.coming.contains(&place(model));
        if let Some(refused) = state.refused(model)
            && (coming || refused.at.elapsed() < REFUSED_FOR)
        {
            return Err(RenderError::Model(refused.reason.clone()));
        }
        // Not under the lock: a window asks how other models stand.
        drop(state);
        let made = upload();
        let mut state = self.state();
        let kept = made.inspect_err(|error| {
            if let RenderError::Model(reason) = error {
                state.refuse(model, reason.clone());
            }
        })?;
        let kept = Arc::new(kept);
        state.keep(model, Arc::clone(&kept));
        state.trim(self.most);
        Ok(kept)
    }

    /// Lets go of `model`, which the GPU refused for `reason` as it was
    /// first drawn.
    pub(crate) fn refuse(&self, model: &Arc<Model>, reason: String) {
        let mut state = self.state();
        state.models.remove(&model.id());
        state.refuse(model, reason);
    }

    /// Lets go of what is kept of models nothing holds any more.
    pub(crate) fn let_go(&self) {
        let held = |model: &Weak<Model>| model.strong_count() > 0;
        let mut state = self.state();
        state.models.retain(|_, entry| held(&entry.model));
        state.refused.retain(|_, refused| held(&refused.model));
    }

    /// Ends a frame: what is kept of models nothing holds any more goes.
    pub(crate) fn sweep(&self) {
        self.let_go();
        let mut state = self.state();
        state.trim(self.most);
        state.frame += 1;
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.state().bytes()
    }

    #[cfg(test)]
    pub(crate) fn entries(&self) -> usize {
        self.state().models.len()
    }

    /// Models uploaded so far.
    #[cfg(test)]
    pub(crate) fn uploads(&self) -> u64 {
        self.state().uploads
    }
}

/// Where `model` is in memory. One that was copied and changed has the id
/// of the first, and is another.
fn place(model: &Arc<Model>) -> usize {
    Arc::as_ptr(model).addr()
}

fn same(held: &Weak<Model>, model: &Arc<Model>) -> bool {
    std::ptr::eq(held.as_ptr(), Arc::as_ptr(model))
}

impl State {
    /// What is kept of `model`, for this frame.
    fn kept(&mut self, model: &Arc<Model>) -> Option<Arc<Kept>> {
        let entry = self.models.get_mut(&model.id())?;
        same(&entry.model, model).then(|| {
            entry.used = self.frame;
            Arc::clone(&entry.kept)
        })
    }

    fn refused(&self, model: &Arc<Model>) -> Option<&Refused> {
        let refused = self.refused.get(&model.id())?;
        same(&refused.model, model).then_some(refused)
    }

    fn keep(&mut self, model: &Arc<Model>, kept: Arc<Kept>) {
        self.uploads += 1;
        self.refused.remove(&model.id());
        self.models.insert(
            model.id(),
            Entry {
                model: Arc::downgrade(model),
                kept,
                used: self.frame,
            },
        );
    }

    fn refuse(&mut self, model: &Arc<Model>, reason: String) {
        let refused = Refused {
            model: Arc::downgrade(model),
            reason,
            at: Instant::now(),
        };
        self.refused.insert(model.id(), refused);
    }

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
