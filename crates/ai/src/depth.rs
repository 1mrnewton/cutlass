//! The jobs on the depth model (Depth Anything V2 Small): a clip's depth,
//! which Relight lights it from, and its subject's path, which Auto reframe
//! cuts it around. Both are kept in the project's resources, where the
//! preview and export find them; neither writes the draft.

use std::path::Path;

use cutlass_encode::EncodeFactory;
use cutlass_engine::ReaderFactory;
use cutlass_eval::{ReframeAsk, RelightAsk};
use cutlass_store::{find_relight, load_subject_path, save_subject_path};
use cutlass_vision::{Compute, DepthModel, find_subjects, relight_clip};

use crate::{AiModel, Job, JobError, LOADING, ModelDirs, PROCESSING, need};

/// Whether the project at `root` already has `ask`'s depth.
#[must_use]
pub fn has_depth(root: &Path, ask: &RelightAsk) -> bool {
    find_relight(root, &ask.key(), &ask.range).is_some()
}

/// Whether the project at `root` already has `ask`'s subject.
#[must_use]
pub fn has_subject(root: &Path, ask: &ReframeAsk) -> bool {
    load_subject_path(root, &ask.key()).is_some()
}

fn load(dirs: ModelDirs<'_>, compute: Compute, job: &dyn Job) -> Result<DepthModel, JobError> {
    need(dirs, &[AiModel::Depth])?;
    job.stage(LOADING);
    let started = std::time::Instant::now();
    let model = DepthModel::load(&dirs(AiModel::Depth), compute)?;
    cutlass_logger::info!(
        "the depth model loaded on the {compute:?} in {:.1?}",
        started.elapsed()
    );
    job.stage(PROCESSING);
    Ok(model)
}

/// Guess the depth of `ask`'s frames and keep it in the project at `root`,
/// for Relight.
///
/// # Errors
///
/// [`JobError::Stopped`] when `job` asked, or why it failed.
pub fn make_depth(
    readers: &ReaderFactory,
    encoders: &EncodeFactory,
    dirs: ModelDirs<'_>,
    compute: Compute,
    ask: &RelightAsk,
    root: &Path,
    job: &dyn Job,
) -> Result<(), JobError> {
    let model = load(dirs, compute, job)?;
    let started = std::time::Instant::now();
    relight_clip(readers, encoders, &model, ask, root, &mut |done| {
        job.fraction(done);
        !job.cancelled()
    })?;
    cutlass_logger::info!(
        "the depth of {:.1} s found on the {compute:?} in {:.1?}",
        ask.range.duration.0 as f64 / 1e6,
        started.elapsed()
    );
    Ok(())
}

/// Find where `ask`'s subject is over its whole file and keep the path in
/// the project at `root`, for Auto reframe.
///
/// # Errors
///
/// [`JobError::Stopped`] when `job` asked, or why it failed.
pub fn make_subject(
    readers: &ReaderFactory,
    dirs: ModelDirs<'_>,
    compute: Compute,
    ask: &ReframeAsk,
    root: &Path,
    job: &dyn Job,
) -> Result<(), JobError> {
    let model = load(dirs, compute, job)?;
    let started = std::time::Instant::now();
    let path = find_subjects(readers, &model, ask, &mut |done| {
        job.fraction(done);
        !job.cancelled()
    })?;
    cutlass_logger::info!(
        "the subject found on the {compute:?} in {:.1?}",
        started.elapsed()
    );
    save_subject_path(root, &ask.key(), &path).map_err(|error| JobError::Failed(error.to_string()))
}
