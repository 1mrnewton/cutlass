//! Where the models run.

use std::sync::atomic::{AtomicU8, Ordering};

/// The processor a model runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compute {
    Cpu,
    Gpu,
}

impl Compute {
    /// The GPU where this build has a path and this machine's GPU is
    /// trusted ([`trust_gpu`]), and the CPU everywhere else.
    #[must_use]
    pub fn best() -> Self {
        if gpu_available() && gpu_trusted() {
            Self::Gpu
        } else {
            Self::Cpu
        }
    }
}

/// The GPU gives the models' answers.
const GPU: u8 = 1;
/// It gives them in 16-bit floats too.
const HALF: u8 = 2;

/// What this process trusts the GPU with. The Mac's Metal path is proven
/// on every Mac the models were checked on, so it starts trusted; a GPU
/// elsewhere waits for [`trust_gpu`].
static TRUSTED: AtomicU8 = AtomicU8::new(if cfg!(target_os = "macos") {
    GPU | HALF
} else {
    0
});

/// Frees the buffers the GPU keeps between runs (up to 2 GB once a big
/// model has run) and returns their bytes: a phone's GPU shares the
/// phone's memory, and the next job needs it. The GPU is not opened for
/// this.
pub fn let_go_of_gpu_memory() -> u64 {
    cutlass_ml_gpu::Gpu::let_go_of_shared_kept()
}

/// Trust the GPU as `check` found it, or not at all on `None`: what a
/// shell calls with [`crate::check_gpu`]'s answer, from a process of its
/// own. For the whole process.
pub fn trust_gpu(check: Option<crate::GpuCheck>) {
    let bits = match check {
        Some(check) if check.half => GPU | HALF,
        Some(_) => GPU,
        None => 0,
    };
    TRUSTED.store(bits, Ordering::Relaxed);
}

/// Whether the models may use the GPU.
#[must_use]
pub fn gpu_trusted() -> bool {
    TRUSTED.load(Ordering::Relaxed) & GPU != 0
}

/// Whether a model may run in 16-bit floats on the GPU.
pub(crate) fn half_trusted() -> bool {
    TRUSTED.load(Ordering::Relaxed) & HALF != 0
}

/// Whether this build has a GPU path, through cutlass-ml-gpu: Metal on the
/// Mac and the iPhone, Vulkan or Direct3D 12 on Windows, Vulkan on Linux
/// and Android, as wgpu finds them. Whether this device's GPU works is
/// [`gpu_trusted`]: a phone, as Windows and Linux, starts on the CPU until
/// [`crate::check_gpu`] has passed on it (burn's GPU path once gave wrong
/// masks on an iPhone and aborted on an Android phone,
/// `tools/ml-bench/README.md`).
#[must_use]
pub const fn gpu_available() -> bool {
    cfg!(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "windows",
        target_os = "linux",
        target_os = "android"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_compute_is_the_gpu_only_where_one_is_built_and_trusted() {
        assert_eq!(
            Compute::best() == Compute::Gpu,
            gpu_available() && gpu_trusted()
        );
    }
}
