//! A `CAMetalLayer` the shell's view owns, held while the preview draws
//! into it, and the wgpu surface made on it.

use std::ffi::c_void;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject};

/// A retained `CAMetalLayer`. The shell's view keeps its own reference;
/// this one keeps the layer alive until the preview lets it go.
pub struct MetalLayer(Retained<AnyObject>);

// SAFETY: the layer is only retained, released and handed to wgpu here.
// wgpu takes its next drawable and presents it from the thread that draws,
// which `CAMetalLayer` allows; nothing here touches the view it backs.
unsafe impl Send for MetalLayer {}

impl MetalLayer {
    /// Retain the `CAMetalLayer` at `address`, or `None` for a null address
    /// or another kind of object.
    ///
    /// The shell passes the address of a layer its view holds, and keeps
    /// that view alive until this call returns; after it, this retain keeps
    /// the layer alive. Any other address is not a layer and must not be
    /// passed.
    #[must_use]
    pub fn retain(address: u64) -> Option<Self> {
        let pointer = usize::try_from(address).ok()? as *mut AnyObject;
        if pointer.is_null() {
            return None;
        }
        let class = AnyClass::get(c"CAMetalLayer")?;
        // SAFETY: the caller passes a live Objective-C object (see above);
        // the retain makes it ours until `Retained` is dropped.
        let layer = unsafe { Retained::retain(pointer) }?;
        // SAFETY: `isKindOfClass:` takes a class and returns a BOOL on
        // every NSObject.
        let is_layer: bool = unsafe { objc2::msg_send![&*layer, isKindOfClass: class] };
        is_layer.then_some(Self(layer))
    }

    /// A surface on `instance` that draws into this layer. wgpu retains the
    /// layer for the surface's life.
    pub fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
        let pointer = Retained::as_ptr(&self.0).cast::<c_void>().cast_mut();
        // SAFETY: `pointer` is a `CAMetalLayer` (checked in `retain`) that
        // `self` keeps alive through the call, and wgpu's Metal backend
        // retains it for as long as the surface lives.
        unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(pointer))
        }
        .map_err(|error| error.to_string())
    }
}

impl std::fmt::Debug for MetalLayer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("MetalLayer")
    }
}

#[cfg(test)]
mod tests {
    use super::MetalLayer;

    #[test]
    fn a_null_address_is_no_layer() {
        assert!(MetalLayer::retain(0).is_none());
    }

    #[test]
    fn an_object_of_another_class_is_no_layer() {
        let class = objc2::runtime::AnyClass::get(c"NSObject").unwrap();
        // SAFETY: `new` on an NSObject class returns a retained instance.
        let object: objc2::rc::Retained<objc2::runtime::AnyObject> =
            unsafe { objc2::msg_send![class, new] };
        let address = objc2::rc::Retained::as_ptr(&object) as usize as u64;
        assert!(MetalLayer::retain(address).is_none());
    }

    /// Needs Core Animation and a Metal GPU.
    #[test]
    #[ignore = "needs a Metal device"]
    fn a_metal_layer_makes_a_surface_the_adapter_draws_to() {
        let class = objc2::runtime::AnyClass::get(c"CAMetalLayer").unwrap();
        // SAFETY: `new` on an NSObject class returns a retained instance.
        let object: objc2::rc::Retained<objc2::runtime::AnyObject> =
            unsafe { objc2::msg_send![class, new] };
        let address = objc2::rc::Retained::as_ptr(&object) as usize as u64;
        let layer = MetalLayer::retain(address).unwrap();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = layer.surface(&instance).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..wgpu::RequestAdapterOptions::default()
        }))
        .unwrap();
        assert!(adapter.is_surface_supported(&surface));
        let formats = surface.get_capabilities(&adapter).formats;
        assert!(
            formats.contains(&wgpu::TextureFormat::Bgra8Unorm),
            "{formats:?}"
        );
        // The layer outlives its first owner: the surface holds it.
        drop(object);
        drop(layer);
        drop(surface);
    }
}
