// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::anyhow;
use anyhow::Context as AnyhowContext;
use libva::{
    Buffer, Context, Display, Picture, PictureEnd, PictureNew, PictureSync, Surface,
    SurfaceMemoryDescriptor, VaError,
};

use crate::decoder::stateless::NewPictureError;
use crate::decoder::stateless::NewPictureResult;
use crate::decoder::stateless::StatelessBackendResult;
use crate::decoder::stateless::StatelessCodec;
use crate::decoder::stateless::StatelessDecoderBackend;
use crate::decoder::stateless::StatelessDecoderBackendPicture;
use crate::decoder::DecodedHandle as DecodedHandleTrait;
use crate::decoder::StreamInfo;
use crate::video_frame::SurfaceKey;
use crate::video_frame::VideoFrame;
use crate::DecodedFormat;
use crate::Rect;
use crate::Resolution;

/// A decoded frame handle.
pub(crate) type DecodedHandle<V> = Rc<RefCell<VaapiDecodedHandle<V>>>;

/// Gets the VASurfaceID for the given `picture`.
pub(crate) fn va_surface_id<V: VideoFrame>(
    handle: &Option<DecodedHandle<V>>,
) -> libva::VASurfaceID {
    match handle {
        None => libva::VA_INVALID_SURFACE,
        Some(handle) => handle.borrow().surface().id(),
    }
}

impl<V: VideoFrame> DecodedHandleTrait for DecodedHandle<V> {
    type Frame = V;

    fn video_frame(&self) -> Arc<Self::Frame> {
        self.borrow().backing_frame.clone()
    }

    fn coded_resolution(&self) -> Resolution {
        self.borrow().surface().size().into()
    }

    fn display_resolution(&self) -> Resolution {
        self.borrow().display_resolution
    }

    fn timestamp(&self) -> u64 {
        self.borrow().timestamp()
    }

    fn is_ready(&self) -> bool {
        self.borrow().state.is_ready().unwrap_or(true)
    }

    fn sync(&self) -> anyhow::Result<()> {
        self.borrow_mut().sync().context("while syncing picture")?;

        Ok(())
    }

    fn native_id(&self) -> Option<u32> {
        Some(self.borrow().surface().id())
    }

    fn read_back(&self) -> anyhow::Result<Vec<u8>> {
        self.borrow().read_back()
    }
}

/// A trait for providing the basic information needed to setup libva for decoding.
pub(crate) trait VaStreamInfo {
    /// Returns the VA profile of the stream.
    fn va_profile(&self) -> anyhow::Result<i32>;
    /// Returns the RT format of the stream.
    #[allow(dead_code)]
    fn rt_format(&self) -> anyhow::Result<u32>;
    /// Returns the minimum number of surfaces required to decode the stream.
    fn min_num_surfaces(&self) -> usize;
    /// Returns the coded size of the surfaces required to decode the stream.
    fn coded_size(&self) -> Resolution;
    /// Returns the visible rectangle within the coded size for the stream.
    fn visible_rect(&self) -> Rect;
}

/// Logs the macroblocks the driver says it could not decode in a finished picture, once, when it says
/// so: a picture can come out of vaSyncSurface without an error and still be broken (#472, AV1 on
/// Intel Gen12). A driver that answers VA_STATUS_ERROR_UNIMPLEMENTED (Mesa, our i965), or has
/// nothing to report, logs nothing. The driver must set the vtable entry: libva calls it without a
/// NULL check, and i965 crashed here until it answered the call (#439).
fn log_decode_errors<M: SurfaceMemoryDescriptor>(picture: &Picture<PictureSync, SharedSurface<M>>) {
    let Ok(errors) = picture.surface::<M>().query_error() else { return };
    let Some(first) = errors.first() else { return };
    let blocks: u32 = errors.iter().map(|e| e.num_mb).sum();
    log::warn!(
        "picture {}: the driver reports {} damaged block(s) in {} range(s), first {:?}",
        picture.timestamp(),
        blocks,
        errors.len(),
        first
    );
}

/// A surface the decoder made, destroyed only once the hardware is done with it: a decode that
/// still writes it, or reads it as a reference, must not lose it under its feet.
struct DecoderSurface<M: SurfaceMemoryDescriptor>(Surface<M>);

impl<M: SurfaceMemoryDescriptor> Drop for DecoderSurface<M> {
    fn drop(&mut self) {
        // vaDestroySurfaces follows, in the drop of the surface.
        if let Err(e) = self.0.sync() {
            log::debug!("surface {} destroyed after a failed sync: {e}", self.0.id());
        }
    }
}

/// A VA surface shared by the pictures decoded into one frame memory and by the decoder's
/// [`SurfaceCache`].
struct SharedSurface<M: SurfaceMemoryDescriptor>(Rc<DecoderSurface<M>>);

impl<M: SurfaceMemoryDescriptor> SharedSurface<M> {
    /// A driver may refuse the frame's layout: an error of this stream, not a reason to panic.
    fn import<V: VideoFrame<MemDescriptor = M>>(
        frame: &V,
        display: &Rc<Display>,
    ) -> anyhow::Result<Self> {
        let surface = frame
            .to_native_handle(display)
            .map_err(|e| anyhow!("Failed to export video frame to vaapi picture: {e}"))?
            .into();
        Ok(Self(Rc::new(DecoderSurface(surface))))
    }

    /// No picture holds the surface: only the cache does.
    fn is_unused(&self) -> bool {
        Rc::strong_count(&self.0) == 1
    }

    fn surface(&self) -> &Surface<M> {
        &self.0 .0
    }
}

impl<M: SurfaceMemoryDescriptor> Clone for SharedSurface<M> {
    fn clone(&self) -> Self {
        Self(Rc::clone(&self.0))
    }
}

impl<M: SurfaceMemoryDescriptor> std::borrow::Borrow<Surface<M>> for SharedSurface<M> {
    fn borrow(&self) -> &Surface<M> {
        self.surface()
    }
}

/// A surface the caller has not given a frame for in this many pictures, and that no picture holds,
/// is taken as gone from its pool and destroyed. A frame that comes back later gets a new one.
const STALE_AFTER_PICTURES: u64 = 64;

struct CachedSurface<M: SurfaceMemoryDescriptor> {
    surface: SharedSurface<M>,
    /// The number of the last picture decoded into it.
    last_picture: u64,
}

/// One VA surface per frame memory, made the first time a frame of that memory comes and kept for
/// the stream, as Chromium's VA-API decoder and ffmpeg keep a fixed set of surfaces: a picture
/// shown again (AV1's show_existing_frame, VP9's show_existing_frame) and the next picture decoded
/// into the same buffer see the same VASurfaceID.
///
/// A new surface for every picture, destroyed as soon as the frame left the references, kept the
/// driver recycling its render target table: iHD tracks the state of each reference (AV1 motion
/// vectors, segment ids) by the slot of its surface in that table, and a slot let go by a destroyed
/// surface went to the next new one while decodes in flight could still mean the old one. On Intel
/// Gen12 hidden frames shown later then came out as older pictures (#472).
///
/// Frames without a [`SurfaceKey`] still get a new surface per picture.
struct SurfaceCache<M: SurfaceMemoryDescriptor> {
    surfaces: HashMap<SurfaceKey, CachedSurface<M>>,
    /// Pictures decoded since the decoder started.
    pictures: u64,
}

impl<M: SurfaceMemoryDescriptor> Default for SurfaceCache<M> {
    fn default() -> Self {
        Self { surfaces: HashMap::new(), pictures: 0 }
    }
}

impl<M: SurfaceMemoryDescriptor> SurfaceCache<M> {
    /// The surface of the next picture, decoded into `frame`.
    fn get<V: VideoFrame<MemDescriptor = M>>(
        &mut self,
        frame: &V,
        display: &Rc<Display>,
    ) -> anyhow::Result<SharedSurface<M>> {
        self.pictures += 1;
        let Some(key) = frame.surface_key() else { return SharedSurface::import(frame, display) };
        if let Some(cached) = self.surfaces.get_mut(&key) {
            if !cached.surface.is_unused() {
                // The caller gave a frame whose memory a reference or a picture waiting to be
                // shown still holds: the new picture overwrites it.
                log::error!(
                    "surface {} is given for a new picture while in use",
                    cached.surface.surface().id()
                );
            }
            cached.last_picture = self.pictures;
            return Ok(cached.surface.clone());
        }
        let surface = SharedSurface::import(frame, display)?;
        self.forget_stale();
        let cached = CachedSurface { surface: surface.clone(), last_picture: self.pictures };
        self.surfaces.insert(key, cached);
        Ok(surface)
    }

    /// Waits for every decode into the cached surfaces, and so for every read of a reference.
    fn sync_all(&self) {
        for cached in self.surfaces.values() {
            if let Err(e) = cached.surface.surface().sync() {
                log::debug!("surface {} failed to sync: {e}", cached.surface.surface().id());
            }
        }
    }

    /// Destroys the surfaces of frames the caller stopped giving. A decode may still read one as a
    /// reference, so every decode is waited for first; this happens only when the caller brings
    /// new memory while some went unused for long.
    fn forget_stale(&mut self) {
        let pictures = self.pictures;
        let is_stale = |cached: &CachedSurface<M>| {
            pictures - cached.last_picture > STALE_AFTER_PICTURES && cached.surface.is_unused()
        };
        if !self.surfaces.values().any(is_stale) {
            return;
        }
        self.sync_all();
        self.surfaces.retain(|_, cached| !is_stale(cached));
    }

    /// Lets go of every surface once the hardware is done with all of them. Pictures that still
    /// hold one keep it until they go.
    fn clear(&mut self) {
        self.sync_all();
        self.surfaces.clear();
    }
}

impl<M: SurfaceMemoryDescriptor> Drop for SurfaceCache<M> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Rendering state of a VA picture.
enum PictureState<M: SurfaceMemoryDescriptor> {
    Ready(Picture<PictureSync, SharedSurface<M>>),
    Pending(Picture<PictureEnd, SharedSurface<M>>),
    // Only set in sync when we take ownership of the VA picture.
    Invalid,
}

impl<M: SurfaceMemoryDescriptor> PictureState<M> {
    /// Make sure that all pending operations on the picture have completed.
    fn sync(&mut self) -> Result<(), VaError> {
        let res;

        (*self, res) = match std::mem::replace(self, PictureState::Invalid) {
            state @ PictureState::Ready(_) => (state, Ok(())),
            PictureState::Pending(picture) => match picture.sync() {
                Ok(picture) => {
                    log_decode_errors(&picture);
                    (PictureState::Ready(picture), Ok(()))
                }
                Err((e, picture)) => (PictureState::Pending(picture), Err(e)),
            },
            PictureState::Invalid => unreachable!(),
        };

        res
    }

    fn surface(&self) -> &Surface<M> {
        match self {
            PictureState::Ready(picture) => picture.surface(),
            PictureState::Pending(picture) => picture.surface(),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn timestamp(&self) -> u64 {
        match self {
            PictureState::Ready(picture) => picture.timestamp(),
            PictureState::Pending(picture) => picture.timestamp(),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn is_ready(&self) -> Result<bool, VaError> {
        match self {
            PictureState::Ready(_) => Ok(true),
            PictureState::Pending(picture) => picture
                .surface()
                .query_status()
                .map(|s| s == libva::VASurfaceStatus::VASurfaceReady),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn new_from_same_surface(&self, timestamp: u64) -> Picture<PictureNew, SharedSurface<M>> {
        match &self {
            PictureState::Ready(picture) => Picture::new_from_same_surface(timestamp, picture),
            PictureState::Pending(picture) => Picture::new_from_same_surface(timestamp, picture),
            PictureState::Invalid => unreachable!(),
        }
    }
}

/// VA-API backend handle.
///
/// This includes the VA picture which can be pending rendering or complete, as well as useful
/// meta-information.
pub struct VaapiDecodedHandle<V: VideoFrame> {
    backing_frame: Arc<V>,
    state: PictureState<<V as VideoFrame>::MemDescriptor>,
    /// Actual resolution of the visible rectangle in the decoded buffer.
    display_resolution: Resolution,
}

impl<V: VideoFrame> VaapiDecodedHandle<V> {
    /// Creates a new pending handle on `surface_id`.
    fn new(picture: VaapiPicture<V>, display_resolution: Resolution) -> anyhow::Result<Self> {
        let backing_frame = picture.backing_frame;
        let picture = picture.picture.begin()?.render()?.end()?;
        Ok(Self {
            backing_frame: backing_frame,
            state: PictureState::Pending(picture),
            display_resolution: display_resolution,
        })
    }

    fn sync(&mut self) -> Result<(), VaError> {
        self.state.sync()
    }

    /// Creates a new picture from the surface backing the current one. Useful for interlaced
    /// decoding. TODO: Do we need this for other purposes? We don't intend to support interlaced.
    pub(crate) fn new_picture_from_same_surface(&self, timestamp: u64) -> VaapiPicture<V> {
        VaapiPicture {
            picture: self.state.new_from_same_surface(timestamp),
            backing_frame: self.backing_frame.clone(),
        }
    }

    pub(crate) fn surface(&self) -> &Surface<<V as VideoFrame>::MemDescriptor> {
        self.state.surface()
    }

    /// Returns the timestamp of this handle.
    fn timestamp(&self) -> u64 {
        self.state.timestamp()
    }

    /// The visible picture copied out of the surface with vaGetImage, or mapped with vaDeriveImage
    /// when the driver does not copy it, as rows without padding: luma, then interleaved chroma.
    fn read_back(&self) -> anyhow::Result<Vec<u8>> {
        let surface = self.surface();
        let fourcc = u32::from(self.backing_frame.fourcc());
        let sample_bytes = match fourcc {
            libva::VA_FOURCC_P010 => 2,
            _ => 1,
        };
        let format = libva::VAImageFormat {
            fourcc,
            byte_order: libva::VA_LSB_FIRST,
            bits_per_pixel: 12 * sample_bytes as u32,
            ..Default::default()
        };
        let visible = (self.display_resolution.width, self.display_resolution.height);
        let image = libva::Image::create_from(surface, format, surface.size(), visible)
            .or_else(|_| libva::Image::derive_from(surface, visible))
            .context("neither vaGetImage nor vaDeriveImage reads the surface")?;
        let (offsets, pitches) = (image.image().offsets, image.image().pitches);
        let data: &[u8] = image.as_ref();
        let (width, height) = (visible.0 as usize, visible.1 as usize);
        let planes = [
            (height, width * sample_bytes),
            (height.div_ceil(2), width.div_ceil(2) * 2 * sample_bytes),
        ];
        let mut picture = Vec::new();
        for (plane, (rows, row_bytes)) in planes.into_iter().enumerate() {
            for row in 0..rows {
                let start = offsets[plane] as usize + row * pitches[plane] as usize;
                let line = data
                    .get(start..start + row_bytes)
                    .ok_or_else(|| anyhow!("the driver's image is smaller than the picture"))?;
                picture.extend_from_slice(line);
            }
        }
        Ok(picture)
    }
}

pub struct VaapiBackend<V: VideoFrame> {
    pub display: Rc<Display>,
    /// Before `context`: the surfaces go first.
    surfaces: SurfaceCache<<V as VideoFrame>::MemDescriptor>,
    pub context: Rc<Context>,
    stream_info: StreamInfo,
    // TODO: We should try to support context reuse
    _supports_context_reuse: bool,
    _phantom_data: PhantomData<V>,
}

impl<V: VideoFrame> VaapiBackend<V> {
    pub(crate) fn new(display: Rc<libva::Display>, supports_context_reuse: bool) -> Self {
        let init_stream_info = StreamInfo {
            format: DecodedFormat::NV12,
            // Only until the first sequence. Drivers refuse a context below their minimum size:
            // Mesa's radeonsi takes 64x64 and up for H.264 and HEVC.
            coded_resolution: Resolution::from((320, 240)),
            display_resolution: Resolution::from((320, 240)),
            min_num_frames: 1,
        };
        let config = display
            .create_config(
                vec![libva::VAConfigAttrib {
                    type_: libva::VAConfigAttribType::VAConfigAttribRTFormat,
                    value: libva::VA_RT_FORMAT_YUV420,
                }],
                libva::VAProfile::VAProfileH264Main,
                libva::VAEntrypoint::VAEntrypointVLD,
            )
            .expect("Could not create initial VAConfig!");
        let context = display
            .create_context::<<V as VideoFrame>::MemDescriptor>(
                &config,
                init_stream_info.coded_resolution.width,
                init_stream_info.coded_resolution.height,
                None,
                true,
            )
            .expect("Could not create initial VAContext!");
        Self {
            display: display,
            surfaces: Default::default(),
            context: context,
            _supports_context_reuse: supports_context_reuse,
            stream_info: init_stream_info,
            _phantom_data: Default::default(),
        }
    }

    pub(crate) fn new_sequence<StreamData>(
        &mut self,
        stream_params: &StreamData,
    ) -> StatelessBackendResult<()>
    where
        for<'a> &'a StreamData: VaStreamInfo,
    {
        self.stream_info.display_resolution = Resolution::from(stream_params.visible_rect());
        self.stream_info.coded_resolution = stream_params.coded_size().clone();
        self.stream_info.min_num_frames = stream_params.min_num_surfaces();

        // 10-bit 4:2:0 streams decode into P010 surfaces; the other formats keep NV12, the one the
        // callers of this backend give frames in.
        let rt_format = stream_params.rt_format().unwrap_or(libva::VA_RT_FORMAT_YUV420);
        self.stream_info.format = match rt_format {
            libva::VA_RT_FORMAT_YUV420_10 => DecodedFormat::P010,
            _ => DecodedFormat::NV12,
        };

        // The frames of the new stream are new memory: the cache would only keep the old ones.
        self.surfaces.clear();

        // TODO: Handle context re-use
        let config = self
            .display
            .create_config(
                vec![libva::VAConfigAttrib {
                    type_: libva::VAConfigAttribType::VAConfigAttribRTFormat,
                    value: rt_format,
                }],
                stream_params.va_profile().map_err(|_| anyhow!("Could not get VAProfile!"))?,
                libva::VAEntrypoint::VAEntrypointVLD,
            )
            .map_err(|_| anyhow!("Could not create VAConfig!"))?;
        let context = self
            .display
            .create_context::<<V as VideoFrame>::MemDescriptor>(
                &config,
                self.stream_info.coded_resolution.width,
                self.stream_info.coded_resolution.height,
                None,
                true,
            )
            .map_err(|_| anyhow!("Could not create VAContext!"))?;
        self.context = context;

        Ok(())
    }

    /// A picture to decode into the next frame `alloc_cb` gives, on that frame's surface.
    pub(crate) fn new_va_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<V>,
    ) -> NewPictureResult<VaapiPicture<V>> {
        let frame = alloc_cb().ok_or(NewPictureError::OutOfOutputBuffers)?;
        let surface = self.surfaces.get(&frame, &self.display)?;
        Ok(VaapiPicture::new(timestamp, Rc::clone(&self.context), surface, frame))
    }

    /// Changes the visible area of the next pictures while keeping the current context.
    pub(crate) fn change_display_resolution(&mut self, display_resolution: Resolution) {
        self.stream_info.display_resolution = display_resolution;
    }

    pub(crate) fn process_picture<Codec: StatelessCodec>(
        &mut self,
        picture: VaapiPicture<V>,
    ) -> StatelessBackendResult<<Self as StatelessDecoderBackend>::Handle>
    where
        Self: StatelessDecoderBackendPicture<Codec>,
        for<'a> &'a Codec::FormatInfo: VaStreamInfo,
    {
        Ok(Rc::new(RefCell::new(VaapiDecodedHandle::new(
            picture,
            self.stream_info.display_resolution.clone(),
        )?)))
    }
}

/// Shortcut for pictures used for the VAAPI backend.
pub struct VaapiPicture<V: VideoFrame> {
    picture: Picture<PictureNew, SharedSurface<V::MemDescriptor>>,
    backing_frame: Arc<V>,
}

impl<V: VideoFrame> VaapiPicture<V> {
    fn new(
        timestamp: u64,
        context: Rc<Context>,
        surface: SharedSurface<V::MemDescriptor>,
        backing_frame: V,
    ) -> Self {
        Self {
            backing_frame: Arc::new(backing_frame),
            picture: Picture::new(timestamp, context, surface),
        }
    }

    pub fn surface(&self) -> &Surface<V::MemDescriptor> {
        self.picture.surface()
    }

    pub fn add_buffer(&mut self, buffer: Buffer) {
        self.picture.add_buffer(buffer)
    }
}

impl<V: VideoFrame> StatelessDecoderBackend for VaapiBackend<V> {
    type Handle = DecodedHandle<V>;

    fn stream_info(&self) -> Option<&StreamInfo> {
        Some(&self.stream_info)
    }

    fn reset_backend(&mut self) -> anyhow::Result<()> {
        //TODO(bchoobineh): Implement VAAPI DRC
        Ok(())
    }
}
