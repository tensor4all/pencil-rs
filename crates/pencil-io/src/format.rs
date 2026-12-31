use std::convert::TryInto;

use num_complex::Complex;
#[cfg(feature = "mpi")]
use pencil_array::{Pencil, PencilArrayView, PencilArrayViewMut};

#[cfg(any(feature = "mpi", feature = "hdf5"))]
use crate::IoError;

mod sealed {
    pub trait Sealed {}
}

/// A sealed scalar representation supported by the native I/O backends.
///
/// Values are identified by a stable code and encoded in canonical
/// little-endian bytes.  The set intentionally excludes platform-sized and
/// user-defined types so equal-width values cannot be confused on disk.
///
/// ```
/// use num_complex::Complex;
/// use pencil_io::IoElement;
///
/// // The fixed v4 on-disk code and width each writer stores.
/// fn stored<T: IoElement>() -> (u64, usize) {
///     (T::CODE, T::WIDTH)
/// }
/// assert_eq!(stored::<i32>(), (5, 4));
/// assert_eq!(stored::<i64>(), (7, 8));
/// assert_eq!(stored::<f32>(), (9, 4));
/// assert_eq!(stored::<f64>(), (10, 8));
/// assert_eq!(stored::<Complex<f32>>(), (11, 8));
/// assert_eq!(stored::<Complex<f64>>(), (12, 16));
/// ```
///
/// The retired scalars no longer implement it:
///
/// ```compile_fail
/// fn storable<T: pencil_io::IoElement>() {}
/// storable::<u8>();
/// ```
pub trait IoElement: sealed::Sealed + Copy + 'static {
    /// Stable on-file type code.
    const CODE: u64;
    /// Number of canonical bytes per value.
    const WIDTH: usize;

    /// Appends one canonical little-endian value to `out`.
    fn encode_le(self, out: &mut Vec<u8>);

    /// Decodes one canonical little-endian value.
    fn decode_le(bytes: &[u8]) -> Self;
}

/// Fixed v4 on-disk scalar codes.
///
/// A published file keeps its type code forever, so these values never change
/// and are never renumbered. The retired codes `1, 2, 3, 4, 6, 8` named scalars
/// this version no longer reads: see `format_kernel::retired_scalar_width`.
pub(crate) mod code {
    pub(crate) const I32: u64 = 5;
    pub(crate) const I64: u64 = 7;
    pub(crate) const F32: u64 = 9;
    pub(crate) const F64: u64 = 10;
    pub(crate) const COMPLEX_F32: u64 = 11;
    pub(crate) const COMPLEX_F64: u64 = 12;
}

/// True when `code` names a scalar this version no longer reads: `i8`, `u8`,
/// `i16`, `u16`, `u32`, `u64`.
///
/// A reader that meets one reports [`crate::IoError::UnsupportedScalar`] rather
/// than a malformed-file error, because the metadata is intact and only the
/// scalar is gone.
#[cfg(feature = "hdf5")]
pub(crate) fn is_retired_scalar_code(code: u64) -> bool {
    retired_scalar_width(code).is_some()
}

/// The width a retired `code` was stored with.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn retired_scalar_width(code: u64) -> Option<usize> {
    crate::format_kernel::retired_scalar_width(code)
}

/// The 0-sentinel supported and retired table widths passed to
/// `mpi_protocol_kernel::scalar_status` (0 when the code is absent from that table).
#[cfg(feature = "mpi")]
pub(crate) fn scalar_table_widths(code: u64) -> (u64, u64) {
    let supported = scalar_shape(code).map_or(0, |shape| shape.width as u64);
    let retired = retired_scalar_width(code).map_or(0, |width| width as u64);
    (supported, retired)
}

/// One row of the stable scalar code/width table.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScalarShape {
    /// Stable on-file type code.
    pub(crate) code: u64,
    /// Number of canonical bytes per value.
    pub(crate) width: usize,
    /// True when the value is a complex scalar stored as two reals.
    #[cfg(feature = "hdf5")]
    pub(crate) complex: bool,
}

#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) const fn scalar_shape(code: u64) -> Option<ScalarShape> {
    let Some(width) = crate::scalar_code_kernel::scalar_width(code) else {
        return None;
    };
    Some(ScalarShape {
        code,
        width,
        #[cfg(feature = "hdf5")]
        complex: matches!(code, code::COMPLEX_F32 | code::COMPLEX_F64),
    })
}

/// The canonical width of one supported code.
///
/// A `const` function so [`IoElement::WIDTH`] derives from the kernel table
/// instead of restating it; an implementation whose code the table lacks fails
/// to compile.
const fn table_width(code: u64) -> usize {
    match crate::scalar_code_kernel::scalar_width(code) {
        Some(width) => width,
        None => panic!("scalar code is missing from the shared table"),
    }
}

macro_rules! impl_primitive {
    ($ty:ty, $code:expr) => {
        impl sealed::Sealed for $ty {}
        impl IoElement for $ty {
            const CODE: u64 = $code;
            const WIDTH: usize = table_width($code);

            fn encode_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }

            fn decode_le(bytes: &[u8]) -> Self {
                <$ty>::from_le_bytes(bytes.try_into().expect("validated scalar width"))
            }
        }
    };
}

impl sealed::Sealed for i32 {}
impl IoElement for i32 {
    const CODE: u64 = code::I32;
    const WIDTH: usize = table_width(code::I32);

    fn encode_le(self, out: &mut Vec<u8>) {
        crate::scalar_code_kernel::encode_i32_le(self, out)
    }

    fn decode_le(bytes: &[u8]) -> Self {
        crate::scalar_code_kernel::decode_i32_le(bytes)
    }
}

impl sealed::Sealed for i64 {}
impl IoElement for i64 {
    const CODE: u64 = code::I64;
    const WIDTH: usize = table_width(code::I64);

    fn encode_le(self, out: &mut Vec<u8>) {
        crate::scalar_code_kernel::encode_i64_le(self, out)
    }

    fn decode_le(bytes: &[u8]) -> Self {
        crate::scalar_code_kernel::decode_i64_le(bytes)
    }
}

impl_primitive!(f32, code::F32);
impl_primitive!(f64, code::F64);

macro_rules! impl_complex {
    ($real:ty, $bits:ty, $half:expr, $code:expr) => {
        impl sealed::Sealed for Complex<$real> {}
        impl IoElement for Complex<$real> {
            const CODE: u64 = $code;
            const WIDTH: usize = table_width($code);

            fn encode_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.re.to_bits().to_le_bytes());
                out.extend_from_slice(&self.im.to_bits().to_le_bytes());
            }

            fn decode_le(bytes: &[u8]) -> Self {
                let re = <$bits>::from_le_bytes(
                    bytes[..$half].try_into().expect("validated complex width"),
                );
                let im = <$bits>::from_le_bytes(
                    bytes[$half..$half * 2]
                        .try_into()
                        .expect("validated complex width"),
                );
                Self::new(<$real>::from_bits(re), <$real>::from_bits(im))
            }
        }
    };
}

impl_complex!(f32, u32, 4, code::COMPLEX_F32);
impl_complex!(f64, u64, 8, code::COMPLEX_F64);

#[cfg(feature = "mpi")]
impl<T: IoElement> crate::index_decode_kernel::LeDecode for T {
    #[inline]
    fn decode_le(bytes: &[u8]) -> Self {
        <T as IoElement>::decode_le(bytes)
    }
}

#[cfg(feature = "mpi")]
impl<T: IoElement> crate::index_decode_kernel::LeEncode for T {
    #[inline]
    fn encode_le(self, out: &mut Vec<u8>) {
        <T as IoElement>::encode_le(self, out)
    }
}

#[cfg(feature = "hdf5")]
impl<T: IoElement> crate::serial_layout_kernel::LeDecode for T {
    #[inline]
    fn decode_le(bytes: &[u8]) -> Self {
        <T as IoElement>::decode_le(bytes)
    }
}

#[cfg(feature = "hdf5")]
impl<T: IoElement> crate::serial_layout_kernel::LeEncode for T {
    #[inline]
    fn encode_le(self, out: &mut Vec<u8>) {
        <T as IoElement>::encode_le(self, out)
    }
}

#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn try_vec_cap<T>(len: usize) -> Result<Vec<T>, IoError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| IoError::AllocationFailed {
            requested: len.saturating_mul(std::mem::size_of::<T>()),
        })?;
    Ok(out)
}

#[cfg(feature = "mpi")]
pub(crate) fn try_vec_zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>, IoError> {
    let mut out = try_vec_cap(len)?;
    out.resize(len, T::default());
    Ok(out)
}

/// The canonical `[extra..., spatial...]` dims.
#[cfg(feature = "mpi")]
fn canonical_dims_with<const N: usize>(
    extra: &[usize],
    spatial: &[usize; N],
) -> Result<Vec<usize>, IoError> {
    dims_with(extra, spatial)
}

/// The v4 logical `[spatial..., extra...]` column-major payload dims.
#[cfg(feature = "mpi")]
fn logical_dims_with<const N: usize>(
    extra: &[usize],
    spatial: &[usize; N],
) -> Result<Vec<usize>, IoError> {
    dims_with(spatial, extra)
}

#[cfg(feature = "mpi")]
fn dims_with(first: &[usize], second: &[usize]) -> Result<Vec<usize>, IoError> {
    let rank =
        crate::index_decode_kernel::logical_rank(first.len(), second.len()).map_err(|_| {
            IoError::SizeLimit {
                what: "logical rank",
            }
        })?;
    let mut dims = try_vec_zeroed(rank)?;
    let Ok(()) = crate::index_decode_kernel::concat_dims(first, second, &mut dims) else {
        unreachable!("dims has the checked rank")
    };
    Ok(dims)
}

#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn element_count(dims: &[usize]) -> Result<usize, IoError> {
    crate::format_kernel::element_count(dims).map_err(|err| match err {
        crate::format_kernel::FormatKernelError::SizeOverflow => IoError::SizeLimit {
            what: "element count",
        },
    })
}

/// One logical axis as a native C-order backend sees it.
#[cfg(feature = "hdf5")]
#[derive(Clone, Copy)]
pub(crate) struct NativeAxis<T> {
    /// Extent of the axis.
    pub(crate) extent: T,
    /// The spatial axis index, or `None` for an extra (non-spatial) axis.
    #[cfg(feature = "parallel-hdf5")]
    pub(crate) spatial: Option<usize>,
}

/// The logical `[spatial..., extra...]` axes in native C order.
///
/// The in-memory payload is column-major, so logical axis 0 varies fastest,
/// while MPI subarrays and HDF5 dataspaces list the fastest axis last. Every
/// backend therefore describes the same payload by walking the reversed
/// logical axes; `serial_layout_kernel::native_axis_slot` is the one place that rule
/// lives, and each caller only converts `extent` to `c_int`/`hsize_t`.
#[cfg(feature = "hdf5")]
pub(crate) fn native_axes<'a, T: Copy + 'a>(
    global: &'a [T],
    extra: &'a [T],
) -> impl Iterator<Item = NativeAxis<T>> + 'a {
    use crate::serial_layout_kernel::{NativeAxisSlot, native_axis_slot};
    (0..global.len() + extra.len()).map(move |native_pos| {
        match native_axis_slot(global.len(), extra.len(), native_pos) {
            Some(NativeAxisSlot::Spatial { axis }) => NativeAxis {
                extent: global[axis],
                #[cfg(feature = "parallel-hdf5")]
                spatial: Some(axis),
            },
            Some(NativeAxisSlot::Extra { axis }) => NativeAxis {
                extent: extra[axis],
                #[cfg(feature = "parallel-hdf5")]
                spatial: None,
            },
            None => unreachable!("native position is below the total rank of two slices"),
        }
    })
}

/// The MPI byte-subarray words of one rank in native C order.
#[cfg(feature = "mpi")]
pub(crate) struct NativeSubarray {
    pub(crate) global: Vec<std::ffi::c_int>,
    pub(crate) local: Vec<std::ffi::c_int>,
    pub(crate) starts: Vec<std::ffi::c_int>,
}

/// The `rank` MPI byte-subarray words: the reversed logical axes, then the element byte axis
/// of `width` bytes (`mpi_protocol_kernel::mpi_subarray_words`).
#[cfg(feature = "mpi")]
pub(crate) fn native_subarray<const N: usize>(
    rank: usize,
    global: &[usize; N],
    extra: &[usize],
    local: &[usize; N],
    ranges: &[std::ops::Range<usize>; N],
    width: usize,
) -> Result<NativeSubarray, IoError> {
    use crate::mpi_protocol_kernel::SubarrayWordError;
    let mut sub = NativeSubarray {
        global: try_vec_zeroed(rank)?,
        local: try_vec_zeroed(rank)?,
        starts: try_vec_zeroed(rank)?,
    };
    let starts: [usize; N] = std::array::from_fn(|axis| ranges[axis].start);
    crate::mpi_protocol_kernel::mpi_subarray_words(
        global,
        extra,
        local,
        &starts,
        width,
        &mut sub.global,
        &mut sub.local,
        &mut sub.starts,
    )
    .map_err(|err| IoError::SizeLimit {
        what: match err {
            SubarrayWordError::GlobalDimension => "MPI global dimension",
            SubarrayWordError::LocalDimension => "MPI local dimension",
            SubarrayWordError::Start => "MPI subarray start",
            SubarrayWordError::ElementWidth => "MPI element width",
        },
    })?;
    Ok(sub)
}

#[cfg(feature = "mpi")]
pub(crate) fn pack_view<T: IoElement, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<Vec<u8>, IoError> {
    let dims = logical_dims_with(
        view.extra_shape().dimensions(),
        &view.pencil().local_shape_logical(),
    )?;
    // The zero-first count does not depend on the axis order.
    let elements = element_count(&dims)?;
    use crate::index_decode_kernel::PackBytesError;
    let bytes = crate::index_decode_kernel::checked_pack_bytes(elements, view.len(), T::WIDTH)
        .map_err(|err| match err {
            PackBytesError::StorageMismatch => {
                IoError::InvalidInput("view storage does not match logical shape")
            }
            PackBytesError::SizeLimit => IoError::SizeLimit {
                what: "local payload bytes",
            },
        })?;
    let mut packed = try_vec_cap(bytes)?;
    let mut indices = try_vec_zeroed(dims.len())?;
    let memory_to_logical: [usize; N] =
        std::array::from_fn(|axis| view.pencil().permutation().axes()[axis].index());
    let Ok(()) = crate::index_decode_kernel::pack_logical(
        &dims,
        &memory_to_logical,
        &mut indices,
        view.as_slice(),
        &mut packed,
    ) else {
        unreachable!("validated pack dimensions and lengths")
    };
    debug_assert_eq!(packed.len(), bytes);
    Ok(packed)
}

/// Validated layout metadata and scratch for one physical-order decode.
///
/// Retains neither the destination view nor the byte payload.
#[cfg(feature = "mpi")]
pub(crate) struct PhysicalDecodePlan<T: IoElement, const N: usize> {
    logical_dims: Vec<usize>,
    physical_dims: Vec<usize>,
    physical_indices: Vec<usize>,
    logical_spatial: [usize; N],
    memory_to_logical: [usize; N],
    elements: usize,
    bytes: usize,
    _element: std::marker::PhantomData<T>,
}

/// Validates a logical-order payload and allocates O(rank) decode scratch.
///
/// Leaves the destination unchanged and retains neither argument. Decode with
/// this payload and the original view's storage only after native cleanup and
/// the final collective gate have succeeded.
#[cfg(feature = "mpi")]
pub(crate) fn prepare_physical_decode<T: IoElement, const N: usize, const M: usize>(
    view: &PencilArrayViewMut<'_, T, N, M>,
    packed: &[u8],
) -> Result<PhysicalDecodePlan<T, N>, IoError> {
    prepare_physical_decode_with(
        view.extra_shape().dimensions(),
        &view.pencil().local_shape_logical(),
        &view.local_spatial_memory_shape(),
        std::array::from_fn(|axis| view.pencil().permutation().axes()[axis].index()),
        view.len(),
        packed,
    )
}

#[cfg(feature = "mpi")]
fn prepare_physical_decode_with<T: IoElement, const N: usize>(
    extra: &[usize],
    logical_spatial: &[usize; N],
    physical_spatial: &[usize; N],
    memory_to_logical: [usize; N],
    destination_len: usize,
    packed: &[u8],
) -> Result<PhysicalDecodePlan<T, N>, IoError> {
    let logical_dims = logical_dims_with(extra, logical_spatial)?;
    // The zero-first count does not depend on the axis order.
    let elements = element_count(&logical_dims)?;
    let bytes = elements.checked_mul(T::WIDTH).ok_or(IoError::SizeLimit {
        what: "local payload bytes",
    })?;
    if packed.len() != bytes || destination_len != elements {
        return Err(IoError::InvalidFile {
            reason: "local staging length",
        });
    }

    let mut physical_dims = try_vec_cap(logical_dims.len())?;
    physical_dims.extend_from_slice(physical_spatial);
    physical_dims.extend_from_slice(extra);

    let physical_indices = try_vec_zeroed(physical_dims.len())?;

    Ok(PhysicalDecodePlan {
        logical_dims,
        physical_dims,
        physical_indices,
        logical_spatial: [0usize; N],
        memory_to_logical,
        elements,
        bytes,
        _element: std::marker::PhantomData,
    })
}

#[cfg(feature = "mpi")]
impl<T: IoElement, const N: usize> PhysicalDecodePlan<T, N> {
    /// Consumes this plan and decodes directly into physical-order storage.
    ///
    /// The caller must supply the original payload and the original view's
    /// storage. Correct use performs no allocation or collective and returns
    /// no error.
    ///
    /// # Panics
    ///
    /// Panics before any destination write if either length differs from the
    /// length validated during preparation.
    pub(crate) fn decode_into(mut self, packed: &[u8], destination: &mut [T]) {
        // shortcut: equal-length substitutions are undetected; revisit if prepare/decode move to separate operations.
        assert_eq!(packed.len(), self.bytes, "validated staging length changed");
        assert_eq!(
            destination.len(),
            self.elements,
            "validated destination length changed"
        );

        self.decode_physical(packed, 0, destination);
    }

    /// Consumes this plan and decodes into the `count` member slices of
    /// `members`, each of `per_member` values, in collection order.
    ///
    /// The combined logical shape must end with the member axis, so member `i`
    /// occupies combined physical indices `i * per_member ..`
    /// (`index_decode_kernel::decode_members`).
    ///
    /// # Panics
    ///
    /// Panics before any destination write if the payload length or
    /// `count * per_member` differs from what preparation validated. The caller
    /// must validate every member length beforehand; a mismatch in a later
    /// member panics only after earlier members have been written.
    pub(crate) fn decode_into_members<S: crate::index_decode_kernel::MemberSlicesMut<T>>(
        mut self,
        packed: &[u8],
        members: &mut S,
        count: usize,
        per_member: usize,
    ) {
        assert_eq!(packed.len(), self.bytes, "validated staging length changed");
        assert_eq!(
            per_member.checked_mul(count),
            Some(self.elements),
            "validated collection length changed"
        );
        match crate::index_decode_kernel::decode_members(
            &self.physical_dims,
            &self.logical_dims,
            &self.memory_to_logical,
            &mut self.physical_indices,
            &mut self.logical_spatial,
            T::WIDTH,
            packed,
            members,
            count,
            per_member,
        ) {
            Ok(()) => {}
            Err(crate::index_decode_kernel::IndexDecodeKernelError::MemberLength) => {
                panic!("validated member length changed")
            }
            Err(_) => unreachable!("validated decode dimensions and lengths"),
        }
    }

    /// Decodes physical flat indices `first..first + destination.len()`.
    fn decode_physical(&mut self, packed: &[u8], first: usize, destination: &mut [T]) {
        // Validated products and lengths bound all indices and byte ranges.
        let Ok(()) = crate::index_decode_kernel::decode_run(
            &self.physical_dims,
            &self.logical_dims,
            &self.memory_to_logical,
            &mut self.physical_indices,
            &mut self.logical_spatial,
            T::WIDTH,
            packed,
            first,
            destination,
        ) else {
            unreachable!("validated decode dimensions and lengths")
        };
    }
}

/// Destination of one read: a single view or a collection of member views.
///
/// A collection carries the byte-staging reservation made by the collection
/// layer, so the native reader reuses that payload instead of allocating a
/// second one.
#[cfg(feature = "mpi")]
pub(crate) enum ReadTarget<'a, 'b, T: IoElement, const N: usize, const M: usize> {
    Single(PencilArrayViewMut<'a, T, N, M>),
    Collection(CollectionTarget<'a, 'b, T, N, M>),
}

#[cfg(feature = "mpi")]
pub(crate) struct CollectionTarget<'a, 'b, T: IoElement, const N: usize, const M: usize> {
    members: &'b mut [PencilArrayViewMut<'a, T, N, M>],
    extra: Vec<usize>,
    len: usize,
    staging: Vec<u8>,
}

#[cfg(feature = "mpi")]
impl<'a, 'b, T: IoElement, const N: usize, const M: usize> ReadTarget<'a, 'b, T, N, M> {
    /// Wraps a validated collection and its reserved byte staging.
    ///
    /// `extra` is the combined `[extra..., count]` shape and `len` the combined
    /// local element count.
    pub(crate) fn collection(
        members: &'b mut [PencilArrayViewMut<'a, T, N, M>],
        extra: Vec<usize>,
        len: usize,
        staging: Vec<u8>,
    ) -> Self {
        Self::Collection(CollectionTarget {
            members,
            extra,
            len,
            staging,
        })
    }

    pub(crate) fn first(&self) -> &PencilArrayViewMut<'a, T, N, M> {
        match self {
            Self::Single(view) => view,
            Self::Collection(collection) => {
                collection.members.first().expect("nonempty collection")
            }
        }
    }

    pub(crate) fn pencil(&self) -> &Pencil<N, M> {
        self.first().pencil()
    }

    pub(crate) fn extra(&self) -> &[usize] {
        match self {
            Self::Single(view) => view.extra_shape().dimensions(),
            Self::Collection(collection) => &collection.extra,
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Single(view) => view.len(),
            Self::Collection(collection) => collection.len,
        }
    }

    pub(crate) fn local_spatial_shape(&self) -> [usize; N] {
        self.first().local_spatial_shape()
    }

    /// Takes the reserved byte staging of a collection; a single view starts
    /// empty, so the reader's preparation agreement and allocation stay put.
    pub(crate) fn take_staging(&mut self) -> Vec<u8> {
        match self {
            Self::Single(_) => Vec::new(),
            Self::Collection(collection) => std::mem::take(&mut collection.staging),
        }
    }

    /// Validates the payload and allocates decode scratch for every member
    /// before any destination is touched.
    pub(crate) fn prepare(&self, packed: &[u8]) -> Result<PhysicalDecodePlan<T, N>, IoError> {
        #[cfg(test)]
        if PLAN_FAILURE.with(std::cell::Cell::get) {
            return Err(IoError::AllocationFailed { requested: 8 });
        }
        if let Self::Collection(collection) = self {
            validate_members(collection)?;
        }
        let first = self.first();
        prepare_physical_decode_with(
            self.extra(),
            &first.pencil().local_shape_logical(),
            &first.local_spatial_memory_shape(),
            std::array::from_fn(|axis| first.pencil().permutation().axes()[axis].index()),
            self.len(),
            packed,
        )
    }

    /// Publishes the payload into every destination. Performs no allocation,
    /// collective, or fallible operation.
    pub(crate) fn commit(self, plan: PhysicalDecodePlan<T, N>, packed: &[u8]) {
        match self {
            Self::Single(mut view) => plan.decode_into(packed, view.as_mut_slice()),
            Self::Collection(mut collection) => {
                let per_member = collection.members.first().map_or(0, |view| view.len());
                // Check every member before touching the first one.
                assert!(
                    collection
                        .members
                        .iter()
                        .all(|view| view.len() == per_member)
                        && per_member.checked_mul(collection.members.len()) == Some(collection.len),
                    "validated collection lengths changed"
                );
                let count = collection.members.len();
                plan.decode_into_members(packed, &mut collection.members, count, per_member);
            }
        }
    }
}

#[cfg(feature = "mpi")]
impl<T, const N: usize, const M: usize> crate::index_decode_kernel::MemberSlicesMut<T>
    for &mut [PencilArrayViewMut<'_, T, N, M>]
{
    fn member_mut(&mut self, index: usize) -> &mut [T] {
        self[index].as_mut_slice()
    }
}

/// Rechecks every member length and the combined shape product before decode.
#[cfg(feature = "mpi")]
fn validate_members<T: IoElement, const N: usize, const M: usize>(
    collection: &CollectionTarget<'_, '_, T, N, M>,
) -> Result<(), IoError> {
    let (member_count, member_extra) = collection
        .extra
        .split_last()
        .ok_or(IoError::InvalidInput("collection member shape"))?;
    let mut total = 0usize;
    for view in collection.members.iter() {
        let dims = canonical_dims_with(member_extra, &view.pencil().local_shape_logical())?;
        let elements = element_count(&dims)?;
        if elements != view.len() {
            return Err(IoError::InvalidInput("collection member storage"));
        }
        total = total.checked_add(elements).ok_or(IoError::SizeLimit {
            what: "element count",
        })?;
    }
    if *member_count != collection.members.len() {
        return Err(IoError::InvalidInput("collection member count"));
    }
    if total != collection.len {
        return Err(IoError::InvalidInput("collection member count"));
    }
    Ok(())
}

#[cfg(all(test, feature = "mpi"))]
thread_local! {
    /// Test-only injection of a decode-plan preparation failure on this rank.
    pub(crate) static PLAN_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// Unit tests live in `format/tests/mod.rs` so this module keeps production
// code only, as the shared Rust rules require for extracted unit-test modules.
#[cfg(test)]
mod tests;
