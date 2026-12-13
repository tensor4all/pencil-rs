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
/// this version no longer reads: see [`RETIRED_SCALAR_CODES`].
pub(crate) mod code {
    pub(crate) const I32: u64 = 5;
    pub(crate) const I64: u64 = 7;
    pub(crate) const F32: u64 = 9;
    pub(crate) const F64: u64 = 10;
    pub(crate) const COMPLEX_F32: u64 = 11;
    pub(crate) const COMPLEX_F64: u64 = 12;
}

/// Codes and widths of the scalars the supported set was narrowed away from:
/// `i8`, `u8`, `i16`, `u16`, `u32`, `u64`.
///
/// A reader that meets one reports [`crate::IoError::UnsupportedScalar`] rather
/// than a malformed-file error, because the metadata is intact and only the
/// scalar is gone.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
const RETIRED_SCALAR_CODES: [(u64, usize); 6] = [(1, 1), (2, 1), (3, 2), (4, 2), (6, 4), (8, 8)];

/// True when `code` names a scalar this version no longer reads.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn is_retired_scalar_code(code: u64) -> bool {
    retired_scalar_width(code).is_some()
}

/// The width a retired `code` was stored with.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn retired_scalar_width(code: u64) -> Option<usize> {
    RETIRED_SCALAR_CODES
        .iter()
        .find(|&&(retired, _)| retired == code)
        .map(|&(_, width)| width)
}

/// One row of the stable scalar code/width table.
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

/// The stable code/width table for the six supported scalar representations.
///
/// `IoElement`, the MPI catalog decoder and the HDF5 scalar selection all read
/// this one table, so the code/width pair a writer stores is the pair both
/// readers accept, and a new scalar is added in one place.
pub(crate) const SCALARS: [ScalarShape; 6] = [
    ScalarShape {
        code: code::I32,
        width: 4,
        #[cfg(feature = "hdf5")]
        complex: false,
    },
    ScalarShape {
        code: code::I64,
        width: 8,
        #[cfg(feature = "hdf5")]
        complex: false,
    },
    ScalarShape {
        code: code::F32,
        width: 4,
        #[cfg(feature = "hdf5")]
        complex: false,
    },
    ScalarShape {
        code: code::F64,
        width: 8,
        #[cfg(feature = "hdf5")]
        complex: false,
    },
    ScalarShape {
        code: code::COMPLEX_F32,
        width: 8,
        #[cfg(feature = "hdf5")]
        complex: true,
    },
    ScalarShape {
        code: code::COMPLEX_F64,
        width: 16,
        #[cfg(feature = "hdf5")]
        complex: true,
    },
];

/// The table row of one stable code, if the code is supported.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn scalar_shape(code: u64) -> Option<&'static ScalarShape> {
    SCALARS.iter().find(|shape| shape.code == code)
}

/// The canonical width of one supported code.
///
/// A `const` function so [`IoElement::WIDTH`] derives from the table instead of
/// restating it; a table row added without a matching implementation, or the
/// reverse, fails to compile.
const fn table_width(code: u64) -> usize {
    let mut index = 0;
    while index < SCALARS.len() {
        if SCALARS[index].code == code {
            return SCALARS[index].width;
        }
        index += 1;
    }
    panic!("scalar code is missing from the shared table")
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

impl_primitive!(i32, code::I32);
impl_primitive!(i64, code::I64);
impl_primitive!(f32, code::F32);
impl_primitive!(f64, code::F64);

impl sealed::Sealed for Complex<f32> {}
impl IoElement for Complex<f32> {
    const CODE: u64 = code::COMPLEX_F32;
    const WIDTH: usize = table_width(code::COMPLEX_F32);

    fn encode_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.re.to_bits().to_le_bytes());
        out.extend_from_slice(&self.im.to_bits().to_le_bytes());
    }

    fn decode_le(bytes: &[u8]) -> Self {
        let re = u32::from_le_bytes(bytes[..4].try_into().expect("validated complex width"));
        let im = u32::from_le_bytes(bytes[4..8].try_into().expect("validated complex width"));
        Self::new(f32::from_bits(re), f32::from_bits(im))
    }
}

impl sealed::Sealed for Complex<f64> {}
impl IoElement for Complex<f64> {
    const CODE: u64 = code::COMPLEX_F64;
    const WIDTH: usize = table_width(code::COMPLEX_F64);

    fn encode_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.re.to_bits().to_le_bytes());
        out.extend_from_slice(&self.im.to_bits().to_le_bytes());
    }

    fn decode_le(bytes: &[u8]) -> Self {
        let re = u64::from_le_bytes(bytes[..8].try_into().expect("validated complex width"));
        let im = u64::from_le_bytes(bytes[8..16].try_into().expect("validated complex width"));
        Self::new(f64::from_bits(re), f64::from_bits(im))
    }
}

#[cfg(feature = "mpi")]
fn canonical_dims<const N: usize, const M: usize>(
    extra: &[usize],
    pencil: &Pencil<N, M>,
) -> Result<Vec<usize>, IoError> {
    canonical_dims_with(extra, &pencil.local_shape_logical())
}

#[cfg(feature = "mpi")]
fn canonical_dims_with<const N: usize>(
    extra: &[usize],
    spatial: &[usize; N],
) -> Result<Vec<usize>, IoError> {
    let rank = extra.len().checked_add(N).ok_or(IoError::SizeLimit {
        what: "logical rank",
    })?;
    if rank == 0 || rank > crate::MAX_PROTOCOL_RANK {
        return Err(IoError::SizeLimit {
            what: "logical rank",
        });
    }
    let mut dims = Vec::new();
    dims.try_reserve_exact(rank)
        .map_err(|_| IoError::AllocationFailed {
            requested: rank * 8,
        })?;
    dims.extend_from_slice(extra);
    dims.extend_from_slice(spatial);
    Ok(dims)
}

#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn element_count(dims: &[usize]) -> Result<usize, IoError> {
    // Zero-first, like `ExtraShape::new`: a zero extent anywhere makes the
    // count zero, so an empty payload is accepted even when the remaining
    // extents would overflow a partial product.
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter().try_fold(1usize, |product, &extent| {
        product.checked_mul(extent).ok_or(IoError::SizeLimit {
            what: "element count",
        })
    })
}

/// The non-empty-shape acceptance predicate shared by the MPI v1 header and the
/// HDF5 metadata readers: `values` is non-empty, and either it contains a zero
/// extent or its product fits `u64`.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn valid_shape(values: &[u64]) -> bool {
    // Zero-first, like `element_count_u64`: a zero extent makes the product
    // zero before an earlier partial product can overflow.
    !values.is_empty()
        && (values.contains(&0)
            || values
                .iter()
                .copied()
                .try_fold(1u64, |product, value| product.checked_mul(value))
                .is_some())
}

/// The zero-first element count of wire-order extents.
///
/// A zero extent yields zero wherever it appears, and a nonzero product that
/// would overflow yields `None`; the MPI v1 header and the HDF5 metadata
/// readers share this rule.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn element_count_u64(mut dims: impl Iterator<Item = u64> + Clone) -> Option<u64> {
    if dims.clone().any(|extent| extent == 0) {
        return Some(0);
    }
    dims.try_fold(1u64, |product, extent| product.checked_mul(extent))
}

/// The axis-permutation acceptance predicate shared by the MPI v1 header and
/// the HDF5 metadata readers: `values` is a permutation of `0..n`.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn is_permutation(values: &[u64], n: usize) -> bool {
    if values.len() != n {
        return false;
    }
    // The protocol bounds every rank array by `MAX_PROTOCOL_RANK`.
    let mut seen = [false; crate::MAX_PROTOCOL_RANK];
    let Some(seen) = seen.get_mut(..n) else {
        return false;
    };
    for &value in values {
        let Ok(index) = usize::try_from(value) else {
            return false;
        };
        if index >= n || seen[index] {
            return false;
        }
        seen[index] = true;
    }
    true
}

/// One logical axis as a native C-order backend sees it.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
#[derive(Clone, Copy)]
pub(crate) struct NativeAxis<T> {
    /// Extent of the axis.
    pub(crate) extent: T,
    /// The spatial axis index, or `None` for an extra (non-spatial) axis.
    #[cfg(feature = "mpi")]
    pub(crate) spatial: Option<usize>,
}

/// The logical `[spatial..., extra...]` axes in native C order.
///
/// The in-memory payload is column-major, so logical axis 0 varies fastest,
/// while MPI subarrays and HDF5 dataspaces list the fastest axis last. Every
/// backend therefore describes the same payload by walking the reversed
/// logical axes; this is the one place that rule lives, and each caller only
/// converts `extent` to `c_int`/`hsize_t`.
#[cfg(any(feature = "mpi", feature = "hdf5"))]
pub(crate) fn native_axes<'a, T: Copy + 'a>(
    global: &'a [T],
    extra: &'a [T],
) -> impl Iterator<Item = NativeAxis<T>> + 'a {
    let spatial = global.len();
    (0..spatial + extra.len())
        .rev()
        .map(move |index| NativeAxis {
            extent: if index < spatial {
                global[index]
            } else {
                extra[index - spatial]
            },
            #[cfg(feature = "mpi")]
            spatial: (index < spatial).then_some(index),
        })
}

#[cfg(feature = "mpi")]
pub(crate) fn pack_view<T: IoElement, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<Vec<u8>, IoError> {
    let mut dims = canonical_dims(view.extra_shape().dimensions(), view.pencil())?;
    // Count in the canonical [extra..., spatial...] order so a zero extent is
    // reached before any overflowing partial product, then rotate to the v4
    // logical [spatial..., extra...] column-major payload order.
    let elements = element_count(&dims)?;
    let extra_rank = view.extra_shape().dimensions().len();
    dims.rotate_left(extra_rank);
    if elements != view.len() {
        return Err(IoError::InvalidInput(
            "view storage does not match logical shape",
        ));
    }
    let bytes = elements.checked_mul(T::WIDTH).ok_or(IoError::SizeLimit {
        what: "local payload bytes",
    })?;
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(bytes)
        .map_err(|_| IoError::AllocationFailed { requested: bytes })?;
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(dims.len())
        .map_err(|_| IoError::AllocationFailed {
            requested: dims.len() * std::mem::size_of::<usize>(),
        })?;
    indices.resize(dims.len(), 0);

    for flat in 0..elements {
        set_indices_column_major(flat, &dims, &mut indices);
        let spatial = std::array::from_fn(|axis| indices[axis]);
        let value = *view
            .get_local(&indices[N..], spatial)
            .ok_or(IoError::InvalidInput(
                "view index was outside its validated storage",
            ))?;
        value.encode_le(&mut packed);
    }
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
    extra_rank: usize,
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
    let mut logical_dims = canonical_dims_with(extra, logical_spatial)?;
    // Count in the canonical [extra..., spatial...] order so a zero extent is
    // reached before any overflowing partial product, then rotate to the v4
    // logical [spatial..., extra...] column-major payload order.
    let elements = element_count(&logical_dims)?;
    logical_dims.rotate_left(extra.len());
    let bytes = elements.checked_mul(T::WIDTH).ok_or(IoError::SizeLimit {
        what: "local payload bytes",
    })?;
    if packed.len() != bytes || destination_len != elements {
        return Err(IoError::InvalidFile {
            reason: "local staging length",
        });
    }

    let mut physical_dims = Vec::new();
    physical_dims
        .try_reserve_exact(logical_dims.len())
        .map_err(|_| IoError::AllocationFailed {
            requested: logical_dims.len() * std::mem::size_of::<usize>(),
        })?;
    physical_dims.extend_from_slice(physical_spatial);
    physical_dims.extend_from_slice(extra);

    let mut physical_indices = Vec::new();
    physical_indices
        .try_reserve_exact(physical_dims.len())
        .map_err(|_| IoError::AllocationFailed {
            requested: physical_dims.len() * std::mem::size_of::<usize>(),
        })?;
    physical_indices.resize(physical_dims.len(), 0);

    Ok(PhysicalDecodePlan {
        logical_dims,
        physical_dims,
        physical_indices,
        logical_spatial: [0usize; N],
        memory_to_logical,
        extra_rank: extra.len(),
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

        for (physical_flat, slot) in destination.iter_mut().enumerate() {
            *slot = self.decode_at(packed, physical_flat);
        }
    }

    /// Consumes this plan and decodes into the concatenation of member slices
    /// of equal length, in collection order.
    ///
    /// The combined logical shape must end with the member axis, so member `i`
    /// occupies combined physical indices `i * per_member ..`.
    ///
    /// # Panics
    ///
    /// Panics before any destination write if the payload length differs from
    /// the length validated during preparation. The caller must validate every
    /// member length beforehand; a mismatch in a later member panics only after
    /// earlier members have been written.
    pub(crate) fn decode_into_members<'b>(
        mut self,
        packed: &[u8],
        members: impl IntoIterator<Item = &'b mut [T]>,
        per_member: usize,
    ) {
        assert_eq!(packed.len(), self.bytes, "validated staging length changed");
        let mut seen = 0usize;
        for member in members {
            assert_eq!(member.len(), per_member, "validated member length changed");
            for (local, slot) in member.iter_mut().enumerate() {
                *slot = self.decode_at(packed, seen + local);
            }
            seen += per_member;
        }
        assert_eq!(seen, self.elements, "validated collection length changed");
    }

    fn decode_at(&mut self, packed: &[u8], physical_flat: usize) -> T {
        // Validated products and lengths bound all indices and byte ranges.
        set_indices_column_major(
            physical_flat,
            &self.physical_dims,
            &mut self.physical_indices,
        );

        for (memory_axis, &logical_axis) in self.memory_to_logical.iter().enumerate() {
            self.logical_spatial[logical_axis] = self.physical_indices[memory_axis];
        }

        // Validated products and lengths bound all indices and prefix strides.
        let spatial_rank = self.logical_dims.len() - self.extra_rank;
        let mut logical_flat = 0usize;
        let mut stride = 1usize;
        for (axis, &extent) in self.logical_dims.iter().enumerate() {
            let index = if axis < spatial_rank {
                self.logical_spatial[axis]
            } else {
                self.physical_indices[axis]
            };
            logical_flat += index * stride;
            stride *= extent;
        }

        let start = logical_flat * T::WIDTH;
        let end = start + T::WIDTH;
        T::decode_le(&packed[start..end])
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
            Self::Collection(collection) => {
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
                plan.decode_into_members(
                    packed,
                    collection
                        .members
                        .iter_mut()
                        .map(|view| view.as_mut_slice()),
                    per_member,
                );
            }
        }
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

#[cfg(feature = "mpi")]
fn set_indices_column_major(flat: usize, dims: &[usize], indices: &mut [usize]) {
    let mut remaining = flat;
    for axis in 0..dims.len() {
        indices[axis] = remaining % dims[axis];
        remaining /= dims[axis];
    }
}

// Unit tests live in `format/tests/mod.rs` so this module keeps production
// code only, as the shared Rust rules require for extracted unit-test modules.
#[cfg(test)]
mod tests;
