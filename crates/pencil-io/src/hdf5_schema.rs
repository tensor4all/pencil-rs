//! HDF5 dataset schema shared by the serial and parallel backends.

use std::{ffi::CStr, ptr};

use hdf5_metno_sys::{
    h5::hsize_t,
    h5a,
    h5i::hid_t,
    h5p::H5P_DEFAULT,
    h5s::{self, H5S_MAX_RANK},
    h5t,
};

use crate::schema_kernel::{CommitStateKernel, commit_state};
use crate::{FORMAT_VERSION, INCOMPLETE_MARKER, IoError, MAX_PROTOCOL_RANK};

pub(crate) const ATTR_VERSION: &CStr = c"pencil_io_version";
pub(crate) const ATTR_COMMIT: &CStr = c"pencil_io_commit";
pub(crate) const ATTR_N: &CStr = c"pencil_io_n";
pub(crate) const ATTR_TYPE: &CStr = c"pencil_io_type";
pub(crate) const ATTR_WIDTH: &CStr = c"pencil_io_width";
pub(crate) const ATTR_EXTRA_RANK: &CStr = c"pencil_io_extra_rank";
pub(crate) const ATTR_EXTRA: &CStr = c"pencil_io_extra_shape";
pub(crate) const ATTR_GLOBAL: &CStr = c"pencil_io_global_shape";
pub(crate) const ATTR_GRID: &CStr = c"pencil_io_writer_grid";
pub(crate) const ATTR_PERM: &CStr = c"pencil_io_writer_permutation";

macro_rules! attributes {
    ($($variant:ident => $name:ident),+ $(,)?) => {
        /// The ten attributes of the v4 metadata schema, in write and read order.
        #[derive(Clone, Copy, PartialEq, Eq)]
        pub(crate) enum Attribute {
            $($variant,)+
        }

        impl Attribute {
            pub(crate) const ALL: [Self; 10] = [$(Self::$variant,)+];

            pub(crate) fn name(self) -> &'static CStr {
                match self {
                    $(Self::$variant => $name,)+
                }
            }
        }
    };
}

attributes! {
    Version => ATTR_VERSION,
    Commit => ATTR_COMMIT,
    Rank => ATTR_N,
    TypeCode => ATTR_TYPE,
    Width => ATTR_WIDTH,
    ExtraRank => ATTR_EXTRA_RANK,
    ExtraShape => ATTR_EXTRA,
    GlobalShape => ATTR_GLOBAL,
    WriterGrid => ATTR_GRID,
    WriterPermutation => ATTR_PERM,
}

impl Attribute {
    /// The extra shape exists only when the extra rank is nonzero; every other
    /// attribute is always present.
    pub(crate) fn present(self, extra_rank: usize) -> bool {
        self != Self::ExtraShape || extra_rank > 0
    }

    /// Expected and maximum read lengths for spatial rank `n` and extra rank
    /// `er`. The writer grid has no fixed length and may be empty.
    pub(crate) fn read_len(self, n: usize, er: usize) -> (Option<usize>, usize) {
        match self {
            Self::ExtraShape => (Some(er), er),
            Self::GlobalShape | Self::WriterPermutation => (Some(n), n),
            Self::WriterGrid => (None, MAX_PROTOCOL_RANK),
            _ => (Some(1), 1),
        }
    }
}

/// One attribute's write value or read-side expectation. `None` means the
/// reader makes no check for that attribute; the catalogs only expect the
/// version.
#[derive(Clone, Copy)]
enum Slot<'a> {
    None,
    Scalar(u64),
    Values(&'a [u64]),
    Shape(&'a [usize]),
}

/// Values of the ten schema attributes. Writers use [`Self::for_write`];
/// readers use [`Self::expected`] or [`Self::version_only`] and [`Self::matches`].
pub(crate) struct Metadata<'a> {
    slots: [Slot<'a>; 10],
}

impl<'a> Metadata<'a> {
    pub(crate) fn for_write(
        rank: u64,
        type_code: u64,
        width: u64,
        extra: &'a [u64],
        global: &'a [u64],
        grid: &'a [u64],
        permutation: &'a [u64],
    ) -> Self {
        Self {
            slots: [
                Slot::Scalar(FORMAT_VERSION),
                Slot::Scalar(INCOMPLETE_MARKER),
                Slot::Scalar(rank),
                Slot::Scalar(type_code),
                Slot::Scalar(width),
                Slot::Scalar(extra.len() as u64),
                Slot::Values(extra),
                Slot::Values(global),
                Slot::Values(grid),
                Slot::Values(permutation),
            ],
        }
    }

    pub(crate) fn expected(
        rank: u64,
        type_code: u64,
        width: u64,
        extra_rank: u64,
        extra: &'a [usize],
        global: &'a [usize],
    ) -> Self {
        Self {
            slots: [
                Slot::Scalar(FORMAT_VERSION),
                Slot::None,
                Slot::Scalar(rank),
                Slot::Scalar(type_code),
                Slot::Scalar(width),
                Slot::Scalar(extra_rank),
                Slot::Shape(extra),
                Slot::Shape(global),
                Slot::None,
                Slot::None,
            ],
        }
    }

    #[cfg(any(test, feature = "parallel-hdf5"))]
    pub(crate) fn version_only() -> Self {
        let mut slots = [Slot::None; 10];
        slots[Attribute::Version as usize] = Slot::Scalar(FORMAT_VERSION);
        Self { slots }
    }

    pub(crate) fn value(&self, attribute: Attribute) -> &[u64] {
        match &self.slots[attribute as usize] {
            Slot::Scalar(value) => std::slice::from_ref(value),
            Slot::Values(values) => values,
            Slot::None | Slot::Shape(_) => &[],
        }
    }

    /// True when `read` satisfies the expectation for `attribute`, or when the
    /// reader has no expectation for it.
    pub(crate) fn matches(&self, attribute: Attribute, read: &[u64]) -> bool {
        match &self.slots[attribute as usize] {
            Slot::None => true,
            Slot::Scalar(expected) => crate::serial_layout_kernel::scalar_matches(read, *expected),
            Slot::Values(expected) => read.iter().copied().eq(expected.iter().copied()),
            Slot::Shape(expected) => crate::schema_kernel::same_extents(read, expected),
        }
    }

    pub(crate) fn matches_scalar(&self, attribute: Attribute, value: u64) -> bool {
        self.matches(attribute, &[value])
    }

    /// Composed 5-attribute scalar view check (`Attributes.matchesView`), short-circuiting in
    /// attribute order.
    #[cfg(feature = "parallel-hdf5")]
    pub(crate) fn matches_view(
        &self,
        version: &[u64],
        rank: &[u64],
        type_code: &[u64],
        width: &[u64],
        extra_rank: &[u64],
    ) -> bool {
        self.matches(Attribute::Version, version)
            && self.matches(Attribute::Rank, rank)
            && self.matches(Attribute::TypeCode, type_code)
            && self.matches(Attribute::Width, width)
            && self.matches(Attribute::ExtraRank, extra_rank)
    }

    /// Every expectation holds the current `FORMAT_VERSION`, so the version check needs no `self`.
    pub(crate) fn check_retired_scalar(version: &[u64], type_code: u64) -> Result<bool, IoError> {
        crate::serial_layout_kernel::check_retired_scalar(
            version,
            crate::format::is_retired_scalar_code(type_code),
        )
        .map_err(|_| IoError::UnsupportedScalar { code: type_code })
    }
}

pub(crate) struct ScalarSpec {
    pub(crate) base: hid_t,
    pub(crate) complex: bool,
    pub(crate) width: usize,
}

/// Maps a sealed `IoElement` type code to its canonical HDF5 scalar.
pub(crate) fn scalar_spec(code: u64) -> Option<ScalarSpec> {
    use hdf5_metno::globals::*;
    let shape = crate::format::scalar_shape(code)?;
    let base = match shape.code {
        5 => *H5T_STD_I32LE,
        7 => *H5T_STD_I64LE,
        9 | 11 => *H5T_IEEE_F32LE,
        10 | 12 => *H5T_IEEE_F64LE,
        _ => return None,
    };
    Some(ScalarSpec {
        base,
        complex: shape.complex,
        width: shape.width,
    })
}

pub(crate) fn type_from_kind_with(
    code: u64,
    width: usize,
    pack: bool,
    on_close_err: impl FnOnce(),
) -> Result<hid_t, (&'static str, i32)> {
    let create_err = "HDF5 serial datatype create";
    let spec = scalar_spec(code)
        .filter(|s| s.width == width)
        .ok_or((create_err, -1))?;
    hdf5_metno::sync::sync(|| {
        // SAFETY: predefined scalar IDs are initialized by globals; static field
        // names are NUL-terminated and offsets/widths match `spec.width`.
        unsafe {
            if !spec.complex {
                let id = h5t::H5Tcopy(spec.base);
                return if id < 0 {
                    Err((create_err, id as i32))
                } else {
                    Ok(id)
                };
            }
            let compound = h5t::H5Tcreate(h5t::H5T_class_t::H5T_COMPOUND, width);
            if compound < 0 {
                return Err((create_err, compound as i32));
            }
            let err = match h5t::H5Tinsert(compound, c"r".as_ptr().cast(), 0, spec.base) {
                c if c < 0 => Some(c),
                _ => match h5t::H5Tinsert(compound, c"i".as_ptr().cast(), width / 2, spec.base) {
                    c if c < 0 => Some(c),
                    _ if pack => {
                        let c = h5t::H5Tpack(compound);
                        (c < 0).then_some(c)
                    }
                    _ => None,
                },
            };
            if let Some(err) = err {
                if h5t::H5Tclose(compound) < 0 {
                    on_close_err();
                }
                return Err(("HDF5 serial complex datatype", err));
            }
            Ok(compound)
        }
    })
}

pub(crate) fn copy_u64_type() -> Result<hid_t, i32> {
    hdf5_metno::sync::sync(|| {
        // SAFETY: `H5T_STD_U64LE` is initialized by globals; `H5Tcopy` returns a new owned handle.
        let id = unsafe { h5t::H5Tcopy(*hdf5_metno::globals::H5T_STD_U64LE) };
        if id < 0 { Err(id as i32) } else { Ok(id) }
    })
}

pub(crate) fn attr_exists(obj: hid_t, name: &CStr) -> Result<bool, i32> {
    hdf5_metno::sync::sync(|| {
        // SAFETY: `obj` and `name` are live and valid for this query.
        let code = unsafe { h5a::H5Aexists(obj, name.as_ptr()) };
        if code < 0 { Err(code) } else { Ok(code > 0) }
    })
}

pub(crate) fn attr_create(
    obj: hid_t,
    name: &CStr,
    datatype: hid_t,
    space: hid_t,
) -> Result<hid_t, i32> {
    hdf5_metno::sync::sync(|| {
        // SAFETY: all identifiers and `name` are live; returns a new owned handle.
        let id = unsafe {
            h5a::H5Acreate2(
                obj,
                name.as_ptr(),
                datatype,
                space,
                H5P_DEFAULT,
                H5P_DEFAULT,
            )
        };
        if id < 0 { Err(id as i32) } else { Ok(id) }
    })
}

pub(crate) fn space_shape(space: hid_t) -> Result<Vec<hsize_t>, (&'static str, i32)> {
    hdf5_metno::sync::sync(|| {
        // SAFETY: `space` is live; rank is bounded by `H5S_MAX_RANK` before reading extents.
        unsafe {
            let rank = h5s::H5Sget_simple_extent_ndims(space);
            if !(0..=H5S_MAX_RANK as i32).contains(&rank) {
                return Err(("HDF5 native rank", rank.min(-1)));
            }
            let n = rank as usize;
            let mut dims = Vec::new();
            dims.try_reserve_exact(n)
                .map_err(|_| ("HDF5 native dimensions", -1))?;
            dims.resize(n, 0);
            let actual = h5s::H5Sget_simple_extent_dims(space, dims.as_mut_ptr(), ptr::null_mut());
            if actual != rank {
                Err(("HDF5 native dimensions", actual.min(-1)))
            } else {
                Ok(dims)
            }
        }
    })
}

pub(crate) fn attribute_length<D: Copy>(
    shape: &[D],
    is_scalar: impl FnOnce() -> bool,
    expected_len: Option<usize>,
    max_len: usize,
    to_len: impl FnOnce(D) -> Result<usize, IoError>,
) -> Result<usize, IoError> {
    let mismatch = || IoError::MetadataMismatch {
        field: "HDF5 attribute type or shape",
    };
    let len = match shape {
        [] if is_scalar() => 1,
        [dim] => to_len(*dim)?,
        _ => return Err(mismatch()),
    };
    if len <= max_len && expected_len.is_none_or(|expected| expected == len) {
        Ok(len)
    } else {
        Err(mismatch())
    }
}

/// Writer provenance: a bounded positive grid and an axis permutation.
pub(crate) fn valid_writer_provenance(
    grid: &[u64],
    permutation: &[u64],
    spatial_rank: usize,
) -> bool {
    crate::schema_kernel::check_writer_grid(grid, spatial_rank).is_ok()
        && crate::format_kernel::is_permutation(permutation, spatial_rank)
}

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "parallel-hdf5"), allow(dead_code))]
pub(crate) enum ShapeRule {
    Elements,
    Bytes,
}

pub(crate) struct ShapeMetadata<'a> {
    pub(crate) extra: &'a [u64],
    pub(crate) global: &'a [u64],
    pub(crate) grid: &'a [u64],
    pub(crate) permutation: &'a [u64],
    pub(crate) spatial_rank: usize,
    pub(crate) width: u64,
    pub(crate) rule: ShapeRule,
}

pub(crate) fn accept_commit(commit: u64) -> Result<(), IoError> {
    match commit_state(commit) {
        CommitStateKernel::Complete => Ok(()),
        CommitStateKernel::Incomplete => Err(IoError::IncompleteFile),
        CommitStateKernel::Invalid => Err(IoError::InvalidFile {
            reason: "HDF5 commit marker",
        }),
    }
}

pub(crate) fn metadata_acceptance(
    expected: &Metadata<'_>,
    shape: ShapeMetadata<'_>,
) -> Result<(), IoError> {
    let bytes_ok = crate::serial_layout_kernel::shape_bytes_fit(
        crate::format_kernel::element_count_u64_two(shape.global, shape.extra),
        matches!(shape.rule, ShapeRule::Bytes),
        shape.width,
    );
    let rank_ok = !matches!(shape.rule, ShapeRule::Bytes)
        || crate::schema_kernel::combined_rank_in_range(
            shape.global.len() as u64,
            shape.extra.len() as u64,
        );
    if !bytes_ok
        || !rank_ok
        || !crate::format_kernel::valid_shape(shape.global)
        || !expected.matches(Attribute::GlobalShape, shape.global)
        || !expected.matches(Attribute::ExtraShape, shape.extra)
        || !valid_writer_provenance(shape.grid, shape.permutation, shape.spatial_rank)
    {
        return Err(IoError::MetadataMismatch {
            field: "shape or writer provenance",
        });
    }
    Ok(())
}
