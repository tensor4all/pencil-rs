//! Partitioned MPI buffers whose segment bounds were checked as `usize`.
//!
//! The standard [`mpi::datatype::Partition`] adapters require the whole buffer
//! count to fit `mpi::Count`. A checked partition keeps the buffer length as
//! `usize`, so segment ends and the total length need not fit `mpi::Count`;
//! only the per-peer counts and displacements handled by MPI do.

use std::ffi::c_void;

use mpi::{
    Count,
    datatype::{
        AsDatatype, DatatypeRef, Equivalence, Partitioned, PartitionedBuffer, PartitionedBufferMut,
        Pointer, PointerMut, UserDatatype,
    },
};

fn assert_partition_bounds(len: usize, counts: &[Count], displacements: &[Count]) {
    assert_eq!(
        counts.len(),
        displacements.len(),
        "partition metadata lengths differ"
    );
    for (&count, &displacement) in counts.iter().zip(displacements) {
        assert!(
            count >= 0 && displacement >= 0,
            "partition count and displacement must be nonnegative"
        );
        let end = (displacement as usize)
            .checked_add(count as usize)
            .expect("partition segment end overflowed usize");
        assert!(end <= len, "partition segment exceeds buffer");
    }
}

pub(crate) trait SliceBorrow {
    type Elem;
    fn as_slice(&self) -> &[Self::Elem];
}

impl<T> SliceBorrow for &[T] {
    type Elem = T;
    fn as_slice(&self) -> &[T] {
        self
    }
}

impl<T> SliceBorrow for &mut [T] {
    type Elem = T;
    fn as_slice(&self) -> &[T] {
        self
    }
}

// Deliberately omits rsmpi `Collection` and `Buffer`, whose `count()` converts
// the aggregate buffer length to `mpi::Count` even when each peer segment fits.
pub(crate) struct PartitionBase<'a, B, D = ()> {
    buffer: B,
    counts: &'a [Count],
    displacements: &'a [Count],
    datatype: D,
}

pub(crate) type CheckedPartition<'a, T> = PartitionBase<'a, &'a [T]>;
pub(crate) type CheckedPartitionMut<'a, T> = PartitionBase<'a, &'a mut [T]>;
pub(crate) type DatatypePartition<'a, T> = PartitionBase<'a, &'a [T], &'a UserDatatype>;
pub(crate) type DatatypePartitionMut<'a, T> = PartitionBase<'a, &'a mut [T], &'a UserDatatype>;

impl<'a, B: SliceBorrow> PartitionBase<'a, B> {
    pub(crate) fn new(buffer: B, counts: &'a [Count], displacements: &'a [Count]) -> Self {
        assert_partition_bounds(buffer.as_slice().len(), counts, displacements);
        Self {
            buffer,
            counts,
            displacements,
            datatype: (),
        }
    }
}

impl<'a, B: SliceBorrow> PartitionBase<'a, B, &'a UserDatatype> {
    /// Builds a partition over `buffer` using a validated `datatype`.
    ///
    /// # Safety
    ///
    /// `datatype` must be committed and describe exactly one `B::Elem`:
    ///
    /// - its extent equals `size_of::<B::Elem>()`,
    /// - its true lower bound and true extent are nonnegative and lie within
    ///   one `B::Elem`,
    /// - a typemap touched by count `c` at displacement `d` stays inside the
    ///   initialized prefix of `buffer`; every segment end was checked as
    ///   `usize` against `buffer.len()`, so `d + c <= buffer.len()` suffices
    ///   when the extent is `size_of::<B::Elem>()`,
    /// - `B::Elem` has a correct unsafe `Equivalence` implementation, and
    ///   receive buffers are exclusively borrowed for the whole exchange.
    pub(crate) unsafe fn new(
        buffer: B,
        counts: &'a [Count],
        displacements: &'a [Count],
        datatype: &'a UserDatatype,
    ) -> Self {
        assert_partition_bounds(buffer.as_slice().len(), counts, displacements);
        Self {
            buffer,
            counts,
            displacements,
            datatype,
        }
    }
}

impl<B, D> Partitioned for PartitionBase<'_, B, D> {
    fn counts(&self) -> &[Count] {
        self.counts
    }

    fn displs(&self) -> &[Count] {
        self.displacements
    }
}

// SAFETY: the initialized slice supplies its own pointer and remains shared
// for this partition's lifetime; every segment was checked against its length.
unsafe impl<T: Equivalence> Pointer for CheckedPartition<'_, T> {
    fn pointer(&self) -> *const c_void {
        <[T] as Pointer>::pointer(self.buffer)
    }
}

// SAFETY: the initialized slice is exclusively borrowed for this partition's
// lifetime; every segment was checked against its length.
unsafe impl<T: Equivalence> PointerMut for CheckedPartitionMut<'_, T> {
    fn pointer_mut(&mut self) -> *mut c_void {
        <[T] as PointerMut>::pointer_mut(self.buffer)
    }
}

// SAFETY: the datatype comes from the same T slice that supplies the pointer.
// Correct Equivalence has rsmpi's slice layout contract, including array stride
// and a typemap that does not read uninitialized padding.
unsafe impl<B: SliceBorrow> AsDatatype for PartitionBase<'_, B>
where
    B::Elem: Equivalence,
{
    type Out = <B::Elem as Equivalence>::Out;

    fn as_datatype(&self) -> Self::Out {
        <[B::Elem] as AsDatatype>::as_datatype(self.buffer.as_slice())
    }
}

// SAFETY: the initialized slice supplies its own pointer and remains shared for
// this partition's lifetime; every segment was checked against its length.
unsafe impl<T> Pointer for DatatypePartition<'_, T> {
    fn pointer(&self) -> *const c_void {
        self.buffer.as_ptr().cast::<c_void>()
    }
}

// SAFETY: the initialized slice is exclusively borrowed for this partition's
// lifetime; every segment was checked against its length.
unsafe impl<T> PointerMut for DatatypePartitionMut<'_, T> {
    fn pointer_mut(&mut self) -> *mut c_void {
        self.buffer.as_mut_ptr().cast::<c_void>()
    }
}

// SAFETY: the constructor requires `datatype` to describe exactly one element
// for the same buffer, so the borrowed handle and pointer agree.
unsafe impl<'a, B> AsDatatype for PartitionBase<'a, B, &'a UserDatatype> {
    type Out = DatatypeRef<'a>;

    fn as_datatype(&self) -> Self::Out {
        self.datatype.as_ref()
    }
}

impl<B, D> PartitionedBuffer for PartitionBase<'_, B, D> where Self: Pointer + AsDatatype {}
impl<B, D> PartitionedBufferMut for PartitionBase<'_, B, D> where Self: PointerMut + AsDatatype {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_partitions_preserve_metadata_and_slice_pointers() {
        let buffer = [0u8; 4];
        let counts = [1, 0, 2];
        let displacements = [0, 4, 2];
        let partition = CheckedPartition::new(&buffer, &counts, &displacements);
        assert_eq!(partition.counts(), &counts);
        assert_eq!(partition.displs(), &displacements);
        assert_eq!(partition.pointer(), buffer.as_ptr().cast::<c_void>());

        let mut buffer = [0u8; 4];
        let expected_pointer = buffer.as_mut_ptr().cast::<c_void>();
        let mut partition = CheckedPartitionMut::new(&mut buffer, &counts, &displacements);
        assert_eq!(partition.counts(), &counts);
        assert_eq!(partition.displs(), &displacements);
        assert_eq!(partition.pointer_mut(), expected_pointer);
    }

    #[test]
    fn checked_partitions_accept_empty_buffers() {
        let buffer: [u8; 0] = [];
        let _ = CheckedPartition::new(&buffer, &[], &[]);
        let _ = CheckedPartition::new(&buffer, &[0], &[0]);

        let mut buffer: [u8; 0] = [];
        let _ = CheckedPartitionMut::new(&mut buffer, &[], &[]);
        let _ = CheckedPartitionMut::new(&mut buffer, &[0], &[0]);
    }

    #[test]
    fn partition_bounds_accept_total_above_count_max_without_payload() {
        let count = 1_500_000_000;
        let total = usize::try_from(3_000_000_000_u64).unwrap();
        assert_partition_bounds(total, &[count, count], &[0, count]);
    }

    #[test]
    fn checked_partitions_reject_invalid_metadata() {
        let cases: &[(&[Count], &[Count])] = &[
            (&[1], &[]),
            (&[], &[0]),
            (&[-1], &[0]),
            (&[0], &[-1]),
            (&[5], &[0]),
            (&[2], &[3]),
            (&[0], &[5]),
            (&[1_500_000_000], &[1_500_000_000]),
        ];

        for &(counts, displacements) in cases {
            assert!(
                std::panic::catch_unwind(|| {
                    let buffer = [0u8; 4];
                    let _ = CheckedPartition::new(&buffer, counts, displacements);
                })
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| {
                    let mut buffer = [0u8; 4];
                    let _ = CheckedPartitionMut::new(&mut buffer, counts, displacements);
                })
                .is_err()
            );
        }
    }
}
