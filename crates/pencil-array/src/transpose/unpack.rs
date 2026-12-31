use super::{RegionWalk, copy_region_between, copy_region_payload};
use crate::transpose_kernel;
use std::sync::Mutex;
use threadteam::Exec;

// Two tasks reach tenferro-fft's MIN_PARALLEL_ELEMENTS (cpu/lanes.rs).
const MIN_ELEMENTS_PER_TASK: usize = 16 * 1024;

pub(crate) fn for_each_slab<T: Send>(
    exec: Exec<'_>,
    dst: &mut [T],
    slab_len: usize,
    copy: impl Fn(usize, &mut [T]) + Sync,
) {
    debug_assert!(dst.len().is_multiple_of(slab_len));
    let slabs = dst.len() / slab_len;
    let jobs = exec
        .budget()
        .get()
        .min(slabs)
        .min(dst.len() / MIN_ELEMENTS_PER_TASK);
    if jobs < 2 {
        copy(0, dst);
        return;
    }
    let per_job = slabs.div_ceil(jobs);
    let chunks = Mutex::new(dst.chunks_mut(per_job * slab_len).enumerate());
    exec.fork(slabs.div_ceil(per_job), |_, _| {
        let (i, part) = chunks.lock().unwrap().next().unwrap();
        copy(i * per_job, part);
    });
}

pub(crate) trait Unpack<T: Copy> {
    fn copy<const N: usize>(&mut self, region: Region<'_, T, N>, dst: &mut [T]);
}

pub(crate) struct Serial;

impl<T: Copy> Unpack<T> for Serial {
    fn copy<const N: usize>(&mut self, region: Region<'_, T, N>, dst: &mut [T]) {
        region.blocks(0, dst);
    }
}

pub(crate) struct Region<'a, T, const N: usize> {
    pub(super) src: &'a [T],
    pub(super) src_segment_start: usize,
    pub(super) src_block: usize,
    pub(super) dst_block: usize,
    pub(super) src_walk: Option<&'a RegionWalk<N>>,
    pub(super) dst_walk: &'a RegionWalk<N>,
}

impl<T: Copy, const N: usize> Region<'_, T, N> {
    fn blocks(&self, first: usize, dst: &mut [T]) {
        if self.dst_block == 0 {
            return;
        }
        let batches = dst.len() / self.dst_block;
        for i in 0..batches {
            let bounds = match transpose_kernel::batch_block_bounds(
                first + i,
                self.src_segment_start,
                self.src_block,
                i,
                0,
                self.dst_block,
            ) {
                Ok(bounds) => bounds,
                Err(_) => unreachable!("checked exchange preflight validated block bounds"),
            };
            let src = &self.src[bounds.src_start..bounds.src_end];
            let block = &mut dst[bounds.dst_start..bounds.dst_end];
            match self.src_walk {
                Some(walk) => copy_region_between(walk, self.dst_walk, src, block),
                None => copy_region_payload::<_, N, false>(self.dst_walk, src, block),
            }
        }
    }
}

impl<T: Copy + Send + Sync> Unpack<T> for Exec<'_> {
    fn copy<const N: usize>(&mut self, region: Region<'_, T, N>, dst: &mut [T]) {
        let walk = region.dst_walk;
        let elements = walk.outer_len * walk.run_len;
        let batches = dst.len() / region.dst_block;
        if self.is_serial() || elements * batches < 2 * MIN_ELEMENTS_PER_TASK {
            return region.blocks(0, dst);
        }
        if batches > 1 {
            return for_each_slab(self.reborrow(), dst, region.dst_block, |first, part| {
                region.blocks(first, part);
            });
        }
        let Some(split) =
            (match transpose_kernel::select_slab_split(&walk.extent, &walk.stride, walk.start) {
                Ok(split) => split,
                Err(_) => unreachable!("region walk extent and stride have equal length"),
            })
        else {
            return region.blocks(0, dst);
        };
        let bounds = match transpose_kernel::batch_block_bounds(
            0,
            region.src_segment_start,
            region.src_block,
            0,
            0,
            region.dst_block,
        ) {
            Ok(bounds) => bounds,
            Err(_) => unreachable!("checked exchange preflight validated block bounds"),
        };
        let region_src = &region.src[bounds.src_start..bounds.src_end];
        let dst = &mut dst[split.dst_start..split.dst_start + split.dst_len];
        let source = region.src_walk.copied().unwrap_or_else(|| walk.packed());
        for_each_slab(self.reborrow(), dst, split.slab, |first, part| {
            let count = part.len() / split.slab;
            let src_walk = source.slab(split.axis, first, count, 0);
            let dst_walk = walk.slab(
                split.axis,
                first,
                count,
                split.dst_start + first * split.slab,
            );
            copy_region_between(&src_walk, &dst_walk, region_src, part);
        });
    }
}

impl<const N: usize> RegionWalk<N> {
    fn packed(&self) -> Self {
        let mut stride = [0usize; N];
        let max_offset = match transpose_kernel::packed_walk_strides(&self.extent, &mut stride) {
            Ok(max_offset) => max_offset,
            Err(_) => unreachable!("region walk preflight bounds packed strides"),
        };
        Self {
            start: 0,
            stride,
            run_stride: 1,
            max_offset,
            ..*self
        }
    }

    fn slab(&self, axis: usize, first: usize, count: usize, base: usize) -> Self {
        let mut extent = self.extent;
        let summary = match transpose_kernel::slab_walk(
            &mut extent,
            &self.stride,
            self.start,
            self.outer_len,
            self.run_len,
            self.run_stride,
            self.max_offset,
            axis,
            first,
            count,
            base,
        ) {
            Ok(summary) => summary,
            Err(_) => unreachable!("slab walk indices are in bounds"),
        };
        Self {
            start: summary.start,
            extent,
            stride: self.stride,
            outer_len: summary.outer_len,
            run_len: summary.run_len,
            run_stride: summary.run_stride,
            max_offset: summary.max_offset,
        }
    }
}
