use super::{RegionWalk, copy_region_between, copy_region_payload};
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
    pub(super) src_block: usize,
    pub(super) dst_block: usize,
    pub(super) src_walk: Option<&'a RegionWalk<N>>,
    pub(super) dst_walk: &'a RegionWalk<N>,
}

impl<T: Copy, const N: usize> Region<'_, T, N> {
    fn blocks(&self, first: usize, dst: &mut [T]) {
        for (i, block) in dst.chunks_exact_mut(self.dst_block).enumerate() {
            let src = &self.src[(first + i) * self.src_block..];
            match self.src_walk {
                Some(walk) => copy_region_between(walk, self.dst_walk, src, block),
                None => {
                    copy_region_payload::<_, N, false>(self.dst_walk, &src[..self.src_block], block)
                }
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
        let Some(axis) = (0..N).max_by_key(|&i| walk.stride[i]) else {
            return region.blocks(0, dst);
        };
        // ponytail: keep scattered writes serial when no outer slabs can be split.
        if walk.extent[axis] < 2 {
            return region.blocks(0, dst);
        }
        let slab = walk.stride[axis];
        let start = walk.start / slab * slab;
        let dst = &mut dst[start..start + walk.extent[axis] * slab];
        let source = region.src_walk.copied().unwrap_or_else(|| walk.packed());
        for_each_slab(self.reborrow(), dst, slab, |first, part| {
            let count = part.len() / slab;
            let src_walk = source.slab(axis, first, count, 0);
            let dst_walk = walk.slab(axis, first, count, start + first * slab);
            copy_region_between(&src_walk, &dst_walk, region.src, part);
        });
    }
}

impl<const N: usize> RegionWalk<N> {
    fn packed(&self) -> Self {
        let mut len = 1;
        let stride = self.extent.map(|extent| {
            let stride = len;
            len *= extent;
            stride
        });
        Self {
            start: 0,
            stride,
            run_stride: 1,
            max_offset: len - 1,
            ..*self
        }
    }

    fn slab(&self, axis: usize, first: usize, count: usize, base: usize) -> Self {
        let mut walk = *self;
        walk.start = self.start + first * self.stride[axis] - base;
        walk.max_offset -= (self.extent[axis] - first - count) * self.stride[axis] + base;
        walk.extent[axis] = count;
        if axis == 0 {
            walk.run_len = count;
        } else {
            walk.outer_len = self.outer_len / self.extent[axis] * count;
        }
        walk
    }
}
