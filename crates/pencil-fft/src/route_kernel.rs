//! Standalone distributed FFT axis, route, fold, wire-word and descriptor kernels
//! (`PencilSpec.Impl.FftRouteKernel`).

pub enum RouteKernelError {
    InvalidAxis {
        axis: isize,
    },
    DuplicateAxis {
        axis: usize,
    },
    PreparationFailed,
    LengthMismatch,
    InvalidKinds {
        axes: usize,
        actual: usize,
    },
    InvalidAxisIndex,
    InvalidDimensions,
    ZeroGlobalExtent {
        axis: usize,
    },
    InvalidInputLayout,
    InvalidShape,
    /// A `shape` a plan does not take, or one that pads or crops.
    PaddedShape,
}

/// Why a run's options are rejected.
pub enum RunOptionsKernelError {
    InPlaceOverlap,
    OverlapWithoutPointToPoint,
}

/// Why a caller's engine is rejected.
pub enum EngineKernelError {
    Broken,
    MultiThreadedFftw,
    UnknownProvider,
}

/// Which endpoint of a real plan is the caller's canonical input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orientation {
    /// `rfftn`: the real input is canonical and the real axis is transformed
    /// first.
    R2c,
    /// `irfftn`: the complex input is canonical and the real axis is
    /// transformed last.
    C2r,
}

/// The transport of one stage transition.
pub enum TransitionKind {
    Identity,
    Local,
    Distributed,
}

/// The FFT provider a plan records: the CPU, or FFTW with its planning rigor
/// and thread count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendSpec {
    pub fftw: bool,
    pub measure: bool,
    pub threads: usize,
}

/// The descriptor record of one logical axis.
#[derive(Clone, Copy)]
pub enum AxisTransform {
    Untransformed,
    /// A complex FFT, including the real axis of an R2C or C2R plan.
    Fourier,
    /// A real-to-real transform; the payload is the `tenferro_fft::R2rKind`
    /// discriminant.
    R2r(u64),
    Hartley,
}

/// The real boundary of a real plan: its orientation, its real axis and the real length.
#[derive(Clone, Copy)]
pub struct RequestedBoundary {
    pub orientation: Orientation,
    pub axis: usize,
    pub n: usize,
}

/// The descriptor words after the axis words, before `fill_descriptor` derives
/// the value words from `orientation` and `complex`.
#[derive(Clone, Copy)]
pub struct DescriptorOptions {
    pub orientation: Option<Orientation>,
    /// Whether an R2R or DHT plan transforms complex values.
    pub complex: bool,
    pub real_axis: usize,
    pub real_len: usize,
    pub norm: u64,
    pub method: u64,
    pub permute: bool,
    pub backend: [u64; 3],
    pub tag: u64,
}

// Schema 5 ranks return early on empty collections, before engine agreement.
pub const DESCRIPTOR_SCHEMA: u64 = 6;

/// Resolves one signed axis against `rank` axes; negative axes count from `rank`.
pub fn resolve_axis(rank: usize, axis: isize) -> Option<usize> {
    if axis < 0 {
        if rank <= isize::MAX as usize {
            let resolved = rank as isize + axis;
            if resolved >= 0 {
                return Some(resolved as usize);
            }
        }
        None
    } else if (axis as usize) < rank {
        Some(axis as usize)
    } else {
        None
    }
}

fn clear_flags(flags: &mut [bool]) {
    let mut index = 0;
    while index < flags.len() {
        flags[index] = false;
        index += 1;
    }
}

fn clear_option_usize(out: &mut [Option<usize>]) {
    let mut index = 0;
    while index < out.len() {
        // Pinned Aeneas extracts `out[index] = None` as a `()` write.
        out[index].take();
        index += 1;
    }
}

// Requires every listed axis to be below `out.len()`.
fn bind_kind_indices(listed_axes: &[usize], single: bool, out: &mut [Option<usize>]) {
    let mut index = 0;
    while index < listed_axes.len() {
        out[listed_axes[index]] = Some(if single { 0 } else { index });
        index += 1;
    }
}

// Requires every listed axis to be below `out.len()`.
fn set_listed_flags(listed_axes: &[usize], out: &mut [bool]) {
    let mut index = 0;
    while index < listed_axes.len() {
        out[listed_axes[index]] = true;
        index += 1;
    }
}

/// Writes, for each axis, the index into the R2R kind list that applies to it: `0` for one
/// shared kind, the listed position otherwise, `None` for an axis that is not listed.
/// `out_kind_index` is unchanged on `Err`.
pub fn assign_r2r_kind_indices(
    listed_axes: &[usize],
    kinds_len: usize,
    out_kind_index: &mut [Option<usize>],
) -> Result<(), RouteKernelError> {
    if kinds_len != 1 && kinds_len != listed_axes.len() {
        return Err(RouteKernelError::InvalidKinds {
            axes: listed_axes.len(),
            actual: kinds_len,
        });
    }
    if !all_below(listed_axes, out_kind_index.len()) {
        return Err(RouteKernelError::InvalidAxisIndex);
    }
    clear_option_usize(out_kind_index);
    bind_kind_indices(listed_axes, kinds_len == 1, out_kind_index);
    Ok(())
}

/// Flags exactly the listed axes of a DHT request. `out_selected` is unchanged on `Err`.
pub fn assign_dht_axes(
    listed_axes: &[usize],
    out_selected: &mut [bool],
) -> Result<(), RouteKernelError> {
    if !all_below(listed_axes, out_selected.len()) {
        return Err(RouteKernelError::InvalidAxisIndex);
    }
    clear_flags(out_selected);
    set_listed_flags(listed_axes, out_selected);
    Ok(())
}

fn fill_identity(out: &mut [usize]) {
    let mut index = 0;
    while index < out.len() {
        out[index] = index;
        index += 1;
    }
}

// Requires `out.len() == axes.len()` and `seen.len() == rank`, all `false`.
fn resolve_listed(
    rank: usize,
    axes: &[isize],
    seen: &mut [bool],
    out: &mut [usize],
) -> Result<usize, RouteKernelError> {
    let mut index = 0;
    while index < axes.len() {
        let resolved = match resolve_axis(rank, axes[index]) {
            Some(resolved) => resolved,
            None => return Err(RouteKernelError::InvalidAxis { axis: axes[index] }),
        };
        if seen[resolved] {
            return Err(RouteKernelError::DuplicateAxis { axis: resolved });
        }
        seen[resolved] = true;
        out[index] = resolved;
        index += 1;
    }
    Ok(axes.len())
}

/// Writes the resolved `axes` to `out` in listed order, or `0..rank` when `axes` is empty, and
/// returns how many it wrote. `seen` must hold `rank` flags and `out` exactly the resolved
/// length. On `InvalidAxis` or `DuplicateAxis` the axes before the failing one are written.
pub fn resolve_axes_into(
    rank: usize,
    axes: &[isize],
    seen: &mut [bool],
    out: &mut [usize],
) -> Result<usize, RouteKernelError> {
    let expected = if axes.is_empty() { rank } else { axes.len() };
    if seen.len() != rank || out.len() != expected {
        return Err(RouteKernelError::LengthMismatch);
    }
    clear_flags(seen);
    if axes.is_empty() {
        fill_identity(out);
        return Ok(rank);
    }
    resolve_listed(rank, axes, seen, out)
}

/// [`resolve_axes_into`] for a plan that takes no `shape`: a present shape is rejected before
/// any axis is read.
pub fn resolve_request_axes(
    rank: usize,
    shape_present: bool,
    axes: &[isize],
    seen: &mut [bool],
    out: &mut [usize],
) -> Result<usize, RouteKernelError> {
    if shape_present {
        return Err(RouteKernelError::PaddedShape);
    }
    resolve_axes_into(rank, axes, seen, out)
}

// Requires `listed.len() == shape.len()` and every listed axis below `global.len()`.
fn transverse_match(shape: &[usize], listed: &[usize], global: &[usize]) -> bool {
    let mut index = 0;
    while index + 1 < shape.len() {
        if shape[index] != global[listed[index]] {
            return false;
        }
        index += 1;
    }
    true
}

/// The real boundary of a resolved request on the input extents `global`: none without an
/// orientation, otherwise the last listed axis. Its real length is the input extent for R2C.
/// For C2R it is the last entry of the output `shape`, which lists one positive length per
/// listed axis (`InvalidShape`), keeps every transverse input extent and has the input extent
/// as its half spectrum (`PaddedShape`).
pub fn request_boundary(
    orientation: Option<Orientation>,
    listed: &[usize],
    shape_present: bool,
    shape: &[usize],
    global: &[usize],
) -> Result<Option<RequestedBoundary>, RouteKernelError> {
    let orientation = match orientation {
        Some(orientation) => orientation,
        None => return Ok(None),
    };
    if listed.is_empty() {
        return Err(RouteKernelError::InvalidDimensions);
    }
    if !all_below(listed, global.len()) {
        return Err(RouteKernelError::InvalidAxisIndex);
    }
    let axis = listed[listed.len() - 1];
    match orientation {
        Orientation::R2c => Ok(Some(RequestedBoundary {
            orientation,
            axis,
            n: global[axis],
        })),
        Orientation::C2r => {
            if !shape_present || shape.is_empty() {
                return Err(RouteKernelError::InvalidShape);
            }
            let n = shape[shape.len() - 1];
            if shape.len() != listed.len() || n == 0 {
                return Err(RouteKernelError::InvalidShape);
            }
            if !transverse_match(shape, listed, global) || half_spectrum_len(n) != global[axis] {
                return Err(RouteKernelError::PaddedShape);
            }
            Ok(Some(RequestedBoundary {
                orientation,
                axis,
                n,
            }))
        }
    }
}

/// Half-spectrum extent `n / 2 + 1` of a real axis of length `n`.
pub fn half_spectrum_len(n: usize) -> usize {
    n / 2 + 1
}

/// The agreed operation word: `operation` in the low 32 bits, then the timing and overlap
/// flags.
pub fn operation_word(operation: u32, timing: bool, overlap: bool) -> u64 {
    (operation as u64)
        | (if timing { 1u64 << 32 } else { 0 })
        | (if overlap { 1u64 << 33 } else { 0 })
}

/// The operation of one execution: `140` forward and `142` inverse out of place, `143` and
/// `145` in place; a collection uses `146`, `147`, `148` and `149` instead.
pub fn operation_code(collection: bool, in_place: bool, inverse: bool) -> u32 {
    if collection {
        if inverse {
            if in_place { 149 } else { 147 }
        } else if in_place {
            148
        } else {
            146
        }
    } else if inverse {
        if in_place { 145 } else { 142 }
    } else if in_place {
        143
    } else {
        140
    }
}

/// Rejects overlap for an in-place run first, then for a transport other than
/// point-to-point.
pub fn validate_run(
    overlap: bool,
    in_place: bool,
    point_to_point: bool,
) -> Result<(), RunOptionsKernelError> {
    if overlap {
        if in_place {
            return Err(RunOptionsKernelError::InPlaceOverlap);
        }
        if !point_to_point {
            return Err(RunOptionsKernelError::OverlapWithoutPointToPoint);
        }
    }
    Ok(())
}

/// `count` as a word; a count above `u64::MAX` saturates to `u64::MAX`.
pub fn count_word(count: usize) -> u64 {
    if count as u128 <= u64::MAX as u128 {
        count as u64
    } else {
        u64::MAX
    }
}

/// The header of a single plan call: the schema, the operation word, `N`, `M` and the
/// descriptor length, `u64::MAX` when the length is unknown.
pub fn plan_header_words(operation: u64, n: usize, m: usize, len: Option<usize>) -> [u64; 5] {
    let len = match len {
        Some(len) => count_word(len),
        None => u64::MAX,
    };
    [
        DESCRIPTOR_SCHEMA,
        operation,
        count_word(n),
        count_word(m),
        len,
    ]
}

/// The header of a collection call: the schema, the operation word, the source and
/// destination counts and the plan family.
pub fn collection_header_words(
    operation: u64,
    sources: usize,
    destinations: usize,
    family: u64,
) -> [u64; 5] {
    [
        DESCRIPTOR_SCHEMA,
        operation,
        count_word(sources),
        count_word(destinations),
        family,
    ]
}

/// The descriptor word of a transport: `0` for `AllToAllv`, `1` for point-to-point.
pub fn method_word(point_to_point: bool) -> u64 {
    if point_to_point { 1 } else { 0 }
}

/// The descriptor words `[kind, planning, threads]` of a provider: zeros for the CPU,
/// `[1, measure, threads]` for FFTW.
pub fn backend_words(backend: BackendSpec) -> [u64; 3] {
    if backend.fftw {
        [
            1,
            if backend.measure { 1 } else { 0 },
            count_word(backend.threads),
        ]
    } else {
        [0, 0, 0]
    }
}

/// Classifies a caller's engine: a broken engine first, then installed FFTW with more than
/// one thread on a multi-threaded engine, then a provider that is not installed FFTW. Returns
/// the installed provider, or the CPU.
pub fn classify_backend(
    broken: bool,
    installed: Option<BackendSpec>,
    engine_threads: usize,
    has_provider: bool,
) -> Result<BackendSpec, EngineKernelError> {
    if broken {
        return Err(EngineKernelError::Broken);
    }
    match installed {
        Some(backend) => {
            if backend.threads > 1 && engine_threads > 1 {
                Err(EngineKernelError::MultiThreadedFftw)
            } else {
                Ok(backend)
            }
        }
        None => {
            if has_provider {
                Err(EngineKernelError::UnknownProvider)
            } else {
                Ok(BackendSpec {
                    fftw: false,
                    measure: false,
                    threads: 0,
                })
            }
        }
    }
}

/// The transition between two route stages: distributed first, then identity
/// when the layouts match, a local transpose otherwise.
pub fn transition_kind(distributed: bool, same_layout: bool) -> TransitionKind {
    if distributed {
        TransitionKind::Distributed
    } else if same_layout {
        TransitionKind::Identity
    } else {
        TransitionKind::Local
    }
}

// Requires `out` to have room for every selected axis other than `skip` from `start` on.
fn push_ascending(mask: &[bool], skip: usize, out: &mut [usize], start: usize) -> usize {
    let mut count = start;
    let mut axis = 0;
    while axis < mask.len() {
        if mask[axis] && axis != skip {
            out[count] = axis;
            count += 1;
        }
        axis += 1;
    }
    count
}

// Requires `out` to have room for every selected axis other than `skip`.
fn push_descending(mask: &[bool], skip: usize, out: &mut [usize]) -> usize {
    let mut count = 0;
    let mut axis = mask.len();
    while axis > 0 {
        axis -= 1;
        if mask[axis] && axis != skip {
            out[count] = axis;
            count += 1;
        }
    }
    count
}

/// Writes the stage axes of a route to `out` and returns how many it wrote: the selected
/// axes ascending; for R2C the real axis first, then the others ascending; for C2R the
/// others descending, then the real axis. `out` must hold `mask.len()` axes and a real
/// plan's `real_axis` must be below `mask.len()`; `out` is unchanged on `Err`.
pub fn route_axes(
    mask: &[bool],
    orientation: Option<Orientation>,
    real_axis: usize,
    out: &mut [usize],
) -> Result<usize, RouteKernelError> {
    if out.len() != mask.len() {
        return Err(RouteKernelError::LengthMismatch);
    }
    let orientation = match orientation {
        Some(orientation) => orientation,
        None => return Ok(push_ascending(mask, mask.len(), out, 0)),
    };
    if real_axis >= mask.len() {
        return Err(RouteKernelError::InvalidAxisIndex);
    }
    match orientation {
        Orientation::R2c => {
            out[0] = real_axis;
            Ok(push_ascending(mask, real_axis, out, 1))
        }
        Orientation::C2r => {
            let count = push_descending(mask, real_axis, out);
            out[count] = real_axis;
            Ok(count + 1)
        }
    }
}

/// The descriptor length `2 * n + m + extra_rank + 13`, or `None` on overflow.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
pub fn descriptor_len(n: usize, m: usize, extra_rank: usize) -> Option<usize> {
    let shape_and_grid = match n.checked_add(m) {
        Some(len) => len,
        None => return None,
    };
    let with_extra = match shape_and_grid.checked_add(extra_rank) {
        Some(len) => len,
        None => return None,
    };
    let with_axes = match with_extra.checked_add(n) {
        Some(len) => len,
        None => return None,
    };
    with_axes.checked_add(13)
}

fn axis_word(axis: AxisTransform) -> u64 {
    match axis {
        AxisTransform::Untransformed => 0,
        AxisTransform::Fourier => 1,
        AxisTransform::R2r(kind) => 2 + kind,
        AxisTransform::Hartley => 10,
    }
}

// A complex value keeps the input length and a real one does not: `1` complex and `2` real for
// an FFT endpoint, `2` complex and `1` real for both endpoints of an R2R or DHT plan.
fn value_words(orientation: Option<Orientation>, complex: bool) -> [u64; 2] {
    match orientation {
        Some(Orientation::R2c) => [2, 1],
        Some(Orientation::C2r) => [1, 2],
        None => {
            if complex {
                [2, 2]
            } else {
                [1, 1]
            }
        }
    }
}

// Requires `at + values.len() <= out.len()`.
fn copy_counts(values: &[usize], out: &mut [u64], at: usize) -> usize {
    let mut index = 0;
    while index < values.len() {
        out[at + index] = values[index] as u64;
        index += 1;
    }
    at + values.len()
}

// Requires `at + axes.len() <= out.len()` and every R2R kind at most `u64::MAX - 2`.
fn copy_axis_words(axes: &[AxisTransform], out: &mut [u64], at: usize) -> usize {
    let mut index = 0;
    while index < axes.len() {
        out[at + index] = axis_word(axes[index]);
        index += 1;
    }
    at + axes.len()
}

// Requires `at + 11 <= out.len()`.
fn copy_trailing(options: DescriptorOptions, out: &mut [u64], at: usize) {
    let values = value_words(options.orientation, options.complex);
    let words = [
        values[0],
        values[1],
        options.real_axis as u64,
        options.real_len as u64,
        options.norm,
        options.method,
        if options.permute { 1 } else { 0 },
        options.backend[0],
        options.backend[1],
        options.backend[2],
        options.tag,
    ];
    let mut index = 0;
    while index < 11 {
        out[at + index] = words[index];
        index += 1;
    }
}

/// Writes a plan descriptor to `out` in push order: the global shape, the process grid, the
/// extra rank and extents, the scalar width, one word per axis, the value words, the real
/// axis and length, the norm, method and permutation words, the backend words and the tag.
/// `axes` needs one entry per shape extent and `out` exactly `descriptor_len` words; `out` is
/// unchanged on `Err`. Every `usize` fits a `u64` on supported targets.
pub fn fill_descriptor(
    shape: &[usize],
    grid: &[usize],
    extra: &[usize],
    scalar_width: usize,
    axes: &[AxisTransform],
    options: DescriptorOptions,
    out: &mut [u64],
) -> Result<(), RouteKernelError> {
    if axes.len() != shape.len() {
        return Err(RouteKernelError::LengthMismatch);
    }
    let len = match descriptor_len(shape.len(), grid.len(), extra.len()) {
        Some(len) => len,
        None => return Err(RouteKernelError::LengthMismatch),
    };
    if len != out.len() {
        return Err(RouteKernelError::LengthMismatch);
    }
    let at = copy_counts(shape, out, 0);
    let at = copy_counts(grid, out, at);
    out[at] = extra.len() as u64;
    let at = copy_counts(extra, out, at + 1);
    out[at] = scalar_width as u64;
    let at = copy_axis_words(axes, out, at + 1);
    copy_trailing(options, out, at);
    Ok(())
}

/// `Fold::new`: the fold at the memory position of `axis` in the memory-order axes
/// `memory_axes` (a local copy of `AxisPermutation::inverse_position`); an axis that is not
/// listed is `InvalidAxisIndex`.
pub fn fold_new(
    memory_axes: &[usize],
    axis: usize,
    memory_shape: &[usize],
    extra_count: usize,
) -> Result<[usize; 3], RouteKernelError> {
    let position = match find_slot(memory_axes, axis) {
        Some(position) => position,
        None => return Err(RouteKernelError::InvalidAxisIndex),
    };
    fold_dims(memory_shape, position, extra_count)
}

/// Whether a fold holds no element.
pub fn fold_is_empty(dims: [usize; 3]) -> bool {
    dims[0] == 0 || dims[1] == 0 || dims[2] == 0
}

fn count_occurrences(values: &[usize], value: usize) -> usize {
    let mut count = 0;
    let mut index = 0;
    while index < values.len() {
        if values[index] == value {
            count += 1;
        }
        index += 1;
    }
    count
}

// Requires `axis` to occur exactly once in `prev` and `out.len() == prev.len()`.
fn copy_others(prev: &[usize], axis: usize, out: &mut [usize]) {
    let mut position = 1;
    let mut index = 0;
    while index < prev.len() {
        if prev[index] != axis {
            out[position] = prev[index];
            position += 1;
        }
        index += 1;
    }
}

/// Writes `axis`, then every other entry of `prev` in order, to `out`. `axis` must occur
/// exactly once in `prev`; `out` is unchanged on `Err`.
pub fn move_to_front_perm(
    prev: &[usize],
    axis: usize,
    out: &mut [usize],
) -> Result<(), RouteKernelError> {
    if prev.len() != out.len() {
        return Err(RouteKernelError::LengthMismatch);
    }
    if count_occurrences(prev, axis) != 1 {
        return Err(RouteKernelError::PreparationFailed);
    }
    out[0] = axis;
    copy_others(prev, axis, out);
    Ok(())
}

fn all_below(values: &[usize], bound: usize) -> bool {
    let mut index = 0;
    while index < values.len() {
        if values[index] >= bound {
            return false;
        }
        index += 1;
    }
    true
}

fn find_slot(values: &[usize], value: usize) -> Option<usize> {
    let mut index = 0;
    while index < values.len() {
        if values[index] == value {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn first_free_axis(rank: usize, decomp: &[usize]) -> Option<usize> {
    let mut candidate = 0;
    while candidate < rank {
        if find_slot(decomp, candidate).is_none() {
            return Some(candidate);
        }
        candidate += 1;
    }
    None
}

/// Makes `axis` local in one route stage and returns whether the stage redistributes. When
/// `axis` is decomposed, its slot takes the smallest free axis at stage `0` and the previous
/// stage's axis afterwards. `decomp` is unchanged on `Err`.
pub fn route_step_decomp(
    rank: usize,
    stage_index: usize,
    axis: usize,
    prev_axis: usize,
    decomp: &mut [usize],
) -> Result<bool, RouteKernelError> {
    if axis >= rank || !all_below(decomp, rank) {
        return Err(RouteKernelError::PreparationFailed);
    }
    let slot = match find_slot(decomp, axis) {
        Some(slot) => slot,
        None => return Ok(false),
    };
    let replacement = if stage_index == 0 {
        match first_free_axis(rank, decomp) {
            Some(candidate) => candidate,
            None => return Err(RouteKernelError::PreparationFailed),
        }
    } else {
        if prev_axis >= rank || find_slot(decomp, prev_axis).is_some() {
            return Err(RouteKernelError::PreparationFailed);
        }
        prev_axis
    };
    decomp[slot] = replacement;
    Ok(true)
}

fn is_identity(values: &[usize]) -> bool {
    let mut index = 0;
    while index < values.len() {
        if values[index] != index {
            return false;
        }
        index += 1;
    }
    true
}

// Requires `first + values.len()` not to overflow.
fn is_consecutive(values: &[usize], first: usize) -> bool {
    let mut index = 0;
    while index < values.len() {
        if values[index] != first + index {
            return false;
        }
        index += 1;
    }
    true
}

/// The checks `build_route_ordered` runs before it reads the axes, in order: at least two
/// spatial axes and between one and `global.len() - 1` decomposed ones, no zero extent, the
/// caller's own input (`same_input`), and a canonical input layout (identity permutation,
/// decomposition over the trailing axes).
pub fn route_geometry(
    global: &[usize],
    input_decomp: &[usize],
    input_perm: &[usize],
    same_input: bool,
) -> Result<(), RouteKernelError> {
    let rank = global.len();
    let m = input_decomp.len();
    if rank < 2 || m == 0 || m >= rank {
        return Err(RouteKernelError::InvalidDimensions);
    }
    if let Some(axis) = find_slot(global, 0) {
        return Err(RouteKernelError::ZeroGlobalExtent { axis });
    }
    if !same_input {
        return Err(RouteKernelError::PreparationFailed);
    }
    if !is_identity(input_perm) || !is_consecutive(input_decomp, rank - m) {
        return Err(RouteKernelError::InvalidInputLayout);
    }
    Ok(())
}

// Clears `seen` (one flag per axis), then marks `axes`; false at an axis out of range or
// repeated.
fn mark_distinct(axes: &[usize], seen: &mut [bool]) -> bool {
    clear_flags(seen);
    let mut index = 0;
    while index < axes.len() {
        if axes[index] >= seen.len() || seen[axes[index]] {
            return false;
        }
        seen[axes[index]] = true;
        index += 1;
    }
    true
}

// Requires `at + src.len() <= dst.len()`.
fn copy_row(src: &[usize], dst: &mut [usize], at: usize) {
    let mut index = 0;
    while index < src.len() {
        dst[at + index] = src[index];
        index += 1;
    }
}

// Requires `decomp` and `perm` to hold the input layout, `next.len() == perm.len()`, and row
// room for `axes.len()` stages in `decomps`, `perms` and `distributed`.
#[allow(clippy::too_many_arguments)]
fn route_stages(
    axes: &[usize],
    permute: bool,
    decomp: &mut [usize],
    perm: &mut [usize],
    next: &mut [usize],
    decomps: &mut [usize],
    perms: &mut [usize],
    distributed: &mut [bool],
) -> Result<(), RouteKernelError> {
    let rank = perm.len();
    let mut index = 0;
    while index < axes.len() {
        let axis = axes[index];
        let previous = if index == 0 { 0 } else { axes[index - 1] };
        let is_distributed = route_step_decomp(rank, index, axis, previous, decomp)?;
        if permute {
            move_to_front_perm(perm, axis, next)?;
            copy_row(next, perm, 0);
        } else {
            fill_identity(perm);
        }
        copy_row(decomp, decomps, index * decomp.len());
        copy_row(perm, perms, index * rank);
        distributed[index] = is_distributed;
        index += 1;
    }
    Ok(())
}

/// The stage count of a route over `axes`: one stage per axis, or one stage for no axis. An
/// axis out of range or repeated is `PreparationFailed`. `seen` holds one flag per axis.
pub fn route_len(axes: &[usize], seen: &mut [bool]) -> Result<usize, RouteKernelError> {
    if !mark_distinct(axes, seen) {
        return Err(RouteKernelError::PreparationFailed);
    }
    if axes.is_empty() {
        return Ok(1);
    }
    Ok(axes.len())
}

/// The stages of `build_route_ordered` on a checked input layout and distinct axes
/// (`route_len`), one row per stage: the output decomposition to `decomps`, the output
/// permutation to `perms` (the identity unless `permute`) and whether the stage redistributes
/// to `distributed`: one stage per axis, or the input layout as a single stage when `axes` is
/// empty. A failed stage is `PreparationFailed`. `next` holds one entry per axis, `decomp` the
/// input decomposition's length, and `decomps`, `perms` and `distributed` one row per stage.
#[allow(clippy::too_many_arguments)]
pub fn route_plan(
    input_decomp: &[usize],
    input_perm: &[usize],
    axes: &[usize],
    permute: bool,
    decomp: &mut [usize],
    perm: &mut [usize],
    next: &mut [usize],
    decomps: &mut [usize],
    perms: &mut [usize],
    distributed: &mut [bool],
) -> Result<(), RouteKernelError> {
    let rank = input_perm.len();
    let m = input_decomp.len();
    let rows = if axes.is_empty() { 1 } else { axes.len() };
    if rank == 0
        || decomp.len() != m
        || perm.len() != rank
        || next.len() != rank
        || distributed.len() != rows
    {
        return Err(RouteKernelError::LengthMismatch);
    }
    let decomp_words = match rows.checked_mul(m) {
        Some(words) => words,
        None => return Err(RouteKernelError::LengthMismatch),
    };
    let perm_words = match rows.checked_mul(rank) {
        Some(words) => words,
        None => return Err(RouteKernelError::LengthMismatch),
    };
    if decomps.len() != decomp_words || perms.len() != perm_words {
        return Err(RouteKernelError::LengthMismatch);
    }
    copy_row(input_decomp, decomp, 0);
    copy_row(input_perm, perm, 0);
    if axes.is_empty() {
        copy_row(decomp, decomps, 0);
        copy_row(perm, perms, 0);
        distributed[0] = false;
        return Ok(());
    }
    route_stages(
        axes,
        permute,
        decomp,
        perm,
        next,
        decomps,
        perms,
        distributed,
    )
}

// Requires `end <= values.len()`. Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn checked_product(values: &[usize], start: usize, end: usize) -> Option<usize> {
    let mut product = 1usize;
    let mut index = start;
    while index < end {
        product = match product.checked_mul(values[index]) {
            Some(next) => next,
            None => return None,
        };
        index += 1;
    }
    Some(product)
}

/// The `[leading, line, trailing]` fold of memory slot `position`, with the extra batches in
/// `trailing`; each product is checked left to right.
pub fn fold_dims(
    memory_shape: &[usize],
    position: usize,
    extra_count: usize,
) -> Result<[usize; 3], RouteKernelError> {
    if position >= memory_shape.len() {
        return Err(RouteKernelError::PreparationFailed);
    }
    let leading = match checked_product(memory_shape, 0, position) {
        Some(leading) => leading,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    let trailing = match checked_product(memory_shape, position + 1, memory_shape.len()) {
        Some(trailing) => trailing,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    let trailing = match trailing.checked_mul(extra_count) {
        Some(trailing) => trailing,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    Ok([leading, memory_shape[position], trailing])
}

/// The compact strides `[1, leading, leading * line]` of a fold.
pub fn fold_strides(dims: [usize; 3]) -> Result<[isize; 3], RouteKernelError> {
    if dims[0] > isize::MAX as usize || dims[1] > isize::MAX as usize {
        return Err(RouteKernelError::PreparationFailed);
    }
    let leading = dims[0] as isize;
    match leading.checked_mul(dims[1] as isize) {
        Some(block) => Ok([1, leading, block]),
        None => Err(RouteKernelError::PreparationFailed),
    }
}

/// The element count of a fold, checked left to right.
pub fn fold_len(dims: [usize; 3]) -> Result<usize, RouteKernelError> {
    let partial = match dims[0].checked_mul(dims[1]) {
        Some(partial) => partial,
        None => return Err(RouteKernelError::PreparationFailed),
    };
    match partial.checked_mul(dims[2]) {
        Some(len) => Ok(len),
        None => Err(RouteKernelError::PreparationFailed),
    }
}

/// The kind discriminant (`tenferro_fft::R2rKind as usize`) a stage runs in a direction: the
/// inverse swaps DCT-II with DCT-III and DST-II with DST-III (`R2rKind::inverse_kind`); every
/// other kind is its own inverse.
pub fn effective_kind(inverse: bool, kind: usize) -> usize {
    if !inverse {
        return kind;
    }
    match kind {
        1 => 2,
        2 => 1,
        5 => 6,
        6 => 5,
        _ => kind,
    }
}

/// Whether a stage accepts its line: `logical` is `None` for a Hartley stage, which has no length
/// condition, and otherwise the R2R kind's checked logical DFT length of the line.
pub fn op_accepts(logical: Option<Option<usize>>) -> bool {
    match logical {
        Some(len) => len.is_some(),
        None => true,
    }
}

/// The length loop of a warm-up over its stages in route order: the first stage whose line is
/// rejected (`InvalidShape`) or whose fold length overflows (`PreparationFailed`) fails, in that
/// order; otherwise the largest fold length. Requires `logical.len() == dims.len()`.
pub fn stage_lengths(
    logical: &[Option<Option<usize>>],
    dims: &[[usize; 3]],
) -> Result<usize, RouteKernelError> {
    let mut required = 0usize;
    let mut index = 0usize;
    while index < dims.len() {
        if !op_accepts(logical[index]) {
            return Err(RouteKernelError::InvalidShape);
        }
        let len = fold_len(dims[index])?;
        if len > required {
            required = len;
        }
        index += 1;
    }
    Ok(required)
}

/// The 1-D Fourier operation a stage runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftStageOp {
    ComplexForward,
    ComplexBackward,
    RealToComplex,
    ComplexToReal,
}

/// One rank-local action of a route run: a transition (`Move`) or a 1-D stage (`Stage`).
///
/// Transition index `0` is `initial_transition`; transition index `k` (`1 <= k < stage_count`) is
/// `transitions[k - 1]`. `backward` selects the backward direction of that transition. Stage index
/// `stage` (`0 <= stage < stage_count`) is `stages[stage]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunAction {
    Move { transition: usize, backward: bool },
    Stage { stage: usize },
}

/// Selects the 1-D Fourier operation for a route stage: `orientation` is `None` for a complex
/// plan, `Some(Orientation::R2c)` for `rfftn`, and `Some(Orientation::C2r)` for `irfftn`;
/// `inverse` is `true` for an inverse API call; `is_boundary` is `true` on the real-axis stage
/// of a real plan.
pub fn fft_stage_op(
    orientation: Option<Orientation>,
    inverse: bool,
    is_boundary: bool,
) -> FftStageOp {
    let backward = match orientation {
        Some(Orientation::C2r) => !inverse,
        _ => inverse,
    };
    match (orientation, is_boundary, backward) {
        (Some(_), true, false) => FftStageOp::RealToComplex,
        (Some(_), true, true) => FftStageOp::ComplexToReal,
        (_, _, false) => FftStageOp::ComplexForward,
        (_, _, true) => FftStageOp::ComplexBackward,
    }
}

/// The route stage index of the real boundary: `0` for `R2c` and `stage_count - 1` for `C2r`.
pub fn boundary_stage(
    orientation: Orientation,
    stage_count: usize,
) -> Result<usize, RouteKernelError> {
    if stage_count == 0 {
        return Err(RouteKernelError::PreparationFailed);
    }
    match orientation {
        Orientation::R2c => Ok(0),
        Orientation::C2r => Ok(stage_count - 1),
    }
}

/// The `step`-th rank-local action (`0 <= step < 2 * stage_count`) of a route run over
/// `stage_count` stages:
/// - Forward (`!inverse`): `Move(0, false), Stage(0), ..., Move(n - 1, false), Stage(n - 1)`
/// - Inverse (`inverse`): `Stage(n - 1), Move(n - 1, true), ..., Stage(0), Move(0, true)`
pub fn run_action(
    stage_count: usize,
    inverse: bool,
    step: usize,
) -> Result<RunAction, RouteKernelError> {
    if stage_count == 0 {
        return Err(RouteKernelError::PreparationFailed);
    }
    let pair = step / 2;
    if pair >= stage_count {
        return Err(RouteKernelError::LengthMismatch);
    }
    let odd = step % 2 == 1;
    if !inverse {
        if !odd {
            Ok(RunAction::Move {
                transition: pair,
                backward: false,
            })
        } else {
            Ok(RunAction::Stage { stage: pair })
        }
    } else {
        let stage = stage_count - 1 - pair;
        if !odd {
            Ok(RunAction::Stage { stage })
        } else {
            Ok(RunAction::Move {
                transition: stage,
                backward: true,
            })
        }
    }
}

/// The local validity flag sent in one scalar MPI MIN.
#[inline]
pub fn plan_gate_word(valid: bool) -> i32 {
    i32::from(valid)
}

/// A scalar MPI MIN admits the next step only if every rank passed.
#[inline]
pub fn plan_gate_passed(minimum: i32) -> bool {
    minimum != 0
}

#[inline(always)]
pub fn paired_word_agrees(maximum: u64, complemented_minimum: u64) -> bool {
    maximum == !complemented_minimum
}

#[inline(always)]
pub fn start_stage_error<E>() -> Option<E> {
    None
}

#[inline(always)]
pub fn stage_pending<E>(first_error: &Option<E>) -> bool {
    first_error.is_none()
}
